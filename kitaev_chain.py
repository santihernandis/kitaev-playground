"""
kitaev_chain.py -- Python port of KitaevChain.wl

Finite Kitaev chain coupled to three leads (Left, Right and a movable Tip)
in the stochastic Keldysh formalism (Doornenbal, Skantzaris, Stoof).

Main difference with respect to the Mathematica version
-------------------------------------------------------
The occupation number n_j is NO LONGER computed by numerical integration over
an energy grid. The closed form is used instead:

    n_j = sum_c  Gamma_c/(2 pi) * Int dE f(E - nu_c) |G^r_{jc}(E)|^2

with G^r_{jc}(E) = sum_m A^c_{jm} / (E - lam_m)  (lam_m = eigenvalues of
H_eff = K + Sigma, all with Im < 0) and

    n_j = sum_c Gamma_c/(2 pi) sum_{m,m'} A_jm conj(A_jm')
              [Phi_c(lam_m) - conj(Phi_c(lam_m')) - i pi] / (lam_m - conj(lam_m'))

    Phi_c(lam) = digamma(1/2 + i (lam - nu_c) / (2 pi T))      (T > 0)
    Phi_c(lam) = Log(lam - nu_c), and the i pi term is dropped   (T = 0)

Channels: electron at site s with nu = mu_lead; hole at n+s with nu = -mu_lead
(the hole distribution is the electron one with the opposite chemical potential).

If H_eff cannot be diagonalized reliably (ill-conditioned), the code falls back
automatically to numerical integration over the energy grid.

Conventions: site indices (siteL, siteR, mSite, stateIdx) are 1-based, as in
the Mathematica version.
"""

from __future__ import annotations

import numpy as np
from scipy.special import digamma

# --------------------------------------------------------------------------
# Default parameters and internal helpers
# --------------------------------------------------------------------------

DEFAULT_PARAMS = {
    "Nsite": 10,        # number of sites
    "tHop": 1.0,        # hopping t
    "mu": 0.0,          # chemical potential of the chain
    "Delta": 0.5,       # p-wave pairing
    "siteL": 1,         # site coupled to the left reservoir
    "siteR": None,      # site coupled to the right reservoir (None -> Nsite)
    "mSite": 2,         # site coupled to the tip
    "GammaL": 0.5,
    "GammaR": 0.5,
    "GammaT": 0.01,
    "eps": 0.0,         # real part of the self-energies
    "muL": 0.0,
    "muR": 0.0,
    "muT": 0.0,
    "Temp": 0.01,
    "eta": 1e-6,        # infinitesimal broadening of G^r(E)
    "Emax": None,       # energy cutoff [-Emax, Emax] (None -> automatic)
    "nE": 2001,
    "Vmax": 3.0,
    "nV": 601,
}


def kitaev_default_params() -> dict:
    return dict(DEFAULT_PARAMS)


def merge_params(*dicts, **opts) -> dict:
    p = dict(DEFAULT_PARAMS)
    for d in dicts:
        if d:
            p.update(d)
    p.update(opts)
    if p["siteR"] is None or p["siteR"] == "Automatic":
        p["siteR"] = p["Nsite"]
    p["siteL"] = min(p["siteL"], p["Nsite"])
    p["mSite"] = min(p["mSite"], p["Nsite"])
    if p["Emax"] is None or p["Emax"] == "Automatic":
        p["Emax"] = max(5.0, abs(p["mu"]) + 2 * p["tHop"] + 2 * p["Delta"] + 4.0)
    return p


def fermi_dirac(en, mu_lead, temp):
    temp = max(float(temp), 1e-12)
    x = np.clip((np.asarray(en, dtype=float) - mu_lead) / temp, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(x))


def _trapz(f, h, axis=0):
    f = np.moveaxis(np.asarray(f), axis, 0)
    return h * (f.sum(axis=0) - 0.5 * (f[0] + f[-1]))


# --------------------------------------------------------------------------
# 1. Core physics and solver
# --------------------------------------------------------------------------

def kitaev_hamiltonian(params=None, **opts) -> np.ndarray:
    """2N x 2N BdG matrix of the chain (Nambu basis (a_1..a_N, a_1^dag..a_N^dag))."""
    p = merge_params(params, **opts)
    n, t, mu, d = p["Nsite"], p["tHop"], p["mu"], p["Delta"]
    if n == 1:
        return np.array([[-mu, 0.0], [0.0, mu]])
    K0 = -mu * np.eye(n) - t * (np.eye(n, k=1) + np.eye(n, k=-1))
    D = d * (np.eye(n, k=1) - np.eye(n, k=-1))
    return np.block([[K0, D], [-D, -K0]])


def self_energy_matrix(params=None, **opts) -> np.ndarray:
    """2N x 2N retarded self-energy of the Left, Right and Tip leads."""
    p = merge_params(params, **opts)
    n = p["Nsite"]
    sig = np.zeros((2 * n, 2 * n), dtype=complex)
    for site, gam in ((p["siteL"], p["GammaL"]),
                      (p["siteR"], p["GammaR"]),
                      (p["mSite"], p["GammaT"])):
        s = p["eps"] - 0.5j * gam
        sig[site - 1, site - 1] += s
        sig[n + site - 1, n + site - 1] += -np.conj(s)
    return sig


def _eig_heff(heff):
    """Diagonalize H_eff = R diag(lam) R^-1; returns (lam, R, Rinv, cond, err)."""
    lam, R = np.linalg.eig(heff)
    try:
        Rinv = np.linalg.inv(R)
    except np.linalg.LinAlgError:       # defective H_eff: callers use fallbacks
        return lam, R, np.zeros_like(R), np.inf, np.inf
    cond = np.linalg.cond(R)
    scale = max(np.abs(heff).max(), 1e-300)
    err = np.abs((R * lam[None, :]) @ Rinv - heff).max() / scale
    return lam, R, Rinv, cond, err


def greens_function_grid(heff, zs, eig=None):
    """G^r(z) = (z - H_eff)^-1 for every z on the grid, array (nE, 2N, 2N).

    H_eff is diagonalized once and checked against the direct inverse at a few
    points; if that fails (H_eff nearly defective) it is inverted point by point.
    """
    zs = np.asarray(zs, dtype=complex)
    dim = heff.shape[0]
    if eig is None:
        eig = _eig_heff(heff)
    lam, R, Rinv, cond, _ = eig
    if np.isfinite(cond) and cond < 1e12:
        P = (R.T[:, :, None] * Rinv[:, None, :]).reshape(dim, dim * dim)
        G = ((1.0 / (zs[:, None] - lam[None, :])) @ P).reshape(len(zs), dim, dim)
        idx = np.unique(np.round(np.linspace(0, len(zs) - 1, 7)).astype(int))
        err = 0.0
        for k in idx:
            ref = np.linalg.inv(zs[k] * np.eye(dim) - heff)
            err = max(err, np.abs(G[k] - ref).max() / max(np.abs(G[k]).max(), 1e-300))
        if err < 1e-8:
            return G
    return np.linalg.inv(zs[:, None, None] * np.eye(dim)[None] - heff[None])


def solve_kitaev(params=None, **opts) -> dict:
    """Precompute G^r(E) on the grid and diagonalize H_eff and the isolated chain."""
    p = merge_params(params, **opts)
    Kmat = kitaev_hamiltonian(p)
    Sigma = self_energy_matrix(p)
    heff = Kmat + Sigma

    e_grid = np.linspace(-p["Emax"], p["Emax"], int(p["nE"]))
    dE = e_grid[1] - e_grid[0]

    eig = _eig_heff(heff)
    G = greens_function_grid(heff, e_grid + 1j * p["eta"], eig)

    evals, evecs = np.linalg.eigh(Kmat)          # K is real symmetric
    order = np.argsort(np.abs(evals), kind="stable")

    lam, R, Rinv, cond, err = eig
    return {
        "Params": p,
        "eGrid": e_grid,
        "dE": dE,
        "GList": G,
        "Evals": evals[order],
        "Evecs": evecs[:, order].T,              # row k = eigenvector k
        "Heff": heff,
        "Lam": lam, "R": R, "Rinv": Rinv,        # for the analytic occupation
        "EigCond": cond, "EigErr": err,
    }


# --------------------------------------------------------------------------
# 2. Observables
# --------------------------------------------------------------------------

def compute_ldos(sys, site=None):
    j = sys["Params"]["mSite"] if site is None else site
    rho = -sys["GList"][:, j - 1, j - 1].imag / np.pi
    return sys["eGrid"], rho


def _leads(p):
    return {
        "Left": {"site": p["siteL"], "Gamma": p["GammaL"], "mu": p["muL"]},
        "Right": {"site": p["siteR"], "Gamma": p["GammaR"], "mu": p["muR"]},
        "Tip": {"site": p["mSite"], "Gamma": p["GammaT"], "mu": p["muT"]},
    }


TAIL_DE = 0.01    # energy step beyond +-Emax, where G^r is smooth


def _segments(sys, reach):
    """[(energies, step, G^r)] covering [-reach, reach]: the solved grid plus, if
    reach > Emax, two coarser tails (computed on demand, last pair cached)."""
    segs = [(sys["eGrid"], sys["dE"], sys["GList"])]
    emax = sys["eGrid"][-1]
    if reach <= emax:
        return segs
    hi = float(np.ceil(reach))
    if sys.get("Tails", (None,))[0] != hi:
        npts = int(np.ceil((hi - emax) / TAIL_DE)) + 1
        eig = tuple(sys[k] for k in ("Lam", "R", "Rinv", "EigCond", "EigErr"))
        sys.pop("Tails", None)                        # free the old pair first
        tails = []
        for e in (np.linspace(-hi, -emax, npts), np.linspace(emax, hi, npts)):
            G = greens_function_grid(sys["Heff"], e + 1j * sys["Params"]["eta"], eig)
            tails.append((e, e[1] - e[0], G))
        sys["Tails"] = (hi, tails)
    left, right = sys["Tails"][1]
    return [left] + segs + [right]


def _reach(biases, temp):
    """Half-width of the window where the current integrands do not vanish."""
    top = max(abs(b) for b in biases)
    return top + 20 * temp if top else 0.0


def compute_transport(sys, lead="Tip", **opts):
    p = {**sys["Params"], **opts}
    n, temp, Vmax, nV = p["Nsite"], p["Temp"], p["Vmax"], int(p["nV"])

    leads = _leads(p)
    target = leads[lead]
    others = [l for k, l in leads.items() if k != lead]
    jT, gT = target["site"] - 1, target["Gamma"]

    v_grid = np.linspace(-Vmax, Vmax, nV)
    dV = v_grid[1] - v_grid[0]
    reach = _reach([l["mu"] for l in others] + [Vmax], temp)

    i_vals = 0.0
    for e_grid, dE, G in _segments(sys, reach):
        rhoT = -G[:, jT, jT].imag / np.pi
        absG2 = np.abs(G[:, jT, :]) ** 2

        static = np.zeros_like(e_grid)
        for l in others:
            j = l["site"] - 1
            fe = fermi_dirac(e_grid, l["mu"], temp)
            fh = fermi_dirac(e_grid, -l["mu"], temp)
            static += l["Gamma"] * (absG2[:, j] * fe + absG2[:, n + j] * fh)

        fe = fermi_dirac(e_grid[None, :], v_grid[:, None], temp)
        fh = fermi_dirac(e_grid[None, :], -v_grid[:, None], temp)
        gless = static[None, :] + gT * (absG2[None, :, jT] * fe + absG2[None, :, n + jT] * fh)
        integrand = gT * (rhoT[None, :] * fe - gless / (2 * np.pi))
        i_vals = i_vals + _trapz(integrand, dE, axis=1)
    g_vals = (i_vals[2:] - i_vals[:-2]) / (2 * dV)

    return {"Lead": lead, "Site": jT + 1, "Params": p, "vGrid": v_grid,
            "iVals": i_vals, "vMid": v_grid[1:-1], "gVals": g_vals}


def compute_conductance_parts(sys, lead="Tip", **opts):
    """Split the conductance into scattering processes. All values in 2e^2/h.

    With T^N_ab = Ga Gb |G_{a,b}|^2 (electron in, electron out) and
    T^A_ab = Ga Gb |G_{a,N+b}|^2 (hole in, electron out), K = -df/dE:
      G_aa = sum_{b!=a} T^N_ab  +  2 T^A_aa  +  sum_{b!=a} T^A_ab
    (in e^2/h before the factor 1/2). `lead` is the one whose bias is swept.
    """
    p = {**sys["Params"], **opts}
    n, temp, Vmax, nV = p["Nsite"], max(p["Temp"], 1e-12), p["Vmax"], int(p["nV"])
    e_grid, dE, G = sys["eGrid"], sys["dE"], sys["GList"]
    v = np.linspace(-Vmax, Vmax, nV)[1:-1]            # same points as "vMid"

    def kernel(sign):                                  # -df/dE at E = sign*V
        x = np.clip((e_grid[None, :] - sign * v[:, None]) / temp, -500.0, 500.0)
        return 1.0 / (4.0 * temp * np.cosh(x / 2) ** 2)

    kp, km = kernel(1), kernel(-1)
    weights = np.full(len(e_grid), dE)
    weights[[0, -1]] *= 0.5

    def t_n(a, b):
        return a["Gamma"] * b["Gamma"] * np.abs(G[:, a["site"] - 1, b["site"] - 1]) ** 2

    def t_a(a, b):
        return a["Gamma"] * b["Gamma"] * np.abs(G[:, a["site"] - 1, n + b["site"] - 1]) ** 2

    leads = _leads(p)
    me = leads[lead]
    others = {k: l for k, l in leads.items() if k != lead}
    normal = 0.5 * (kp @ (weights * sum(t_n(me, b) for b in others.values())))
    andreev = 0.5 * ((kp + km) @ (weights * t_a(me, me)))
    crossed = 0.5 * (kp @ (weights * sum(t_a(me, b) for b in others.values())))
    return {"Lead": lead, "V": v, "Normal": normal, "Andreev": andreev, "Crossed": crossed}


def compute_conductance_map(params, lead, xname, xvals, v, dE=0.002):
    """Local differential conductance G[iv, ix] (2e^2/h) of `lead` versus bias `v`
    and the chain parameter `xname` ("mu" or "Delta").

    Same scattering expression as compute_conductance_parts, but H_eff is
    diagonalized once per x and only the matrix elements G^r_{a,b} between the
    lead site a and the lead sites b are built.
    """
    p = merge_params(params)
    n, temp = p["Nsite"], max(p["Temp"], 1e-12)
    v = np.asarray(v, dtype=float)
    emax = np.abs(v).max() + 20 * temp
    e_grid = np.linspace(-emax, emax, int(np.ceil(2 * emax / dE)) + 1)
    weights = np.full(len(e_grid), e_grid[1] - e_grid[0])
    weights[[0, -1]] *= 0.5

    def kernel(sign):                                  # -df/dE at E = sign*V
        x = np.clip((e_grid[None, :] - sign * v[:, None]) / temp, -500.0, 500.0)
        return weights / (4.0 * temp * np.cosh(x / 2) ** 2)

    kp, km = kernel(1), kernel(-1)
    leads = _leads(p)
    me = leads[lead]
    a = me["site"] - 1
    others = [l for k, l in leads.items() if k != lead]
    cols = [l["site"] - 1 for l in others]
    cols = cols + [n + j for j in cols] + [n + a]      # normal, crossed, local Andreev
    gam = me["Gamma"] * np.array([l["Gamma"] for l in others])

    out = np.empty((len(v), len(xvals)))
    for ix, x in enumerate(xvals):
        q = {**p, xname: float(x)}
        heff = kitaev_hamiltonian(q) + self_energy_matrix(q)
        lam, R, Rinv, cond, err = _eig_heff(heff)
        if cond < 1e8 and err < 1e-8:
            g = (R[a] / (e_grid[:, None] + 1j * p["eta"] - lam)) @ Rinv[:, cols]
        else:                                          # nearly defective H_eff
            g = greens_function_grid(heff, e_grid + 1j * p["eta"])[:, a, cols]
        g2 = np.abs(g) ** 2
        t_normal = g2[:, :2] @ gam
        t_crossed = g2[:, 2:4] @ gam
        t_local = me["Gamma"] ** 2 * g2[:, 4]
        out[:, ix] = 0.5 * (kp @ (t_normal + t_crossed) + (kp + km) @ t_local)
    return out


def compute_wavefunction(sys, state_idx=1):
    n = sys["Params"]["Nsite"]
    en = sys["Evals"][state_idx - 1]
    vec = sys["Evecs"][state_idx - 1]
    u2 = np.abs(vec[:n]) ** 2
    v2 = np.abs(vec[n:2 * n]) ** 2
    return {"StateIndex": state_idx, "Energy": en, "Sites": np.arange(1, n + 1),
            "Electron": u2, "Hole": v2, "Total": u2 + v2}


def compute_spectrum(sys, sweep="mu", npts=301):
    """BdG eigenvalues of the isolated chain while sweeping mu or Delta."""
    p = sys["Params"]
    lim = max(3.0, 2 * p["tHop"] + 1.0)
    lo, hi = (-lim, lim) if sweep == "mu" else (0.0, max(1.5, p["Delta"]))
    x = np.union1d(np.linspace(lo, hi, int(npts)), [p[sweep]])   # current value is exact
    E = np.array([np.linalg.eigvalsh(kitaev_hamiltonian(p, **{sweep: v})) for v in x])
    return {"Sweep": sweep, "X": x, "E": E, "Current": p[sweep], "Params": p}


def _pole_data(lam):
    """Energies, widths 2|Im E| and lifetimes 1/width (hbar = 1) of the poles."""
    width = 2 * np.abs(lam.imag)
    life = np.divide(1.0, width, out=np.full(width.shape, np.inf), where=width > 1e-12)
    return {"Re": lam.real, "Im": lam.imag, "Width": width, "Lifetime": life}


def compute_poles(sys):
    """Poles of G^r: complex eigenvalues of H_eff = K + Sigma."""
    return _pole_data(sys["Lam"])


def compute_pole_sweep(sys, gammas):
    """Poles for every GammaL = GammaR in gammas, arrays of shape (len(gammas), 2N)."""
    p = sys["Params"]
    K = kitaev_hamiltonian(p)
    heffs = np.array([K + self_energy_matrix(p, GammaL=g, GammaR=g) for g in gammas])
    return {"Gamma": np.asarray(gammas), **_pole_data(np.linalg.eigvals(heffs))}


def compute_majorana(sys, state_idx=1):
    """Weights of the Majorana components (c_j = (gA_j + i gB_j)/2) of the
    +-E pair that contains eigenstate `state_idx` of the isolated chain.

    With phi = u+v (gA) and chi = u-v (gB) the BdG equations read
    (h+D) phi = E chi, (h+D)^T chi = E phi, so an SVD of h+D gives the pair
    directly, without the arbitrary mixing of nearly degenerate +E/-E states.

    In the topological phase the lowest pair also gets the zero-mode envelope
    C |r|^(2d), d = distance from the end, r = largest root of
    (t+Delta) r^2 + mu r + (t-Delta) = 0 ("EnvA"/"EnvB"/"Root", else None).
    """
    p = sys["Params"]
    n, t, mu, d = p["Nsite"], p["tHop"], p["mu"], p["Delta"]
    K = kitaev_hamiltonian(p)
    U, s, Wt = np.linalg.svd(K[:n, :n] + K[:n, n:])
    level = (state_idx - 1) // 2
    k = n - 1 - level                            # singular values are descending
    wa, wb = np.abs(Wt[k]) ** 2, np.abs(U[:, k]) ** 2
    env_a = env_b = root = None
    if level == 0 and n > 1 and d > 0 and abs(mu) < 2 * t:
        root = np.abs(np.roots([t + d, mu, t - d])).max()
        decay = root ** (2.0 * np.arange(n))     # d = 0 .. n-1
        half = (n + 1) // 2                      # fit on the mode's own side
        fit = lambda w: decay * (w[:half][decay[:half] > 0] / decay[:half][decay[:half] > 0]).max()
        env_b = fit(wb)                          # gB decays from site 1
        env_a = fit(wa[::-1])[::-1]              # gA decays from site N
    return {"Level": level + 1, "Energy": s[k], "Sites": np.arange(1, n + 1),
            "A": wa, "B": wb, "EnvA": env_a, "EnvB": env_b, "Root": root}


def _lead_columns_weights(sys, p, e_grid):
    """Columns of G^r attached to the leads and their weights Gamma * f(E)."""
    n, temp = p["Nsite"], p["Temp"]
    cols, weights = [], []
    for key, g, mu in (("L", p["GammaL"], p["muL"]),
                       ("R", p["GammaR"], p["muR"]),
                       ("T", p["GammaT"], p["muT"])):
        site = {"L": p["siteL"], "R": p["siteR"], "T": p["mSite"]}[key]
        cols += [site - 1, n + site - 1]
        weights += [g * fermi_dirac(e_grid, mu, temp), g * fermi_dirac(e_grid, -mu, temp)]
    return cols, np.array(weights)          # (6,), (6, nE)


def _current_integrands(sys, p, e_grid, G):
    """Energy integrands of every current: I = Int dE j(E).

    Returns (bond (nE, n-1), cooper (nE, n), [(lead name, site, (nE,))]).
    """
    n, t = p["Nsite"], p["tHop"]
    cols, w = _lead_columns_weights(sys, p, e_grid)
    gc = G[:, :n, :][:, :, cols]                      # (nE, n, 6)
    prod = gc[:, 1:, :] * np.conj(gc[:, :-1, :])      # (nE, n-1, 6)
    bond = (t / np.pi) * np.einsum("kc,kjc->kj", w.T, prod).imag

    # Cooper-pair current from the substrate INTO site j:
    #   2 Im sum_k D_jk <c_k^+ -> hole, c_j>, with D_{j,j+1} = Delta = -D_{j+1,j}
    hole = G[:, n:, :][:, :, cols]                    # (nE, n, 6)
    elec = np.conj(gc)
    up = np.einsum("kc,kjc->kj", w.T, hole[:, 1:, :] * elec[:, :-1, :]).imag
    down = np.einsum("kc,kjc->kj", w.T, hole[:, :-1, :] * elec[:, 1:, :]).imag
    cooper = np.zeros((len(e_grid), n))
    cooper[:, :-1] += up                              # neighbour k = j+1
    cooper[:, 1:] -= down                             # neighbour k = j-1
    cooper *= p["Delta"] / np.pi

    # Current from each lead INTO its site
    leads = []
    for name, lead in _leads(p).items():
        j, gam = lead["site"] - 1, lead["Gamma"]
        if gam == 0:
            continue
        rho = -G[:, j, j].imag / np.pi
        less = (w.T * np.abs(G[:, j, cols]) ** 2).sum(axis=1)
        dens = gam * (rho * fermi_dirac(e_grid, lead["mu"], p["Temp"]) - less / (2 * np.pi))
        leads.append((name, j + 1, dens))
    return bond, cooper, leads


def _current_segments(sys, p):
    """[(energies, step, (bond, cooper, leads))] over every energy segment."""
    reach = _reach([p["muL"], p["muR"], p["muT"]], p["Temp"])
    return [(e, dE, _current_integrands(sys, p, e, G)) for e, dE, G in _segments(sys, reach)]


def compute_current_profile(sys, **opts):
    p = {**sys["Params"], **opts}
    n = p["Nsite"]
    if n < 2:
        return {"Params": p, "Bonds": np.array([]), "BondCurrents": np.array([]),
                "CooperIn": np.array([]), "LeadCurrents": []}
    segs = _current_segments(sys, p)
    leads = segs[0][2][2]
    return {"Params": p, "Bonds": np.arange(1, n),
            "BondCurrents": sum(_trapz(c[0], dE) for _, dE, c in segs),
            "CooperIn": sum(_trapz(c[1], dE) for _, dE, c in segs),
            "LeadCurrents": [{"Lead": name, "Site": site,
                              "Current": sum(_trapz(c[2][k][2], dE) for _, dE, c in segs)}
                             for k, (name, site, _) in enumerate(leads)]}


def compute_current_integrand(sys, kind, key, **opts):
    """Integrand of one current. kind: "bond" (key = j), "sc" (key = site j)
    or "lead" (key = "Left", "Right" or "Tip")."""
    p = {**sys["Params"], **opts}
    es, js, total = [], [], 0.0
    for e, dE, (bond, cooper, leads) in _current_segments(sys, p):
        if kind == "bond":
            dens = bond[:, int(key) - 1]
        elif kind == "sc":
            dens = cooper[:, int(key) - 1]
        else:
            dens = next(d for name, _, d in leads if name == key)
        es.append(e)
        js.append(dens)
        total += _trapz(dens, dE)
    return {"E": np.concatenate(es), "Integrand": np.concatenate(js), "Current": total}


# ---- Occupation: closed form (digamma / logarithm) ------------------------

def _occupation_channels(p):
    """[(0-based column, Gamma, nu)]: electron with +mu, hole with -mu."""
    n = p["Nsite"]
    ch = []
    for site, gam, mu in ((p["siteL"], p["GammaL"], p["muL"]),
                          (p["siteR"], p["GammaR"], p["muR"]),
                          (p["mSite"], p["GammaT"], p["muT"])):
        if gam != 0:
            ch.append((site - 1, gam, mu))
            ch.append((n + site - 1, gam, -mu))
    return ch


def occupation_analytic(lam, R, Rinv, n, channels, temp, eta=0.0):
    """n_j = <a_j^dag a_j> in closed form. lam: eigenvalues of H_eff (Im<0)."""
    lam = lam - 1j * eta                          # equivalent to E -> E + i eta
    lamc = np.conj(lam)
    den = lam[:, None] - lamc[None, :]            # never 0 when Im(lam) < 0
    occ = np.zeros(n)
    for c, gam, nu in channels:
        A = R[:n, :] * Rinv[:, c][None, :]        # residues of G^r_{jc}, (n, dim)
        if temp > 0:
            phi = digamma(0.5 + 1j * (lam - nu) / (2 * np.pi * temp))
            num = phi[:, None] - np.conj(phi)[None, :] - 1j * np.pi
        else:
            phi = np.log(lam - nu)
            num = phi[:, None] - np.conj(phi)[None, :]
        S = np.einsum("jm,mk,jk->j", A, num / den, np.conj(A))
        occ += gam / (2 * np.pi) * S.real
    return occ


def compute_occupation_grid(sys, **opts):
    """Old method: numerical (trapezoid) integral over the energy grid.
    Kept as a cross-check and as a fallback."""
    p = {**sys["Params"], **opts}
    n, temp = p["Nsite"], p["Temp"]
    e_grid, dE, G = sys["eGrid"], sys["dE"], sys["GList"]
    cols, w = _lead_columns_weights(sys, p, e_grid)
    g2 = np.abs(G[:, :n, :][:, :, cols]) ** 2          # (nE, n, 6)
    g_less = np.einsum("ck,kjc->kj", w, g2)
    occ = _trapz(g_less, dE) / (2 * np.pi)
    occ_coarse = _trapz(g_less[::2], 2 * dE) / (2 * np.pi)
    ref_err = np.abs(occ - occ_coarse).max()
    peak = g_less.max()
    edge = max(g_less[0].max(), g_less[-1].max())
    ratio = None if peak == 0 else edge / peak
    ref_ok = ref_err < 1e-3
    edge_ok = ratio is None or ratio < 1e-3
    warns = []
    if not ref_ok:
        warns.append("Narrow peak or Fermi step poorly resolved; increase nE.")
    if not edge_ok:
        warns.append("Spectral tails cut at +-Emax; increase Emax.")
    return {"Params": p, "Sites": np.arange(1, n + 1), "Occupation": occ,
            "Diagnostics": {"Status": "OK" if ref_ok and edge_ok else
                            ("Check grid" if ref_ok or edge_ok else "Unconverged"),
                            "Method": "grid", "RefinementError": ref_err,
                            "BoundaryRatio": ratio, "RefinementOK": ref_ok,
                            "BoundaryOK": edge_ok, "Warnings": warns}}


def compute_occupation(sys, **opts):
    """Occupation number n_j at every site (closed form; does not use the grid).

    muL, muR, muT and Temp can be overridden without recomputing G^r(E).
    If H_eff is ill-conditioned the grid integral is used instead.
    """
    p = {**sys["Params"], **opts}
    n = p["Nsite"]
    cond, err = sys["EigCond"], sys["EigErr"]
    if not (np.isfinite(cond) and cond < 1e10 and err < 1e-8) \
            or np.any(sys["Lam"].imag - p["eta"] >= 0):
        res = compute_occupation_grid(sys, **opts)
        res["Diagnostics"]["Warnings"].insert(
            0, f"H_eff ill-conditioned (cond={cond:.2e}); using the grid.")
        res["Diagnostics"]["Method"] = "grid (fallback)"
        return res
    occ = occupation_analytic(sys["Lam"], sys["R"], sys["Rinv"], n,
                              _occupation_channels(p), p["Temp"], p["eta"])
    # without any lead nothing fixes the occupation (the formula gives 0)
    coupled = p["GammaL"] or p["GammaR"] or p["GammaT"]
    return {"Params": p, "Sites": np.arange(1, n + 1), "Occupation": occ,
            "Diagnostics": {"Status": "OK" if coupled else "Undefined (all Γ = 0)", "Method": "analytic (digamma)",
                            "Condition": cond, "ReconstructionError": err,
                            "RefinementOK": True, "BoundaryOK": True,
                            "Warnings": []}}


# --------------------------------------------------------------------------
# 3. Plots (matplotlib). All accept ax=... and return (fig, ax)
# --------------------------------------------------------------------------

def _axes(ax):
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    return ax.figure, ax


def plot_ldos(sys, sites, ax=None):
    fig, ax = _axes(ax)
    sites = [sites] if isinstance(sites, (int, np.integer)) else list(sites)
    for s in sites:
        e, rho = compute_ldos(sys, s)
        ax.plot(e, rho, lw=2, label=f"Site {s}")
    ax.set(xlabel="Energy E", ylabel=r"LDOS $\rho_j(E)$",
           title=f"Local Density of States ($\\Delta$ = {sys['Params']['Delta']})")
    ax.legend()
    return fig, ax


def plot_conductance(res, ax=None):
    fig, ax = _axes(ax)
    ax.plot(res["vMid"], np.pi * res["gVals"], lw=2)
    ax.set(xlabel="Bias V", ylabel="Conductance G (2e$^2$/h)",
           title=f"{res['Lead']} Junction Conductance (Site {res['Site']})")
    return fig, ax


def plot_iv(res, ax=None):
    fig, ax = _axes(ax)
    ax.plot(res["vGrid"], res["iVals"], lw=2)
    ax.set(xlabel="Bias V", ylabel="Current I",
           title=f"{res['Lead']} Junction I-V Curve (Site {res['Site']})")
    return fig, ax


def plot_wavefunction(sys, state_idx=1, ax=None):
    fig, ax = _axes(ax)
    wf = compute_wavefunction(sys, state_idx)
    ax.plot(wf["Sites"], wf["Total"], "o-", lw=2, label=r"Total $|u|^2+|v|^2$")
    ax.plot(wf["Sites"], wf["Electron"], "s--", label=r"Electron $|u|^2$")
    ax.plot(wf["Sites"], wf["Hole"], "^:", label=r"Hole $|v|^2$")
    ax.set(xlabel="Site Index j", ylabel="Probability Density",
           title=f"State #{state_idx}  (E = {wf['Energy']:.4g})")
    ax.legend()
    return fig, ax


def plot_current_profile(prof, ax=None):
    fig, ax = _axes(ax)
    p = prof["Params"]
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(p["mSite"] - 0.5, color="red", ls="--", lw=1)
    ax.plot(prof["Bonds"], prof["BondCurrents"], "o-", lw=2)
    ax.fill_between(prof["Bonds"], 0, prof["BondCurrents"], alpha=0.2)
    ax.set(xlabel=r"Bond j (Site j $\rightarrow$ j+1)",
           ylabel=r"Bond Current $I_{j\to j+1}$",
           title=f"Spatial Current Profile ($\\Delta$ = {p['Delta']}, Tip at m = {p['mSite']})")
    return fig, ax


def _param_label(pset):
    return "Defaults" if not pset else ", ".join(f"{k} = {v}" for k, v in dict(pset).items())


def plot_occupation(inp, ax=None):
    """Accepts a compute_occupation result, a solve_kitaev system, a parameter
    dict, or a list of parameter dicts to compare."""
    fig, ax = _axes(ax)
    if isinstance(inp, dict) and "Occupation" in inp:
        results, labels = [inp], [None]
    elif isinstance(inp, dict) and "GList" in inp:
        results, labels = [compute_occupation(inp)], [None]
    elif isinstance(inp, dict):
        results, labels = [compute_occupation(solve_kitaev(inp))], [None]
    else:
        results = [compute_occupation(solve_kitaev(ps)) for ps in inp]
        labels = [_param_label(ps) for ps in inp]
    for r, lab in zip(results, labels):
        ax.plot(r["Sites"], r["Occupation"], "o-", lw=2, label=lab)
    p = results[0]["Params"]
    ax.set(ylim=(0, 1), xlabel="Site Index j",
           ylabel=r"Occupation $n_j=\langle c_j^\dagger c_j\rangle$",
           title=(f"Site Number Occupation ($\\mu$ = {p['mu']}, $\\Delta$ = {p['Delta']})"
                  if len(results) == 1 else "Site Number Occupation"))
    if labels[0] is not None:
        ax.legend(fontsize=8)
    return fig, ax
