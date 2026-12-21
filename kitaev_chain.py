"""
kitaev_chain.py -- Python port of KitaevChain.wl

Cadena de Kitaev finita acoplada a tres contactos (Left, Right y Tip movil)
en el formalismo de Keldysh estocastico (Doornenbal, Skantzaris, Stoof).

Diferencia principal respecto a la version de Mathematica
---------------------------------------------------------
El numero de ocupacion n_j ya NO se calcula integrando numericamente sobre una
rejilla de energias. Se usa la forma cerrada

    n_j = sum_c  Gamma_c/(2 pi) * Int dE f(E - nu_c) |G^r_{jc}(E)|^2

con G^r_{jc}(E) = sum_m A^c_{jm} / (E - lam_m)  (lam_m = autovalores de
H_eff = K + Sigma, todos con Im < 0) y

    n_j = sum_c Gamma_c/(2 pi) sum_{m,m'} A_jm conj(A_jm')
              [Phi_c(lam_m) - conj(Phi_c(lam_m')) - i pi] / (lam_m - conj(lam_m'))

    Phi_c(lam) = digamma(1/2 + i (lam - nu_c) / (2 pi T))      (T > 0)
    Phi_c(lam) = Log(lam - nu_c), y se omite el termino i pi   (T = 0)

Canales: electron en el sitio s con nu = mu_lead; hueco en n+s con nu = -mu_lead
(la distribucion de huecos es la de electrones con potencial quimico opuesto).

Si H_eff no es diagonalizable de forma fiable (mal condicionada), se cae
automaticamente a la integral numerica sobre la rejilla de energias.

Convenciones: los indices de sitio (siteL, siteR, mSite, stateIdx) son 1-based,
igual que en la version de Mathematica.
"""

from __future__ import annotations

import numpy as np
from scipy.special import digamma

# --------------------------------------------------------------------------
# Parametros por defecto y utilidades internas
# --------------------------------------------------------------------------

DEFAULT_PARAMS = {
    "Nsite": 10,        # numero de sitios
    "tHop": 1.0,        # hopping t
    "mu": 0.0,          # potencial quimico de la cadena
    "Delta": 0.5,       # apareamiento p-wave
    "siteL": 1,         # sitio acoplado al reservorio izquierdo
    "siteR": None,      # sitio acoplado al reservorio derecho (None -> Nsite)
    "mSite": 2,         # sitio acoplado a la punta (tip)
    "GammaL": 0.5,
    "GammaR": 0.5,
    "GammaT": 0.01,
    "eps": 0.0,         # parte real de las autoenergias
    "muL": 0.0,
    "muR": 0.0,
    "muT": 0.0,
    "Temp": 0.01,
    "eta": 1e-6,        # ensanchamiento infinitesimal de G^r(E)
    "Emax": None,       # corte de energia [-Emax, Emax] (None -> automatico)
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
# 1. Fisica central y solver
# --------------------------------------------------------------------------

def kitaev_hamiltonian(params=None, **opts) -> np.ndarray:
    """Matriz BdG 2N x 2N de la cadena (base de Nambu (a_1..a_N, a_1^dag..a_N^dag))."""
    p = merge_params(params, **opts)
    n, t, mu, d = p["Nsite"], p["tHop"], p["mu"], p["Delta"]
    if n == 1:
        return np.array([[-mu, 0.0], [0.0, mu]])
    K0 = -mu * np.eye(n) - t * (np.eye(n, k=1) + np.eye(n, k=-1))
    D = d * (np.eye(n, k=1) - np.eye(n, k=-1))
    return np.block([[K0, D], [-D, -K0]])


def self_energy_matrix(params=None, **opts) -> np.ndarray:
    """Autoenergia retardada 2N x 2N de los contactos Left, Right y Tip."""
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
    """Diagonaliza H_eff = R diag(lam) R^-1; devuelve (lam, R, Rinv, cond, err)."""
    lam, R = np.linalg.eig(heff)
    Rinv = np.linalg.inv(R)
    cond = np.linalg.cond(R)
    scale = max(np.abs(heff).max(), 1e-300)
    err = np.abs((R * lam[None, :]) @ Rinv - heff).max() / scale
    return lam, R, Rinv, cond, err


def greens_function_grid(heff, zs, eig=None):
    """G^r(z) = (z - H_eff)^-1 para todo z de la rejilla, array (nE, 2N, 2N).

    Se diagonaliza H_eff una vez y se contrasta con la inversa directa en
    algunos puntos; si falla (H_eff casi defectiva) se invierte punto a punto.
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
    """Precalcula G^r(E) en la rejilla y diagonaliza H_eff y la cadena aislada."""
    p = merge_params(params, **opts)
    Kmat = kitaev_hamiltonian(p)
    Sigma = self_energy_matrix(p)
    heff = Kmat + Sigma

    e_grid = np.linspace(-p["Emax"], p["Emax"], int(p["nE"]))
    dE = e_grid[1] - e_grid[0]

    eig = _eig_heff(heff)
    G = greens_function_grid(heff, e_grid + 1j * p["eta"], eig)

    evals, evecs = np.linalg.eigh(Kmat)          # K es real simetrica
    order = np.argsort(np.abs(evals), kind="stable")

    lam, R, Rinv, cond, err = eig
    return {
        "Params": p,
        "eGrid": e_grid,
        "dE": dE,
        "GList": G,
        "Evals": evals[order],
        "Evecs": evecs[:, order].T,              # fila k = autovector k
        "Heff": heff,
        "Lam": lam, "R": R, "Rinv": Rinv,        # para la ocupacion analitica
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


def compute_transport(sys, lead="Tip", **opts):
    p = {**sys["Params"], **opts}
    n, temp, Vmax, nV = p["Nsite"], p["Temp"], p["Vmax"], int(p["nV"])
    e_grid, dE, G = sys["eGrid"], sys["dE"], sys["GList"]

    leads = _leads(p)
    target = leads[lead]
    others = [l for k, l in leads.items() if k != lead]
    jT, gT = target["site"] - 1, target["Gamma"]

    rhoT = -G[:, jT, jT].imag / np.pi
    absG2 = np.abs(G[:, jT, :]) ** 2

    static = np.zeros_like(e_grid)
    for l in others:
        j = l["site"] - 1
        fe = fermi_dirac(e_grid, l["mu"], temp)
        fh = fermi_dirac(e_grid, -l["mu"], temp)
        static += l["Gamma"] * (absG2[:, j] * fe + absG2[:, n + j] * fh)

    v_grid = np.linspace(-Vmax, Vmax, nV)
    dV = v_grid[1] - v_grid[0]
    fe = fermi_dirac(e_grid[None, :], v_grid[:, None], temp)
    fh = fermi_dirac(e_grid[None, :], -v_grid[:, None], temp)
    gless = static[None, :] + gT * (absG2[None, :, jT] * fe + absG2[None, :, n + jT] * fh)
    integrand = gT * (rhoT[None, :] * fe - gless / (2 * np.pi))
    i_vals = _trapz(integrand, dE, axis=1)
    g_vals = (i_vals[2:] - i_vals[:-2]) / (2 * dV)

    return {"Lead": lead, "Site": jT + 1, "Params": p, "vGrid": v_grid,
            "iVals": i_vals, "vMid": v_grid[1:-1], "gVals": g_vals}


def compute_wavefunction(sys, state_idx=1):
    n = sys["Params"]["Nsite"]
    en = sys["Evals"][state_idx - 1]
    vec = sys["Evecs"][state_idx - 1]
    u2 = np.abs(vec[:n]) ** 2
    v2 = np.abs(vec[n:2 * n]) ** 2
    return {"StateIndex": state_idx, "Energy": en, "Sites": np.arange(1, n + 1),
            "Electron": u2, "Hole": v2, "Total": u2 + v2}


def _lead_columns_weights(sys, p, e_grid):
    """Columnas de G^r acopladas a los contactos y sus pesos Gamma * f(E)."""
    n, temp = p["Nsite"], p["Temp"]
    cols, weights = [], []
    for key, g, mu in (("L", p["GammaL"], p["muL"]),
                       ("R", p["GammaR"], p["muR"]),
                       ("T", p["GammaT"], p["muT"])):
        site = {"L": p["siteL"], "R": p["siteR"], "T": p["mSite"]}[key]
        cols += [site - 1, n + site - 1]
        weights += [g * fermi_dirac(e_grid, mu, temp), g * fermi_dirac(e_grid, -mu, temp)]
    return cols, np.array(weights)          # (6,), (6, nE)


def compute_current_profile(sys, **opts):
    p = {**sys["Params"], **opts}
    n, t = p["Nsite"], p["tHop"]
    if n < 2:
        return {"Params": p, "Bonds": np.array([]), "BondCurrents": np.array([])}
    e_grid, dE, G = sys["eGrid"], sys["dE"], sys["GList"]
    cols, w = _lead_columns_weights(sys, p, e_grid)
    gc = G[:, :n, :][:, :, cols]                      # (nE, n, 6)
    prod = gc[:, 1:, :] * np.conj(gc[:, :-1, :])      # (nE, n-1, 6)
    im_m = np.einsum("kc,kjc->kj", w.T, prod).imag    # (nE, n-1)
    return {"Params": p, "Bonds": np.arange(1, n),
            "BondCurrents": (t / np.pi) * _trapz(im_m, dE)}


# ---- Ocupacion: forma cerrada (digamma / logaritmo) -----------------------

def _occupation_channels(p):
    """[(columna 0-based, Gamma, nu)]: electron con +mu, hueco con -mu."""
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
    """n_j = <a_j^dag a_j> en forma cerrada. lam: autovalores de H_eff (Im<0)."""
    lam = lam - 1j * eta                          # equivale a E -> E + i eta
    lamc = np.conj(lam)
    den = lam[:, None] - lamc[None, :]            # nunca 0 si Im(lam) < 0
    occ = np.zeros(n)
    for c, gam, nu in channels:
        A = R[:n, :] * Rinv[:, c][None, :]        # residuos de G^r_{jc}, (n, dim)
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
    """Metodo antiguo: integral numerica (trapecio) sobre la rejilla de energias.
    Se conserva como comprobacion cruzada y como alternativa."""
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
        warns.append("Pico estrecho o escalon de Fermi mal resuelto; aumenta nE.")
    if not edge_ok:
        warns.append("Colas espectrales cortadas en +-Emax; aumenta Emax.")
    return {"Params": p, "Sites": np.arange(1, n + 1), "Occupation": occ,
            "Diagnostics": {"Status": "OK" if ref_ok and edge_ok else
                            ("Check grid" if ref_ok or edge_ok else "Unconverged"),
                            "Method": "grid", "RefinementError": ref_err,
                            "BoundaryRatio": ratio, "RefinementOK": ref_ok,
                            "BoundaryOK": edge_ok, "Warnings": warns}}


def compute_occupation(sys, **opts):
    """Numero de ocupacion n_j en cada sitio (forma cerrada; no usa la rejilla).

    Se pueden sobreescribir muL, muR, muT y Temp sin recalcular G^r(E).
    Si H_eff esta mal condicionada se usa la integral sobre la rejilla.
    """
    p = {**sys["Params"], **opts}
    n = p["Nsite"]
    cond, err = sys["EigCond"], sys["EigErr"]
    if not (np.isfinite(cond) and cond < 1e10 and err < 1e-8) \
            or np.any(sys["Lam"].imag - p["eta"] >= 0):
        res = compute_occupation_grid(sys, **opts)
        res["Diagnostics"]["Warnings"].insert(
            0, f"H_eff mal condicionada (cond={cond:.2e}); se usa la rejilla.")
        res["Diagnostics"]["Method"] = "grid (fallback)"
        return res
    occ = occupation_analytic(sys["Lam"], sys["R"], sys["Rinv"], n,
                              _occupation_channels(p), p["Temp"], p["eta"])
    return {"Params": p, "Sites": np.arange(1, n + 1), "Occupation": occ,
            "Diagnostics": {"Status": "OK", "Method": "analytic (digamma)",
                            "Condition": cond, "ReconstructionError": err,
                            "RefinementOK": True, "BoundaryOK": True,
                            "Warnings": []}}


# --------------------------------------------------------------------------
# 3. Graficas (matplotlib). Todas aceptan ax=... y devuelven (fig, ax)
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
    """Acepta un resultado de compute_occupation, un sistema de solve_kitaev,
    un dict de parametros, o una lista de dicts de parametros para comparar."""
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
