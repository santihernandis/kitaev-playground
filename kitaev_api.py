"""
kitaev_api.py -- thin layer between kitaev_chain.py and the web UI (Pyodide).

Every function takes/returns JSON strings so data crosses the JS<->Python boundary
without proxy conversions. Runs under Pyodide as well as regular CPython.
"""
import json
import numpy as np
import kitaev_chain as kc

GRID_DE = 0.002          # target energy step
MAX_GRID_BYTES = 200e6   # memory cap for G^r(E)
_sys = None


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _out(d):
    return json.dumps(_clean(d))


def _grid_size(p):
    n = int(p["Nsite"])
    emax = max(5.0, abs(p["mu"]) + 2 * p["tHop"] + 2 * p["Delta"] + 4.0)
    n_mem = int(MAX_GRID_BYTES // (16 * (2 * n) ** 2))
    return int(np.clip(round(2 * emax / GRID_DE) | 1, 2001, max(2001, n_mem)))


def solve(params_json):
    """Solve the chain; params: Nsite, tHop, mu, Delta, GammaL, GammaR, GammaT, mSite."""
    global _sys
    p = json.loads(params_json)
    n = int(p["Nsite"])
    kw = dict(Nsite=n, tHop=float(p["tHop"]), mu=float(p["mu"]), Delta=float(p["Delta"]),
              GammaL=float(p["GammaL"]), GammaR=float(p["GammaR"]), GammaT=float(p["GammaT"]),
              mSite=min(int(p["mSite"]), n))
    kw["nE"] = _grid_size(kw)
    _sys = kc.solve_kitaev(**kw)
    q = _sys["Params"]
    # coupled resonances narrower than about 1.5 grid steps are under-resolved
    width = -2 * _sys["Lam"].imag
    narrow = bool(np.any((width > 1e-7) & (width < 1.5 * _sys["dE"])))
    return _out({"N": q["Nsite"], "nE": q["nE"], "Emax": q["Emax"], "narrow": narrow,
                 "cond": _sys["EigCond"], "mSite": q["mSite"]})


def _bias(b):
    return dict(muL=float(b["muL"]), muR=float(b["muR"]), muT=float(b["muT"]), Temp=float(b["Temp"]))


def occupation(bias_json):
    r = kc.compute_occupation(_sys, **_bias(json.loads(bias_json)))
    return _out({"sites": r["Sites"], "occ": r["Occupation"], "diag": r["Diagnostics"]})


def ldos(sites_json, emin=None, emax=None, npts=1500):
    """LDOS downsampled for plotting (at most npts points, peaks preserved)."""
    out = []
    for s in json.loads(sites_json):
        e, rho = kc.compute_ldos(_sys, int(s))
        step = max(1, len(e) // npts)
        # per-block maximum: narrow peaks survive the downsampling
        m = (len(e) // step) * step
        eb = e[:m].reshape(-1, step).mean(axis=1)
        rb = rho[:m].reshape(-1, step).max(axis=1)
        out.append({"site": int(s), "e": eb, "rho": rb})
    return _out(out)


def wavefunction(idx):
    w = kc.compute_wavefunction(_sys, int(idx))
    return _out({"sites": w["Sites"], "total": w["Total"], "electron": w["Electron"],
                 "hole": w["Hole"], "energy": w["Energy"], "idx": int(idx)})


def spectrum(sweep):
    r = kc.compute_spectrum(_sys, sweep)
    n = r["E"].shape[1] // 2
    return _out({"x": r["X"], "levels": r["E"].T, "low": [n - 1, n], "current": r["Current"],
                 "at": int(np.searchsorted(r["X"], r["Current"])), "tHop": r["Params"]["tHop"]})


def poles():
    r = kc.compute_poles(_sys)
    return _out({"re": r["Re"], "im": r["Im"], "width": r["Width"], "life": r["Lifetime"]})


def pole_sweep():
    r = kc.compute_pole_sweep(_sys, np.linspace(0, 2, 401))
    return _out({"gamma": r["Gamma"], "re": r["Re"], "im": r["Im"],
                 "width": r["Width"], "life": r["Lifetime"]})


def majorana(idx):
    w = kc.compute_majorana(_sys, int(idx))
    return _out({"sites": w["Sites"], "a": w["A"], "b": w["B"], "energy": w["Energy"],
                 "level": w["Level"], "envA": w["EnvA"], "envB": w["EnvB"], "root": w["Root"]})


def current_profile(bias_json):
    r = kc.compute_current_profile(_sys, **_bias(json.loads(bias_json)))
    return _out({"bonds": r["Bonds"], "I": r["BondCurrents"], "tip": r["Params"]["mSite"],
                 "sc": r["CooperIn"],
                 "leads": [{"name": l["Lead"], "site": l["Site"], "I": l["Current"]}
                           for l in r["LeadCurrents"]]})


def current_integrand(kind, key, bias_json):
    r = kc.compute_current_integrand(_sys, kind, key, **_bias(json.loads(bias_json)))
    return _out({"e": r["E"], "j": r["Integrand"], "I": r["Current"]})


def transport(lead, bias_json):
    r = kc.compute_transport(_sys, lead, **_bias(json.loads(bias_json)))
    d = kc.compute_conductance_parts(_sys, lead, **_bias(json.loads(bias_json)))
    return _out({"lead": r["Lead"], "site": r["Site"], "v": r["vGrid"], "i": r["iVals"],
                 "vmid": r["vMid"], "g": np.pi * r["gVals"],
                 "normal": d["Normal"], "andreev": d["Andreev"], "crossed": d["Crossed"]})


def conductance_map(lead, xname, xvals_json, vmax, nv, temp):
    """Columns of G(V, x) for the solved chain, sweeping xname ("mu" or "Delta")."""
    v = np.linspace(-float(vmax), float(vmax), int(nv))
    g = kc.compute_conductance_map({**_sys["Params"], "Temp": float(temp)}, lead, xname,
                                   json.loads(xvals_json), v)
    return _out({"v": v, "g": g.T})
