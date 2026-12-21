"""
kitaev_api.py -- capa fina entre kitaev_chain.py y la interfaz web (Pyodide).

Todas las funciones reciben/devuelven JSON (str) para cruzar la frontera JS<->Python
sin conversiones de proxies. Corre tanto en Pyodide como en CPython normal.
"""
import json
import numpy as np
import kitaev_chain as kc

GRID_DE = 0.002          # paso de energia objetivo
MAX_GRID_BYTES = 200e6   # tope de memoria de G^r(E)
_sys = None


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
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
    """Resuelve la cadena; params: Nsite,tHop,mu,Delta,GammaL,GammaR,GammaT,mSite."""
    global _sys
    p = json.loads(params_json)
    n = int(p["Nsite"])
    kw = dict(Nsite=n, tHop=float(p["tHop"]), mu=float(p["mu"]), Delta=float(p["Delta"]),
              GammaL=float(p["GammaL"]), GammaR=float(p["GammaR"]), GammaT=float(p["GammaT"]),
              mSite=min(int(p["mSite"]), n))
    kw["nE"] = _grid_size(kw)
    _sys = kc.solve_kitaev(**kw)
    q = _sys["Params"]
    return _out({"N": q["Nsite"], "nE": q["nE"], "Emax": q["Emax"],
                 "cond": _sys["EigCond"], "mSite": q["mSite"]})


def _bias(b):
    return dict(muL=float(b["muL"]), muR=float(b["muR"]), muT=float(b["muT"]), Temp=float(b["Temp"]))


def occupation(bias_json):
    r = kc.compute_occupation(_sys, **_bias(json.loads(bias_json)))
    return _out({"sites": r["Sites"], "occ": r["Occupation"], "diag": r["Diagnostics"]})


def ldos(sites_json, emin=None, emax=None, npts=1500):
    """LDOS submuestreada para dibujar (maximo npts puntos, conservando los picos)."""
    out = []
    for s in json.loads(sites_json):
        e, rho = kc.compute_ldos(_sys, int(s))
        step = max(1, len(e) // npts)
        # maximo local por bloque: no se pierden picos estrechos al submuestrear
        m = (len(e) // step) * step
        eb = e[:m].reshape(-1, step).mean(axis=1)
        rb = rho[:m].reshape(-1, step).max(axis=1)
        out.append({"site": int(s), "e": eb, "rho": rb})
    return _out(out)


def wavefunction(idx):
    w = kc.compute_wavefunction(_sys, int(idx))
    return _out({"sites": w["Sites"], "total": w["Total"], "electron": w["Electron"],
                 "hole": w["Hole"], "energy": w["Energy"], "idx": int(idx)})


def current_profile(bias_json):
    r = kc.compute_current_profile(_sys, **_bias(json.loads(bias_json)))
    return _out({"bonds": r["Bonds"], "I": r["BondCurrents"], "tip": r["Params"]["mSite"]})


def transport(lead, bias_json):
    r = kc.compute_transport(_sys, lead, **_bias(json.loads(bias_json)))
    return _out({"lead": r["Lead"], "site": r["Site"], "v": r["vGrid"], "i": r["iVals"],
                 "vmid": r["vMid"], "g": np.pi * r["gVals"]})
