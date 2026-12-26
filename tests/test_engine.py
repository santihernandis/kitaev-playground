"""Engine tests. Run with `python tests/test_engine.py` or `pytest`."""
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import kitaev_api as api  # noqa: E402
import kitaev_chain as kc  # noqa: E402

# numpy 2.0 + Accelerate (macOS) emits spurious floating point warnings in matmul
warnings.filterwarnings("ignore", message=".*encountered in matmul")

BIAS = dict(muL=0.8, muR=-0.8, muT=0.3, Temp=0.02)
EQUILIBRIUM = dict(muL=0.0, muR=0.0, muT=0.0, Temp=0.02)
CASES = [
    {},
    dict(Nsite=3, mSite=1),                        # tip on the left lead site
    dict(Nsite=24, mSite=24, mu=0.7),              # tip on the right lead site
    dict(Delta=0.0),
    dict(mu=3.0),
    dict(mu=-3.0),
    dict(GammaT=0.0),
    dict(GammaL=0.0),
    dict(GammaL=0.0, GammaR=0.0),
]


def _solve(**kw):
    p = dict(Nsite=10, tHop=1.0, mu=0.0, Delta=0.5,
             GammaL=0.5, GammaR=0.5, GammaT=0.01, mSite=2)
    p.update(kw)
    api.solve(json.dumps(p))          # same grid as the web app
    return api._sys


def test_charge_conservation_per_site():
    for kw in CASES:
        s = _solve(**kw)
        for temp in (0.005, 0.02, 0.5):
            r = kc.compute_current_profile(s, **{**BIAS, "Temp": temp})
            bonds = np.r_[0.0, r["BondCurrents"], 0.0]
            net = bonds[:-1] - bonds[1:] + r["CooperIn"]
            for lead in r["LeadCurrents"]:
                net[lead["Site"] - 1] += lead["Current"]
            # the residual is the leak into the eta broadening
            assert np.abs(net).max() < 1e-5, (kw, temp, np.abs(net).max())


def test_integrands_match_totals():
    s = _solve(mSite=4)
    r = kc.compute_current_profile(s, **BIAS)
    wanted = [("bond", j + 1, x) for j, x in enumerate(r["BondCurrents"])]
    wanted += [("sc", j + 1, x) for j, x in enumerate(r["CooperIn"])]
    wanted += [("lead", l["Lead"], l["Current"]) for l in r["LeadCurrents"]]
    for kind, key, total in wanted:
        c = kc.compute_current_integrand(s, kind, key, **BIAS)
        assert np.isclose(c["Current"], total, rtol=0, atol=1e-12), (kind, key)
        assert np.isclose(np.trapezoid(c["Integrand"], c["E"]), total, rtol=0, atol=1e-10)


def test_conductance_parts_sum_to_transport():
    for kw in CASES:
        s = _solve(**kw)
        for lead in ("Tip", "Left", "Right"):
            bias = {**BIAS, "Temp": 0.05}
            t = kc.compute_transport(s, lead, **bias)
            d = kc.compute_conductance_parts(s, lead, **bias)
            total = d["Normal"] + d["Andreev"] + d["Crossed"]
            assert np.allclose(d["V"], t["vMid"])
            assert np.abs(np.pi * t["gVals"] - total).max() < 2e-3, (kw, lead)
            for part in ("Normal", "Andreev", "Crossed"):
                assert d[part].min() > -1e-12


def test_zero_current_at_equilibrium():
    for kw in CASES:
        r = kc.compute_current_profile(_solve(**kw), **EQUILIBRIUM)
        values = list(r["BondCurrents"]) + list(r["CooperIn"])
        values += [l["Current"] for l in r["LeadCurrents"]]
        assert np.abs(values).max() < 5e-5, (kw, np.abs(values).max())


def test_occupation_analytic_vs_grid():
    # wide, fine grid: the grid integral loses the Lorentzian tails beyond Emax
    for temp in (0.0, 0.02, 0.5):
        s = kc.solve_kitaev(Nsite=4, GammaT=0.2, Emax=100.0, nE=100001)
        bias = {**BIAS, "Temp": max(temp, 1e-12)}
        grid = kc.compute_occupation_grid(s, **bias)["Occupation"]
        exact = kc.compute_occupation(s, **{**BIAS, "Temp": temp})["Occupation"]
        assert np.abs(exact - grid).max() < 3e-3, (temp, np.abs(exact - grid).max())


def test_occupation_is_physical():
    for kw in CASES:
        s = _solve(**kw)
        for temp in (0.005, 0.5):
            occ = kc.compute_occupation(s, **{**BIAS, "Temp": temp})["Occupation"]
            assert np.all((occ > -1e-6) & (occ < 1 + 1e-6)), (kw, temp)


def test_majorana_zero_bias_peak_is_quantised():
    s = _solve(Delta=1.0, mSite=1, GammaT=0.0)
    for lead in ("Left", "Right"):
        d = kc.compute_conductance_parts(s, lead, Temp=0.005)
        i = np.argmin(np.abs(d["V"]))
        total = d["Normal"][i] + d["Andreev"][i] + d["Crossed"][i]
        assert abs(total - 1.0) < 5e-3, total          # units of 2e^2/h
        t = kc.compute_transport(s, lead, Temp=0.005)
        assert abs(np.pi * t["gVals"][i] - 1.0) < 5e-3


def test_all_gamma_zero():
    s = _solve(GammaL=0.0, GammaR=0.0, GammaT=0.0)
    r = kc.compute_occupation(s, **BIAS)
    assert np.all(np.isfinite(r["Occupation"]))
    assert r["Diagnostics"]["Status"].startswith("Undefined")
    prof = kc.compute_current_profile(s, **BIAS)
    assert prof["LeadCurrents"] == []
    assert np.all(np.isfinite(prof["BondCurrents"]))


def test_json_api():
    """Every bridge call returns valid JSON at the parameter extremes."""
    for kw in (dict(Nsite=3, tHop=0.1, mu=3.0, Delta=0.0),
               dict(Nsite=24, tHop=2.0, mu=-3.0, Delta=1.5, GammaL=2.0, GammaT=1.0)):
        s = _solve(**kw)
        for temp in (0.005, 0.5):
            bias = json.dumps(dict(muL=10, muR=-10, muT=0, Temp=temp))
            json.loads(api.occupation(bias))
            json.loads(api.current_profile(bias))
            json.loads(api.transport("Tip", bias))
            json.loads(api.current_integrand("bond", "1", bias))
        json.loads(api.ldos("[1, 3]"))
        json.loads(api.wavefunction(2 * s["Params"]["Nsite"]))


def test_grid_fallback_is_serialisable():
    s = _solve()
    s["EigCond"] = 1e11                # force the ill-conditioned branch
    r = json.loads(api.occupation(json.dumps(BIAS)))
    assert r["diag"]["Method"] == "grid (fallback)"


def test_defective_heff_does_not_raise():
    heff = np.array([[-1j, 1.0], [0.0, -1j]])          # Jordan block
    eig = kc._eig_heff(heff)
    zs = np.array([0.0, 1.0])
    G = kc.greens_function_grid(heff, zs, eig)
    assert np.allclose(G[1], np.linalg.inv(np.eye(2) - heff))


def test_currents_cover_large_bias():
    """Biases beyond Emax must not truncate the current integrals."""
    s = _solve(Nsite=4, GammaT=0.3)
    wide = kc.solve_kitaev(Nsite=4, GammaT=0.3, Emax=30.0, nE=30001)
    bias = dict(muL=10.0, muR=-10.0, muT=4.0, Temp=0.1)
    assert s["Params"]["Emax"] < 10
    a, b = (kc.compute_current_profile(x, **bias) for x in (s, wide))
    for key in ("BondCurrents", "CooperIn"):
        assert np.abs(a[key] - b[key]).max() < 1e-5, key
    for x, y in zip(a["LeadCurrents"], b["LeadCurrents"]):
        assert abs(x["Current"] - y["Current"]) < 1e-5
        c = kc.compute_current_integrand(s, "lead", x["Lead"], **bias)
        assert np.isclose(np.trapezoid(c["Integrand"], c["E"]), x["Current"], atol=1e-10)
    u, w = (kc.compute_transport(x, "Tip", **bias, nV=61) for x in (s, wide))
    assert np.abs(u["iVals"] - w["iVals"]).max() < 1e-5


def test_narrow_resonance_flag():
    base = dict(Nsite=10, tHop=1.0, mu=0.0, Delta=0.5, GammaT=0.01, mSite=2)
    flag = lambda g: json.loads(api.solve(json.dumps({**base, "GammaL": g, "GammaR": g})))["narrow"]
    assert not flag(0.5)
    assert flag(0.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
