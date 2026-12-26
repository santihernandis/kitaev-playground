# Kitaev Chain Playground

Interactive explorer for a finite Kitaev chain with Majorana end modes, coupled to three leads: Left (first site), Right (last site) and a Tip on any site. The physics runs in your browser (Python via Pyodide, plots via Plotly); there is no server-side computation.

**Live:** <https://santihernandis.github.io/kitaev-playground/>

## Using it

Set the chain and couplings ($N$ from 3 to 24, $t$, $\mu$, $\Delta$, $\Gamma_L$, $\Gamma_R$, $\Gamma_T$, tip site `mSite`) and press **Solve / Update Chain**. Lead potentials $\mu_L, \mu_R, \mu_T$ and temperature update the plots without re-solving. Presets: Majorana, Normal, Biased. The **Theory** button shows the formulas.

| Tab | Shows |
| --- | --- |
| Occupation | Site occupation $n_j$; curves can be pinned for comparison. |
| LDOS | Local density of states on the selected sites. |
| Wavefunction | Eigenstates of the isolated chain, in the electron/hole or Majorana basis (with a zero-mode envelope in the topological phase). |
| Spectrum | Levels of the isolated chain versus $\mu$ or $\Delta$, with the lowest $\lvert E\rvert$ pair highlighted. |
| Current Profile | Hopping, Cooper-pair and lead currents as a diagram (click an arrow for its formula and energy integrand), or a plot of the hopping current per bond. |
| Transport (I-V & G) | $I$-$V$ curve of one lead and its differential conductance split into normal, local Andreev and crossed Andreev parts. |
| Poles | Poles of $G^r$ in the complex plane, optionally swept over $\Gamma_L=\Gamma_R$ from 0 to 2. |
| G Map | Conductance of one lead versus bias and $\mu$ or $\Delta$ (press **Compute map**). |

## CSV and links

- **Download CSV** exports the data of the visible plots (or the table of currents in the diagram view), with the parameters in `#` comment lines.
- **Copy link** stores the chain parameters, lead potentials, temperature and active tab in the URL. Other view options (selected lead, sites, swept parameter, pinned curves and so on) are not stored.

## Model

$$H=-\mu\sum_{j=1}^{N}c_j^\dagger c_j+\sum_{j=1}^{N-1}\left(-t\,c_j^\dagger c_{j+1}+\Delta\,c_j^\dagger c_{j+1}^\dagger+\mathrm{h.c.}\right)$$

Each lead $\ell$ adds a wide-band self-energy $-i\Gamma_\ell/2$ to the electron and hole components of its site, and the retarded Green's function is computed from the Bogoliubov-de Gennes Hamiltonian. The formalism is the stochastic Keldysh approach of Doornenbal, Skantzaris and Stoof. Units are $e=\hbar=k_B=1$; conductance is given in $2e^2/h$. Potentials are measured from the superconductor.

Occupations are evaluated in closed form with digamma functions (falling back to numerical integration if the effective Hamiltonian is ill-conditioned). Currents and conductances are integrated numerically.

## Limitations

- Spinless and non-interacting; $\Delta$ is fixed, not self-consistent.
- Leads have constant $\Gamma$ and no real part of the self-energy.
- Steady state only.
- Wavefunctions and the Spectrum tab refer to the isolated chain.
- Numerical integrals use a finite energy grid, so very narrow resonances may be under-resolved.

## Run locally

```sh
python3 -m http.server
```

Run it from the repository root and open <http://localhost:8000>. Opening `index.html` directly as a file does not work. An internet connection is needed, since Pyodide, Plotly and KaTeX are loaded from CDNs.

## Tests

Requires NumPy 2.0 or later and SciPy.

```sh
python3 tests/test_engine.py   # or: pytest tests/test_engine.py
```

## Files

| Path | Contents |
| --- | --- |
| `index.html` | User interface, plots and theory text. |
| `kitaev_chain.py` | Physics engine (a Python port of `KitaevChain.wl`, which is not included here). |
| `kitaev_api.py` | JSON bridge between the engine and the page. |
| `tests/test_engine.py` | Engine tests. |
| `favicon.svg`, `logo.svg`, `apple-touch-icon.png` | Icons and logo. |
| `.nojekyll` | Disables Jekyll processing on GitHub Pages. |
