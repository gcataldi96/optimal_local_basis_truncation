# Data and code for "Optimal local basis truncation of lattice quantum many-body systems"

P. Majcen, G. Cataldi, P. Silvi, and S. Montangero, Commun. Phys. (2026), [arXiv:2509.17975](https://arxiv.org/abs/2509.17975).

This repository contains the datasets and the Python script used to reproduce the figures and Table I of the paper.
The canonical datasets are stored as compressed NumPy archives in `data/`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python make_all_figures.py
```

or, with Conda:

```bash
conda env create -f environment.yml
conda activate optimal-local-basis-truncation
python make_all_figures.py
```

This writes Figs. 2-7 into `figures/` and prints Table I (also saved as `figures/table1.txt`).
If a LaTeX installation is found (`latex`, `dvipng`), the text is typeset with LaTeX as in the paper; otherwise matplotlib's built-in mathtext with Computer Modern fonts is used, and no LaTeX installation is required. Set `LBO_USETEX=0` (or `1`) to force either mode.

## Repository scripts

- `make_all_figures.py`: generates Figs. 2-7 and Table I from the committed `data/*.npz` files.
- `plotting_common.py`: shared plotting style and helpers.

Fig. 1 and the Supplementary Figs. S1-S3 are schematics and are not generated from data. The row frames and titles of Fig. 5 and the super-site lattice sketch of Fig. 6(a) were added with a vector-graphics editor; `make_all_figures.py` leaves panel (a) of Fig. 6 empty.

## Data files

Every array is exactly the quantity plotted in the paper. Keys start with the letter of the panel they feed (`b_...` for panel (b)); parameters shared by several panels and the keys of single-panel figures have no prefix. The energy-convergence panels store, for each basis, the local dimension `{basis}_d` and the ground-state energy error `{basis}_delta` $= \Delta = |E_d - E_d^{\max}|$, with `basis` in `fock`, `exact`, `optimal` (and `augmented`) for the scalar field theories and `irrep`, `optimal` for the lattice gauge theories. Ratio arrays are indexed as `ratio[k, i]`, with the target accuracy $\Delta$ = `delta_targets[k]` (same panel prefix) and the coupling given by the panel's x-axis array.

| File | Figure | Content |
| --- | --- | --- |
| `fig2_sine_gordon.npz` | 2 | (1+1)D sine-Gordon model, MPS on $N = 32$ sites with $\chi = 64$. (a) `a_vertex[i, j]` $= \langle e^{i\beta\varphi}\rangle$ at $\beta^2$ = `a_beta2[i]` and $m_0^2$ = `a_m02[j]`; (b, c) energy convergence at $\beta^2 = 0.9$ and $m_0^2 = 0.2$ (b), $0.8$ (c), with the optimal basis from 3-site MF; (d) `d_ratio` versus `d_m02` |
| `fig3_phi4.npz` | 3, Table I | $\varphi^4$ theory at $\lambda$ = `lam` $= 0.6$. (1+1)D, $N = 64$ chain: (a) $\langle\varphi\rangle$ versus `a_mu02` in the Fock (`a_phi_fock`) and optimal (`a_phi_optimal`) bases; (b, c) energy convergence at $\mu_0^2 = -0.6$ (b), $-1$ (c), with the optimal basis from 8-site MF; (d) `d_ratio` versus `d_mu02`. (2+1)D, $\Lambda = 8\times8$: (e) $\lvert\langle\varphi\rangle\rvert$ in the Fock (`e_phi_fock` at `e_mu02_fock`) and optimal (`e_phi_optimal` at `e_mu02_optimal`) bases; (f, g) energy convergence at $\mu_0^2 = 1$ (f), $4$ (g), with the optimal basis from the mean RDM on $\Lambda = 4\times4$; (h) `h_ratio` versus `h_mu02`, evaluated from the qubit-register sizes $n_q$ of Fig. 7 as $\mathcal{R} = 2^{n_{\rm opt}(\Delta)}/2^{n_{\rm Fock}(10^{-8})}$, i.e. on power-of-two padded local dimensions and always relative to the Fock register at $\Delta = 10^{-8}$ |
| `fig4_augmentation.npz` | 4 | (1+1)D $\varphi^4$ theory at $\mu_0^2 = -0.6$, $\lambda = 0.6$, MPS on $N = 64$ sites with $\chi = 100$: energy convergence in the Fock, exact, optimal (2-site MF) and augmented optimal bases; `residual_tolerance` is the orthogonality tolerance $r$ of the augmentation step |
| `fig5_lgt.npz` | 5 | ED. (1+1)D SU(2) Yang-Mills theory with dynamical matter, $N = 10$ sites in PBC: (a) `a_casimir[i, j]` $= \langle\hat{E}^2\rangle$ at $m$ = `a_m[i]` and $g^2$ = `a_g2[j]`; panels (b-d) are at $g^2$ = `a_g2_cut` $= 0.1$ (dashed line); (b, c) energy convergence at $m \simeq 0.042$ (b), $1$ (c), in the irrep basis ($j_{\max} = 1/2, \dots, 9/2$) and in the optimal basis; (d) `d_ratio` $= d_{\rm opt}/d_{\max}$ versus `d_m`. (2+1)D pure QED on $\Lambda = 3\times2$ in PBC: (e) `e_casimir[l, j]` $= \langle\hat{E}^2\rangle$ for the irrep truncation $j_{\max}$ = `e_jmax[l]` at $g^2$ = `e_g2[j]`; (f, g) energy convergence at $g^2 \simeq 0.178$ (f), $1$ (g), in the irrep basis ($j_{\max} = 1, \dots, 8$) and in the optimal basis; (h) `h_ratio` versus `h_g2` |
| `fig6_qed_plaquette.npz` | 6 | ED of (2+1)D pure QED on $\Lambda = 4\times4$ with open boundaries at $j_{\max}$ = `jmax` $= 3$, partitioned into four $2\times2$ super-sites, at the gauge couplings `g2`; `ref_energy` is the exact dressed-site ground-state energy $E_{\tilde{d}}^{\max}$ and `d_max` $= 1049$ the complete block-basis dimension. (b) `b_eigenvalues[g, k]`: eigenvalues of the RDM of one $2\times2$ block in descending order (round-off negatives set to zero); (c) `c_dtilde[g, e]` (the largest of the four super-site dimensions) and `c_delta[g, e]` for the RDM truncation thresholds $\varepsilon$ = `c_epsilon[e]`; (d) is obtained from (c) in `make_all_figures.py` as the smallest $\tilde{d}$ with $\Delta$ below each target, divided by `d_max`; (e) `e_irrep_delta[l, g]`: energy error of the dressed-site ground state at $j_{\max}$ = `e_jmax[l]` (super-site dimension `e_irrep_dtilde[l]`), compared with (c) at the couplings `g2[e_g2_index]` |
| `fig7_qubits.npz` | 7 | (2+1)D $\varphi^4$ theory on $\Lambda = 8\times8$ at $\lambda = 0.6$: qubit-register sizes `nq_fock` (Fock basis, $\Delta = 10^{-8}$) and `nq_optimal[k, i]` (optimal basis, $\Delta$ = `delta_targets[k]`) versus `mu02` |

Table I is computed by `make_all_figures.py` from the Fig. 3(f) data: each row takes the optimal-basis error at $d_{\rm opt} = 4, 6, 8, 10$ as target accuracy and the smallest Fock dimension reaching it. The number of nonzero entries of $\{\varphi, \pi^2, \varphi^2, \varphi^4\}$ is $\mathcal{N}_{\rm Fock} = 13 d_{\rm Fock} - 22$ in the truncated Fock basis and $\mathcal{N}_{\rm opt} = 4 d_{\rm opt}^2$ for the (dense) projected operators.

## Simulation software

All tensor-network simulations were performed with Quantum TEA ([qtealeaves](https://doi.org/10.5281/zenodo.14883066), [qredtea](https://doi.org/10.5281/zenodo.14883296)); the exact-diagonalization simulations of lattice gauge theories were performed with [ed-lgt](https://doi.org/10.5281/zenodo.11145318).

## Dependencies

- `numpy`
- `matplotlib`

## Citation

If you use this repository, please cite the paper and this dataset (see `CITATION.cff`).
