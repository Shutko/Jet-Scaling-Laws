# AmiraliCode

NTK spectra and kernel-regression learning curves of jet events. One function does everything for one event type:
`run_all(key)` in `pipeline.py`, with `key` a dict of the physics choices (`keys.py`): the process, energy, alpha_s
and quark masses of the Pythia events, M, the feature set, the labelled target, the network's depth, whether the
standardized feature vectors are normalized (`normalize`: none, 1 or sqrt(n0)) and its bias variance (`sb2`). Everything
else is what it calls.

## The call tree

```
run_all(key)                                          pipeline.py
├─ make_events(key, n_rows)                           seed files of 1e5 Pythia events until the row table is full
│  └─ generate_seed → gen_Zqq.generate, save         Z → q q̄ with a parton shower; the partons after each emission
├─ make_features(key)                                 one feature file per seed file
│  └─ features_of_seed → EFP_Vvertex_features_generation.efps_chunked → efps → graphs, measure   (V = 3: EFP_3vertex_...)
├─ make_targets(key)                                  one label file per seed file
│  └─ target_of_seed → targets.TARGETS[target]        thrust
├─ save_spectra(key, N, s)                            the sample and its half, standardized (keys.standardized_rows)
│  ├─ spectrum.reduce_gpu(X)                          one dense reduction per matrix
│  │  ├─ ntk_gpu.kernel_full_gpu → ntk_gpu            K(x_i, x_j) on the GPU, the whole n × n matrix
│  │  └─ spectrum.sytrd_gpu                           K = Q T Qᵀ, T tridiagonal (cuSOLVER); Q's reflectors stay in K's memory
│  ├─ spectrum.all_eigenvalues (LAPACK sterf, CPU)    all n eigenvalues → λ_k / n → spectra/L4_N<n>_s<s>.npy
│  ├─ spectrum.qt_vector_gpu                          Qᵀ y on the GPU; then K's memory is freed
│  ├─ spectrum.target_powers (LAPACK stemr, CPU)      p_j = (z_j · Qᵀy)² / n from T's eigenvectors z_j, in index ranges (stemr_cuts)
│  └─ spectrum.tail_sum                               T(k) = Σ_{j ≥ k} p_j → tails/<target>/; K-random: p_j = λ_j → tails/K-random/
├─ save_krr_draws(key, p_max, n_draws)                one set of KRR draws
│  ├─ draws → keys.draw_slices, standardized_rows     each draw's training and test rows
│  ├─ read_ahead                                      the next draw read while the GPU works
│  └─ krr_gpu.krr_gpu(X_train, y_train, X_test, y_test, depth, targets)
│     ├─ checkpoints                                  the P' grid, 60 per decade
│     ├─ cholesky_train_gpu → kernel_panels_gpu, potrf_gpu      K_P = L Lᵀ in panels; rho
│     ├─ train_labels_gpu → forward_solve_gpu                   z = L⁻¹ y
│     └─ test_errors_gpu → ntk_gpu, forward_solve_gpu           each test event's e² at every P', both targets
│        → L(P') per draw → krr/<target>/L4_P<p_max>_NT<n_test>_gpu.npz
└─ plots.ntk_r_krr.save_all(key)                     the three figures and the exponents → plots/NTK-r-KRR/<ev>/…

post_processing.py, beside it: load_spectra, spectrum_mean, richardson_*, fit_alpha, fit_r, fit_gamma, local_exponents (a(k)),
local_rs (r(k)), load_tails, load_krr_draws, krr_table, KRR_final_loss_fn (L(P') and its SEM over the draws).
```

## The files

| file | holds |
|---|---|
| `keys.py` | the key, `event_name`, `kernel_name`, `paths`, the sizes of the study (globals), the row table (`layout`, `sample_slices`, `draw_slices`), the readers (`read_rows`, `standardization`, `normalize_rows`, `standardized_rows`), the command-line flags |
| `ntk_gpu.py` | the NTK: its recursion (module docstring), `EPS`, `SW2`, `SB2`, `ntk_gpu`, `ntk_diag`, `kernel_panels_gpu` (KRR), `kernel_full_gpu` (the spectrum) |
| `spectrum.py` | the dense eigensolver: `trusted_k`, `spectrum_gpu` (all eigenvalues), `reduce_gpu`, `sytrd_gpu`, `all_eigenvalues`, `qt_vector_gpu`, `target_powers` (dstemr in index ranges, `stemr_ranges`, `stemr_cuts`), `tail_sum` |
| `krr_gpu.py` | one KRR run: `krr_gpu`, `checkpoints`, `cholesky_train_gpu`, `potrf_gpu`, `train_labels_gpu`, `forward_solve_gpu`, `test_errors_gpu` |
| `pipeline.py` | `run_all`, the `make_*` and `save_*` steps, the command line |
| `post_processing.py` | reading the saved files; the means, SEMs, Richardson extrapolations, local exponents, the pooled KRR loss |
| `gen_Zqq.py` | Pythia: `settings`, `generate` (final state and the snapshots after each emission), `save` |
| `EFP_Vvertex_features_generation.py` | the EFPs of multigraphs with at most V vertices and D edges, optionally without the graphs that cannot be M-coloured; V = 3 is passed to `EFP_3vertex_features_generation.py` |
| `targets.py` | the labelled targets: `thrust`, `TARGETS` |
| `ETC/LEGACY_ntk_cpu.py`, `ETC/LEGACY_krr_cpu.py` | the CPU NTK, spectrum and KRR on the old event layout; nothing live imports them (`ntk_gpu` = `ntk` bit for bit; the GPU KRR = the CPU KRR to rounding) |
| `ETC/LEGACY_spectrum_krylov.py` | the block-Krylov top-N/30 spectrum, the CPU full spectrum and the tails from eigenvectors, with their pipeline steps, as they ran until 2026-12-12; a record, not imported by anything |
| `jobs/` | the sbatch files (`events`, `features`, `spectra`, `krr`), the key they pass (`key.sh`), the environments |
| `ETC/` | the LEGACY files and the experiments as they were run (SEM_Experimentation, Richardson_Exploration, the whitened-ridge notebooks) |
| `plots/ntk_r_krr.py` | the three figures of a key (the NTK spectrum with a(k), the r plot with r(k), the KRR learning curve with γ(P')), the exponents α, r, γ with their uncertainties, `save_all` |
| `plots/NTK-r-KRR/` | the saved figures and exponent tables, `<event name>/M<M>_<features>_<kernel>_<target>_L<depth>/` |
| `notebooks/NTK-r-KRR.ipynb` | the same figures for a list of keys, with fit windows chosen live, and a table of the exponents |

A job: `python pipeline.py --steps spectra --process Zqq --ecm 91.188 --alpha-s 0.1365 --alpha-s-running --massive --M 3
--features efpV3D20 --target thrust --depth 4 --normalize none --sb2 0.1`. CPU jobs import neither cupy nor Pythia; the GPU modules are imported
inside the steps that need them.

## The data

`data/<stage>/<event name>/M<M>/<features>/<kernel>/<target>/…`: each stage's folder is named by the key fields it
depends on. The event name is `Zqq_E91.188_as0.1365running_massive` (process, ecm, alpha_s and whether it runs,
massless or massive quarks). With massless quarks the EFPs of graphs that cannot be coloured with M colours vanish and
are dropped from the features; with Pythia's masses they are kept (`drop_noncolourable` in the EFP code). The kernel
name (`keys.kernel_name`) is the normalization and the bias variance: `std_sb0.1` (standardized only, σ_b² = 0.1,
the default), `norm1_sb0`, `normsqrtn0_sb0.1`. With `normalize` "1" or "sqrt_n0" each standardized feature vector is
scaled to that norm (`keys.normalize_rows`) before the kernel sees it.

```
events/<ev>/seed<k>.npz                        the Pythia events, every snapshot
features/<ev>/M3/efpV3D20/seed<k>.npy          (events at M, 337) for efpV3D20
targets/<ev>/M3/thrust/seed<k>.npy             (events at M,)
spectra/<ev>/M3/efpV3D20/std_sb0.1/L4_N<n>_s<s>.npy    all n eigenvalues of K / n of sample s with n events, largest first
tails/<ev>/M3/efpV3D20/std_sb0.1/thrust/…, K-random/…  T(1), …, T(n)
krr/<ev>/M3/efpV3D20/std_sb0.1/thrust/L4_P<p_max>_NT<n_test>_gpu.npz
```

The figures: `plots/NTK-r-KRR/<ev>/M3_efpV3D20_std_sb0.1_thrust_L4/{spectrum,r,krr}.{pdf,png}` and `exponents.{md,json}`.

The row table (`keys.py`): row i is the i-th M-particle event over the seed files in seed order. Blocks, in order:
the N_STD standardization rows; the NTK samples (for each N in NTK_SIZES, NTK_SAMPLES samples of N rows, each followed
by its half of N/2); the KRR draws (for each (p_max, n_draws) in KRR_DRAWS, n_draws draws of p_max training rows then
KRR_N_TEST test rows). Not every Pythia event reaches M particles (99.3% do at M = 3, 87.6% at M = 7), so
`make_events` generates seed files until the table is full.

On Rorqual the large folders (events, features, targets) are links into `/scratch/amira7/AmiraliCode/` (purged after
60 days unused); spectra, tails, krr and logs stay in `/project`.

A KRR draws file holds `P_array` (the checkpoints), `L_thrust` and `L_K-random` (shape (n_draws, len(P_array))),
`seconds`, `p_max`, `n_test`, `n_draws`, `depth`. `krr_gpu` itself returns `P_array`, `P_array_coarse`, `rho`,
`L_<target>`, `SEM_L_<target>` and, with `skip_e2=False`, `e2_<target>`.

## Symbols

Overloaded letters, and the names used throughout:

| symbol | meaning |
|---|---|
| `L` | the Cholesky factor of K_P (`cholesky_train_gpu`), or the loss L(P') (`L_<target>`); `depth` is written out, and `L<depth>` appears only in file names |
| `k` | a mode index (λ_k, T(k)); in `test_errors_gpu` also the kernel block k[a, i] = K(x_a, x_i); in the panel code a panel's index, with `k0` its first column |
| `n` | the number of events of a sample or its half (spectra), or of test events (KRR); `n0` the number of features |
| `N` | a sample's size (one of NTK_SIZES); `N_STD` the standardization rows |
| `P`, `P'` | the training events of a KRR draw, and a checkpoint (a training size where the loss is read) |
| `rows` | a slice of the row table (keys, pipeline); in the GPU functions, the rows of a block computed at once |
| `rho` | rho_a = L_aa² / K(x_a, x_a): how much training event a adds to the events before it (1 new, 0 repeat) |
| `EPS` | 2⁻⁵³, float64 rounding |
| `SW2`, `SB2`, `sb2` | the network's weight variance σ_w² = 2 (fixed) and bias variance σ_b²; `SB2` = 0.1 is the default, the key's `sb2` is what a run uses |
| `n0` | the number of features; a key's `normalize` "sqrt_n0" scales each standardized feature vector to the norm √n0 |
| `T(k)`, `p_k` | a target's tail Σ_{j≥k} p_j and its power in mode k; for K-random p_k = λ_k |
| `λ^inf` | the Richardson extrapolation 2 λ_k(N) − λ_k(N/2) |
| `a(k)`, `r(k)` | the local exponents: the slope of ln λ against ln k, and of ln √T against ln λ, over the window k/√2 … √2 k |
| `trusted_k(N)` | N/30: the modes of a spectrum of N events used by the fits and the local exponents |
| `T`, `Q`, `d`, `e` | the tridiagonal form K = Q T Qᵀ of the kernel matrix (`sytrd_gpu`): `d` its diagonal, `e` its off-diagonal; Q is kept only as Householder reflectors |
| `z_j`, `u_j` | the eigenvectors of T and of K, u_j = Q z_j; the powers use u_j · y = z_j · (Qᵀ y) |

## Comments

Docstrings: a one-sentence gist; Inputs one line each, naming the defining function; Output with shapes, the defining
formula only where the object is created; Method at most two sentences, when not obvious; Stops one line. Each object
is defined once, where it is created, and later docstrings name it. Callers come before callees. Numbers from checks
live in the work notes, not here. Open items: `TODO.md`.
