# AmiraliCode: to-do list

Amir (2026-12-11): "rn we're going through stuff methodically and configuring and organizing. some bits and pieces
may come up for later. so we'll put them cleanly into one list." Three sections; each item says where it came from.

## Must do

1. **A change of the row layout means recomputing from the beginning** (Amir, 2026-12-13). The spectra and KRR
   files are named by size and sample number, not by the row layout (`N_STD`, `NTK_SIZES`, `NTK_SAMPLES`,
   `KRR_DRAWS` in keys.py). When any of these changes, the rows behind each sample move, but old files with the same
   names are kept and skipped, so two layouts get mixed without a warning. Until a `layout.json` written next to the
   files guards this (not done now), move the old spectra, tails and krr folders aside and compute everything again.

## Would be nice to do

1. **`CHUNK_BYTES` in the feature code** (256 MiB): a chosen budget, not measured; test a larger chunk if wanted
   (matters only at M >= 5).
2. **A better numerical uncertainty for rho** (Amir, 2026-12-10: "We might add a better numerical uncertainty term
   later"): the floor P EPS in cholesky_train_gpu is preliminary; the measured noise of the smallest rho was about 60
   times it.
3. **Features and targets inside the events job** (`--steps events features targets`, about 1 min more): the 16
   two-minute array tasks of `features.sbatch` are below the Alliance's one-hour guideline.
4. **Cache `standardization(key)` on disk**: it is read from the seed files once per sample pair and once per KRR
   set (a cold read of the N_STD rows each time).
5. **Features on CPU nodes only**: on an H100 node's CPU the EFPs differ in the last bit (MKL), so `features.sbatch`
   stays a CPU job.
6. **sin θ with less rounding in the NTK** (whole-code check, 2026-12-12): `ntk_gpu` computes sin θ = sqrt(1 − c²),
   which loses c²'s rounding when two events are nearly the same (c near 1): kernel entries off by up to 6e-10,
   tails by 3e-10 relative, rho by 8e-6 relative. sqrt((1 − c)(1 + c)) cuts it 50 to 100 times. Harmless for the
   plots; it is the noise behind the rho floor of item 2.

## Improving uncertainties (not necessary)

Both from the whole-code check of 2026-12-12; Amir: "these can go in tdl in a section called improving uncertainties
(not necessary)".

1. **γ's fit window across P' = 1e4**: the value is fitted on the mean over all draws (2200 below 1e4, 200 above),
   the uncertainty over the 200 draws that cover the window, so γ(P') has a step of 3 band widths at 1e4. Amir: "i
   defined the unc to be calcd like that i think: once one P of the fit range is more than 1e4 we start using only
   200 samples. this will result in a jump in unc which is totally fine. its by defn." Possible change: value and
   uncertainty from the same draws.
2. **γ's uncertainty over the draws** is the SEM of the per-draw slopes; the bootstrap and jackknife errors of the
   mean curve's slope are 1.3 to 1.4 times larger for thrust (α and r: equal). Amir: "again i defined the unc to be
   over the samples." Possible change: a jackknife over the draws.

## Will do when the error or the need announces itself

1. **If `info > 0` ever fires** in cholesky_train_gpu (Amir, 2026-12-09): "we will together implement the code that
   'remove that data point. If happens again in same spectrum do it again' and see what happens in live time."
2. **Noise thresholds in units of EPS** (Amir, 2026-12-09): check that every threshold is written with EPS:
   standardizer's 1e-12, window_ranks's 1e-9 in the post-processing, the rho floor (done). Where the two are
   (whole-code check, 2026-12-12; left as they are on 2026-12-13): keys.py, `standardizer`, the assert "constant
   column" fires when a column's sd is at or below 1e-12 |mean| (in EPS units 1e4 EPS; the smallest sd/|mean| of
   the 337 columns is 0.06); post_processing.py, `window_ranks`, the slack 1e-9 that keeps a window end that is an
   integer up to rounding inside the window (1e3 EPS k would say the same). Neither changes a number.
3. **sytrd's workspace on a second GPU** (2026-12-12): `sytrd_gpu` hands cuSOLVER a workspace of 1.15 times what it
   was measured to write (half of what it asks for above n = 2e4; a floor of 2.2e7 doubles below, where it writes
   about 1.7e7 whatever n; all it asks for below n = 5e3), followed by a guard that is checked after the call. If the
   guard ever changes (a cuSOLVER that writes more), the run stops; then add the variant that keeps the full
   workspace on a second H100 read over NVLink (tested; about 2.5 times slower) and a 2-GPU job.
4. **A Richardson value that is not positive** (whole-code check, 2026-12-12): if an extrapolated lambda^inf or
   T^inf inside a fit window ever comes out <= 0 (none does in the production data), its log stops save_all with a
   LinAlgError instead of skipping that window. Amir: "will announce itself"; then return NaN for the window and catch
   it per figure in save_all.
