# Dataset PnP experiments (deblurring and super-resolution)

Benchopt benchmark for Plug-and-Play image restoration on a **set of images**,
swept over **all the blur kernels of the task**. A single `--config` encodes the
**task** (deblurring or super-resolution), the **noise type** and the **noise
level**; each config has its own solver set. All solver hyperparameters live in
[`benchmark_utils/configs.py`](benchmark_utils/configs.py). This benchmark
aggregates the metrics (no images saved) and is used for the paper tables.

## Setup

The test and validation images are downloaded once with

```bash
python datasets/prepare_datasets.py
```

| split   | folder                | images | use |
|---------|-----------------------|--------|-----|
| `test`  | `datasets/CBSD68/`    | 68     | final results (default) |
| `val`   | `datasets/BSD32_val/` | 32     | hyperparameter selection: the BSDS500 "val" images not in CBSD68 |
| `paper` | `datasets/CBSD10/`    | 10     | first 10 images of CBSD68 |

The pretrained weights of all networks can be downloaded in advance with
`python ../download_weights.py`.

## How to run

```bash
python run.py --noise-type gaussian --noise-level low          # test split
python run.py --config cauchy --split val                       # validation split
python run.py --config cauchy --noise-value 0.005               # other Cauchy gamma
python run.py --config sr_low --sf 3                            # super-resolution x3
python run.py --config cauchy --kernel 5 --image 0003.png       # one (image, kernel) cell
```

Compatible solvers are selected automatically (each solver's `skip()` checks the
config). Every solver stops on its own tolerance; each run is capped at
`--timeout` (default `2m`), and a run reaching it is stored with `converged = 0`.
Other options: `--tag <label>` (appended to the output name). The launcher
returns the exit code of benchopt.

The computations run on the first GPU if available (`DEVICE` in
[`benchmark_utils/problems.py`](benchmark_utils/problems.py)); to use another
GPU, set `CUDA_VISIBLE_DEVICES` or change `DEVICE`.

After a run, `python check_results.py outputs/<file>.parquet` checks that every
solver has a result for every (image, kernel) of the split, that every run
reached its own stopping rule, flags the runs whose final PSNR is more than 1 dB
below their best one, and summarizes the PnP-IPA safeguards.

**Hyperparameter overrides.** Every solver exposes its main config entries as
benchopt parameters whose default `None` means "use `configs.py`", e.g.

```bash
python run.py --config cauchy --split val -- -s "PnP-IPA[lamb=[100,300,1000],sigma_factor=[2,3]]"
```

Note that `lamb` multiplies the regularizer in the PnP-IPA splitting, i.e.
`lamb` = 1/λ' in the convention of Hurault et al. used in the paper.

## Outputs

- Results in `outputs/run_<config>_<split>_<...>_<timestamp>.parquet` plus the
  matching benchopt HTML report.
- Besides relative change, PSNR and SSIM, PnP-IPA stores its line-search and
  inner-loop counters and the safeguard diagnostics: number of outer iterations
  where Algorithm 2 or the line search reached their iteration cap
  (`inner_cap_hits`, `ls_cap_hits`), whether the stationarity test was triggered
  (`stationary`), the smallest value of r_{k,j}/‖x^k‖ (`min_r_rel`), and the
  largest distance of the iterates from C = [-1, 2]^n (`max_dist_C`).

## Configurations

Common to all configs: images center-cropped to 256×256 (and to a multiple of
the scale factor for super-resolution), seed `35`, stopping tolerance `1e-4` on
the relative change of the iterate.

| config          | task       | noise    | value    | kernels | solvers |
|-----------------|------------|----------|----------|---------|---------|
| `gaussian_low`  | deblurring | Gaussian | σ = 0.01 | Levin09, 0–7 | PnP-IPA, Prox-PnP, alpha-PnP, DPIR, Prox-PnP-Relaxed, DiffPIR |
| `gaussian_high` | deblurring | Gaussian | σ = 0.05 | Levin09, 0–7 | PnP-IPA, Prox-PnP, alpha-PnP, DPIR, DiffPIR |
| `cauchy`        | deblurring | Cauchy   | γ = 0.01 | Levin09, 0–7 | PnP-IPA, Prox-PnP, GS-GD-Backtracking |
| `sr_low`        | SR ×2 (`--sf`) | Gaussian | σ = 0.01 | Gaussian, 0–3 | PnP-IPA, Prox-PnP, alpha-PnP, DPIR, Prox-PnP-Relaxed |
| `sr_high`       | SR ×2 (`--sf`) | Gaussian | σ = 0.05 | Gaussian, 0–3 | PnP-IPA, Prox-PnP, alpha-PnP, DPIR |

Super-resolution follows Hurault et al. (Prox-PnP): the first 4 isotropic
Gaussian kernels of their `kernels_12.mat` (`datasets/kernels/kernels_sr.npy`),
blur with circular boundary followed by downsampling, and a bicubic
initialization. DPIR uses the SR schedule of its original code. DiffPIR (Zhu et
al., 2023) uses the ImageNet diffusion model of DeepInverse.

For the Cauchy config the Prox-PnP step follows its admissibility bound 1.49 γ²,
and the values tuned for other γ are stored in `"by_noise_value"`: they are used
when `--noise-value` matches.

PnP-IPA solves F(x) = f_data(x) + λφ_σ(x) + ½ d_C²(x) with C = [-1, 2]^n (the
last term ensures coercivity; it is inactive when the iterates stay in [0, 1]^n),
and stops Algorithm 2 with the stationarity test r_{k,j} ≤ τ_stat ‖x^k‖,
τ_stat = 10⁻⁶.

## Layout

```
dataset_experiments/
  run.py                       # launcher (--config / --split / --noise-value / --sf)
  objective.py                 # objective (relative change, PSNR, SSIM, diagnostics)
  pnp_ipa_restoration.py       # PnP-IPA engine (Algorithm 1 + inexact prox)
  custom_utils.py              # Cauchy noise/fidelity + proximal denoisers
  benchmark_utils/configs.py   # central per-config hyperparameter table
  benchmark_utils/problems.py  # generation of the degraded problems
  benchmark_utils/overrides.py # run-time hyperparameter overrides
  datasets/                    # image splits, kernels, dataset definition
  solvers/                     # one file per method
  lipschitz_check/             # empirical check of L_g < 1 on a subset of problems
  check_results.py             # completeness / termination checks of a result file
  outputs/                     # benchopt results (created at run time)
```
