# Single-image PnP deblurring experiments

Benchopt benchmark for Plug-and-Play image deblurring on a **single test image
per configuration**. A single `--config` encodes both the **noise type** and the
**noise level**; Gaussian and Cauchy noise use different solver sets. All solver
hyperparameters live in [`benchmark_utils/configs.py`](benchmark_utils/configs.py).

This benchmark saves the reconstructed images and is used to produce the paper
figures.

## How to run

Using the launcher (names the parquet automatically and creates the
per-config reconstruction folder):

```bash
python run.py --noise-type gaussian --noise-level low
python run.py --noise-type gaussian --noise-level high
python run.py --noise-type cauchy
```

Equivalent direct benchopt call:

```bash
benchopt run . -d "Deblurring_Dataset[config=gaussian_high]"
```

Compatible solvers are selected automatically (each solver's `skip()` checks the
config), so there is no need to pass `-s`.

## Outputs

- Reconstructed images in `reconstructions/<config>/`, alongside the clean image,
  the blurred input and the blur kernel.
- Results in `outputs/run_<config>_<timestamp>.parquet` plus the matching benchopt
  HTML report; the timestamp keeps repeated runs from overwriting each other.
- `make_plots.ipynb` reads the parquet and reproduces the PSNR / relative-error
  vs. time figures.

## Configurations

Common to all configs: image center-cropped to 256×256, blur from `Levin09.npy`,
seed `35`, stopping tolerance `1e-4` on the relative change of the iterate.

| config          | noise    | value    | test image            | kernel | solvers |
|-----------------|----------|----------|-----------------------|--------|---------|
| `gaussian_low`  | Gaussian | σ = 0.01 | `mountain_valley.png` | 0      | PnP-IPA, Prox-PnP, alpha-PnP, DPIR, Prox-PnP-Relaxed |
| `gaussian_high` | Gaussian | σ = 0.05 | `mountain_church.png` | 3      | PnP-IPA, Prox-PnP, alpha-PnP, DPIR |
| `cauchy`        | Cauchy   | γ = 0.01 | `cinque_torri.jpg`    | 5      | PnP-IPA, Prox-PnP, GS-GD-Backtracking |

## Layout

```
single_image_experiments/
  run.py                       # launcher (--noise-type / --noise-level)
  objective.py                 # PnP deblurring objective (PSNR + relative change)
  pnp_ipa_restoration.py       # PnP-IPA engine (Algorithm 1 + inexact prox)
  custom_utils.py              # Cauchy noise/fidelity + proximal denoisers
  benchmark_utils/configs.py   # central per-config hyperparameter table
  datasets/                    # test images, Levin09 kernel, dataset definition
  solvers/                     # one file per method
  make_plots.ipynb             # paper figures (PSNR / relative error vs. time)
  reconstructions/<config>/    # output images (created at run time)
  outputs/                     # benchopt results (.parquet) + HTML report (created at run time)
```
