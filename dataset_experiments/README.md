# Dataset (CBSD10) PnP deblurring experiments

Benchopt benchmark for Plug-and-Play image deblurring on the **CBSD10 dataset**,
swept over **all 8 Levin09 blur kernels**. A single `--config` encodes both the
**noise type** and the **noise level**; Gaussian and Cauchy noise use different
solver sets. All solver hyperparameters live in
[`benchmark_utils/configs.py`](benchmark_utils/configs.py).

Each config runs **10 images × 8 kernels = 80 problems** per solver. This
benchmark aggregates the metrics (no images saved) and is used to produce the
paper tables.

## How to run

Using the launcher (names the parquet automatically):

```bash
python run.py --noise-type gaussian --noise-level low
python run.py --noise-type gaussian --noise-level high
python run.py --noise-type cauchy
```

Equivalent direct benchopt call:

```bash
benchopt run . -d "Deblurring_Dataset[config=gaussian_high]"
```

You can restrict a run to a single kernel or image, e.g.
`python run.py --noise-type cauchy --kernel 5 --image 0003.png`. Compatible
solvers are selected automatically (each solver's `skip()` checks the config),
so there is no need to pass `-s`.

## Outputs

- Results in `outputs/run_<config>_<timestamp>.parquet` plus the matching benchopt
  HTML report; the timestamp keeps repeated runs from overwriting each other.
- No reconstructed images are written — use `single_image_experiments/` for those.
- `tables.ipynb` reads the parquet and generates the paper-ready LaTeX tables
  (per-kernel PSNR and global PSNR/time summary) under `tables/`.

## Configurations

Common to all configs: images center-cropped to 256×256, blur from `Levin09.npy`
(kernel indices 0–7), seed `35`, stopping tolerance `1e-4` on the relative change
of the iterate. Dataset: **CBSD10** (`datasets/CBSD10/`, images `0000.png` …
`0009.png`).

| config          | noise    | value    | dataset | kernels | solvers |
|-----------------|----------|----------|---------|---------|---------|
| `gaussian_low`  | Gaussian | σ = 0.01 | CBSD10  | 0–7     | PnP-IPA, Prox-PnP, alpha-PnP, DPIR, Prox-PnP-Relaxed |
| `gaussian_high` | Gaussian | σ = 0.05 | CBSD10  | 0–7     | PnP-IPA, Prox-PnP, alpha-PnP, DPIR |
| `cauchy`        | Cauchy   | γ = 0.01 | CBSD10  | 0–7     | PnP-IPA, Prox-PnP, GS-GD-Backtracking |

## Layout

```
dataset_experiments/
  run.py                       # launcher (--noise-type / --noise-level)
  objective.py                 # PnP deblurring objective (PSNR + relative change)
  pnp_ipa_restoration.py       # PnP-IPA engine (Algorithm 1 + inexact prox)
  custom_utils.py              # Cauchy noise/fidelity + proximal denoisers
  benchmark_utils/configs.py   # central per-config hyperparameter table
  datasets/                    # CBSD10 images, Levin09 kernel, dataset definition
  solvers/                     # one file per method
  tables.ipynb                 # paper LaTeX tables (per-kernel PSNR + summary)
  outputs/                     # benchopt results (.parquet) + HTML report (created at run time)
  tables/                      # generated .tex tables (created by tables.ipynb)
```
