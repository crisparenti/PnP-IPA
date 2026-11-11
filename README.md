# PnP-IPA: Plug-and-Play Inexact Proximal Algorithm

Code for the paper *PnP-IPA: A Provably Convergent Plug-and-Play Inexact
Proximal Algorithm for Nonconvex Imaging Problems*, by Cristiano Parenti,
Silvia Bonettini and Marco Prato (Università di Modena e Reggio Emilia).

PnP-IPA is a provably convergent Plug-and-Play forward–backward method for
imaging inverse problems. It evaluates the proximal operator of the implicit
Gradient-Step regularizer *inexactly*, and drives an Armijo-like line search
through a surrogate merit function. This yields global convergence to a
stationary point (in the Kurdyka–Łojasiewicz framework) with no constraint on
the regularization parameter and without requiring a convex data-fidelity term.

The repository contains two self-contained [benchopt](https://benchopt.github.io/)
benchmarks for image deblurring and super-resolution:

- **[`single_image_experiments/`](single_image_experiments/README.md)** — one test
  image per configuration; saves the reconstructed images (used for the paper figures).
- **[`dataset_experiments/`](dataset_experiments/README.md)** — CBSD68 over all the
  blur kernels of the task; aggregates the metrics (used for the paper tables).

Both compare PnP-IPA against Prox-PnP, relaxed/alpha Prox-PnP, DPIR, DiffPIR and a
Gradient-Step RED baseline, under Gaussian and (nonconvex) Cauchy noise.

## Installation

```bash
pip install -r requirements.txt
```

For GPU support, install the CUDA build of PyTorch first (see the note at the top
of [`requirements.txt`](requirements.txt)). The pretrained weights are downloaded
automatically on the first run, or in advance with `python download_weights.py`.

## Usage

Each benchmark is run through its own launcher; a single `--config`
(`gaussian_low`, `gaussian_high`, `cauchy`, `sr_low`, `sr_high`) selects the task,
the noise type and the noise level. From either folder:

```bash
python run.py --noise-type gaussian --noise-level high
python run.py --noise-type cauchy
```

See each folder's `README.md` for details. `run_queue.sh` runs a list of
experiments one after the other.

## Acknowledgments

The experiments build on the [DeepInverse](https://deepinv.github.io/) library,
on [benchopt](https://benchopt.github.io/), and on the Gradient-Step / Prox-DRUNet
denoiser of Hurault et al. ([Prox-PnP](https://github.com/samuro95/Prox-PnP)).
