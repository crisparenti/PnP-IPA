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
benchmarks for image deblurring:

- **[`single_image_experiments/`](single_image_experiments/README.md)** — one test
  image per configuration; saves the reconstructed images (used for the paper figures).
- **[`dataset_experiments/`](dataset_experiments/README.md)** — the full CBSD10 dataset
  over all 8 Levin09 blur kernels; aggregates the metrics (used for the paper tables).

Both compare PnP-IPA against Prox-PnP, relaxed/alpha Prox-PnP, DPIR and a
Gradient-Step RED baseline, under Gaussian and (nonconvex) Cauchy noise.

## Installation

```bash
pip install -r requirements.txt
```

For GPU support, install the CUDA build of PyTorch first (see the note at the top
of [`requirements.txt`](requirements.txt)). The Prox-DRUNet denoiser weights are
downloaded automatically from DeepInverse on the first run.

## Usage

Each benchmark is run through its own launcher; a single `--config`
(`gaussian_low`, `gaussian_high`, `cauchy`) selects noise type and level. From
either folder:

```bash
python run.py --noise-type gaussian --noise-level high
python run.py --noise-type cauchy
```

See each folder's `README.md` for details and for the analysis notebooks that
reproduce the paper figures and tables.

## Acknowledgments

The experiments build on the [DeepInverse](https://deepinv.github.io/) library, 
on the [benchopt](https://benchopt.github.io/), and on the Gradient-Step / Prox-DRUNet 
denoiser of Hurault et al. ([Prox-PnP](https://github.com/samuro95/Prox-PnP)).
