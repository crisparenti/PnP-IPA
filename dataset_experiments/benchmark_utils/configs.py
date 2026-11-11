# Central experiment configuration table for the DATASET experiments.
# Every solver/dataset reads its exact hyperparameters from here.
import hashlib
from pathlib import Path

# Image splits (folders under datasets/), see datasets/prepare_datasets.py.
SPLITS = {
    "test": "CBSD68",
    "val": "BSD32_val",
    "paper": "CBSD10",
}

KERNEL_INDICES = [0, 1, 2, 3, 4, 5, 6, 7]   # Levin09 motion blurs (deblurring)
SR_KERNEL_INDICES = [0, 1, 2, 3]            # isotropic Gaussian blurs (super-resolution)

# Hyperparameters tuned on the validation split (5 images x 2 kernels): best mean
# PSNR among the settings in which all the runs reached their stopping rule
# without drift. Baselines keep lambda within the convergence limits of Hurault
# et al. SR x3 uses the values tuned at x2.
# In the code `lamb` multiplies the regularizer: lamb = 1 / lambda' of the paper.
CONFIGS = {
    # ---------------- Gaussian noise, low level (sigma = 0.01) ----------------
    "gaussian_low": {
        "task": "deblur",
        "noise_type": "gaussian",
        "noise_label": "low",
        "noise_value": 0.01,
        "kernel_indices": KERNEL_INDICES,
        "seed": 35,
        "solvers": ["PnP-IPA", "Prox-PnP", "alpha-PnP", "DPIR", "Prox-PnP-Relaxed", "DiffPIR"],
        "pnp_ipa": {"lamb": 1 / 10, "alpha": 1e6, "sigma_factor": 2.5,
                    "maxitr": 10000, "max_iter_inner": 20, "alpha_decrease_every": 10},
        "prox_pnp": {"stepsize": 1.49, "noise_factor": 0.75, "tol": 1e-4},
        "alpha_pnp": {"gamma_relax": 0.6, "lamb": 2.66, "alpha": 0.37,
                      "sigma_factor": 1.5, "tol": 1e-4},
        "prox_pnp_relaxed": {"stepsize": 1.625, "sigma_factor": 1.0,
                             "gamma_relax": 0.6, "tol": 1e-4},
        "dpir": {},
        "diffpir": {"zeta": 1.0, "lambda_": 4.0, "max_iter": 100, "seed": 1},
    },
    # ---------------- Gaussian noise, high level (sigma = 0.05) ----------------
    "gaussian_high": {
        "task": "deblur",
        "noise_type": "gaussian",
        "noise_label": "high",
        "noise_value": 0.05,
        "kernel_indices": KERNEL_INDICES,
        "seed": 35,
        "solvers": ["PnP-IPA", "Prox-PnP", "alpha-PnP", "DPIR", "DiffPIR"],
        "pnp_ipa": {"lamb": 1 / 8, "alpha": 1e6, "sigma_factor": 2.0,
                    "maxitr": 10000, "max_iter_inner": 20, "alpha_decrease_every": 10},
        "prox_pnp": {"stepsize": 1.49, "noise_factor": 0.75, "tol": 1e-4},
        "alpha_pnp": {"gamma_relax": 1.0, "lamb": 1.5, "alpha": 0.6667,
                      "sigma_factor": 0.75, "tol": 1e-4},
        "dpir": {},
        "diffpir": {"zeta": 1.0, "lambda_": 2.0, "max_iter": 100, "seed": 1},
    },
    # ---------------- Cauchy noise (default gamma = 0.01) ---------------------
    # Prox-PnP step: stepsize_factor * gamma^2 (admissibility bound).
    "cauchy": {
        "task": "deblur",
        "noise_type": "cauchy",
        "noise_label": "standard",
        "noise_value": 0.01,
        "kernel_indices": KERNEL_INDICES,
        "seed": 35,
        "solvers": ["PnP-IPA", "Prox-PnP", "GS-GD-Backtracking"],
        "pnp_ipa": {"lamb": 300.0, "alpha": 1e6, "sigma_factor": 3.00,
                    "maxitr": 10000000, "max_iter_inner": 20, "alpha_decrease_every": 25},
        "prox_pnp": {"stepsize_factor": 1.49, "noise_factor": 0.75, "tol": 1e-4},
        "gs_gd": {"stepsize": 1e-3, "beta": 1.5, "sigma_factor": 1.5,
                  "lambda_reg": 1000, "tol": 1e-4},
        # Values used when --noise-value matches.
        "by_noise_value": {
            0.005: {"pnp_ipa": {"lamb": 600.0, "sigma_factor": 5.0}, "prox_pnp": {"noise_factor": 0.75}},
            0.02: {"pnp_ipa": {"lamb": 100.0, "sigma_factor": 2.5}, "prox_pnp": {"noise_factor": 0.5}},
            0.05: {"pnp_ipa": {"lamb": 30.0, "sigma_factor": 2.0}, "prox_pnp": {"noise_factor": 0.5}},
        },
    },
    # ---------------- Super-resolution, Gaussian noise -------------------------
    # Setting of Hurault et al.: Gaussian kernels, downsampling by sf (run.py --sf).
    "sr_low": {
        "task": "sr",
        "sf": 2,
        "noise_type": "gaussian",
        "noise_label": "low",
        "noise_value": 0.01,
        "kernel_indices": SR_KERNEL_INDICES,
        "seed": 35,
        "solvers": ["PnP-IPA", "Prox-PnP", "alpha-PnP", "DPIR", "Prox-PnP-Relaxed"],
        "pnp_ipa": {"lamb": 1 / 40, "alpha": 1e6, "sigma_factor": 4.0,
                    "maxitr": 10000, "max_iter_inner": 20, "alpha_decrease_every": 10},
        "prox_pnp": {"stepsize": 1.49, "noise_factor": 1.0, "tol": 1e-4},
        "alpha_pnp": {"gamma_relax": 0.6, "lamb": 2.66, "alpha": 0.37,
                      "sigma_factor": 1.5, "tol": 1e-4},
        "prox_pnp_relaxed": {"stepsize": 1.625, "sigma_factor": 1.5,
                             "gamma_relax": 0.6, "tol": 1e-4},
        "dpir": {},
    },
    "sr_high": {
        "task": "sr",
        "sf": 2,
        "noise_type": "gaussian",
        "noise_label": "high",
        "noise_value": 0.05,
        "kernel_indices": SR_KERNEL_INDICES,
        "seed": 35,
        "solvers": ["PnP-IPA", "Prox-PnP", "alpha-PnP", "DPIR"],
        "pnp_ipa": {"lamb": 1 / 3, "alpha": 1e6, "sigma_factor": 1.25,
                    "maxitr": 10000, "max_iter_inner": 20, "alpha_decrease_every": 10},
        "prox_pnp": {"stepsize": 1.49, "noise_factor": 0.75, "tol": 1e-4},
        "alpha_pnp": {"gamma_relax": 1.0, "lamb": 1.5, "alpha": 0.6667,
                      "sigma_factor": 0.75, "tol": 1e-4},
        "dpir": {},
    },
}


def get_config(config):
    """Return the configuration dict for the given config name."""
    if config not in CONFIGS:
        raise ValueError(
            f"Unknown config '{config}'. Available: {list(CONFIGS)}"
        )
    return CONFIGS[config]


def solver_params(config, key, noise_value=None):
    """Hyperparameters of solver `key` for a config, updated with the values tuned
    for this noise level, if any ("by_noise_value")."""
    cfg = get_config(config)
    params = dict(cfg[key])
    for nv, entries in cfg.get("by_noise_value", {}).items():
        if noise_value is not None and abs(nv - noise_value) < 1e-12:
            params.update(entries.get(key, {}))
    return params


def lipschitz_fdata(noise_type, noise_value):
    """Lipschitz constant of grad f_data for normalized operators (||A|| = 1)."""
    return 1.0 / noise_value**2 if noise_type == "cauchy" else 1.0


# Hash of the shared code, used as a dataset parameter so that any change
# invalidates the benchopt cache.
_ROOT = Path(__file__).resolve().parent.parent
_HASHED_FILES = [
    "benchmark_utils/configs.py", "benchmark_utils/problems.py",
    "benchmark_utils/overrides.py", "pnp_ipa_restoration.py", "custom_utils.py",
]
CODE_HASH = hashlib.md5(
    b"".join((_ROOT / f).read_bytes().replace(b"\r\n", b"\n") for f in _HASHED_FILES)
).hexdigest()[:8]
