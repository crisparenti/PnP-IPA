# Central experiment configuration table for the SINGLE-IMAGE experiments.
# Every solver/dataset reads its exact hyperparameters from here
# Each config sweeps the whole CBSD10 dataset over all Levin09 blur kernels.


KERNEL_INDICES = [0, 1, 2, 3, 4, 5, 6, 7]

CONFIGS = {
    # ---------------- Gaussian noise, low level (sigma = 0.01) ----------------
    "gaussian_low": {
        "noise_type": "gaussian",
        "noise_label": "low",
        "noise_value": 0.01,            # Gaussian sigma
        "dataset_dir": "CBSD10",
        "kernel_indices": KERNEL_INDICES,
        "seed": 35,
        "solvers": ["PnP-IPA", "Prox-PnP", "alpha-PnP", "DPIR", "Prox-PnP-Relaxed"],
        "pnp_ipa": {"lamb": 1 / 10, "alpha": 1e6, "sigma_factor": 2.0,
                    "maxitr": 10000, "max_iter_inner": 20, "alpha_decrease_every": 10},
        "prox_pnp": {"stepsize": 1.49, "noise_factor": 0.75, "tol": 1e-4},
        "alpha_pnp": {"gamma_relax": 0.6, "lamb": 2.66, "alpha": 0.37,
                      "sigma_factor": 1.25, "tol": 1e-4},
        "prox_pnp_relaxed": {"stepsize": 1.625, "sigma_factor": 1.25,
                             "gamma_relax": 0.6, "tol": 1e-4},
        "dpir": {},                      # DPIR derives its schedule from noise_value
    },
    # ---------------- Gaussian noise, high level (sigma = 0.05) ----------------
    "gaussian_high": {
        "noise_type": "gaussian",
        "noise_label": "high",
        "noise_value": 0.05,
        "dataset_dir": "CBSD10",
        "kernel_indices": KERNEL_INDICES,
        "seed": 35,
        "solvers": ["PnP-IPA", "Prox-PnP", "alpha-PnP", "DPIR"],
        "pnp_ipa": {"lamb": 1 / 3, "alpha": 1e6, "sigma_factor": 1.0,
                    "maxitr": 10000, "max_iter_inner": 20, "alpha_decrease_every": 10},
        "prox_pnp": {"stepsize": 1.0, "noise_factor": 0.5, "tol": 1e-4},
        "alpha_pnp": {"gamma_relax": 1.0, "lamb": 1.0, "alpha": 0.5,
                      "sigma_factor": 0.5, "tol": 1e-4},
        "dpir": {},
    },
    # ---------------- Cauchy noise (gamma = 0.01) -----------------------------
    "cauchy": {
        "noise_type": "cauchy",
        "noise_label": "standard",
        "noise_value": 0.01,            # Cauchy gamma
        "dataset_dir": "CBSD10",
        "kernel_indices": KERNEL_INDICES,
        "seed": 35,
        "solvers": ["PnP-IPA", "Prox-PnP", "GS-GD-Backtracking"],
        "pnp_ipa": {"lamb": 300.0, "alpha": 1e6, "sigma_factor": 3.00,
                    "maxitr": 10000000, "max_iter_inner": 20, "alpha_decrease_every": 25},
        "prox_pnp": {"stepsize": 1.49e-4, "noise_factor": 0.60, "tol": 1e-4},
        "gs_gd": {"stepsize": 1e-3, "beta": 1.5, "sigma_factor": 1.5,
                  "lambda_reg": 1000, "tol": 1e-4},
    },
}


def get_config(config):
    """Return the configuration dict for the given config name."""
    if config not in CONFIGS:
        raise ValueError(
            f"Unknown config '{config}'. Available: {list(CONFIGS)}"
        )
    return CONFIGS[config]
