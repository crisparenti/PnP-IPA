# Prox-PnP-Relaxed solver (Prox-PnP with a relaxed/over-relaxed denoiser).
# Only used in the Gaussian low-noise config; it is skipped everywhere else.
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from custom_utils import RelaxedHuraultProxDenoiser
    from benchmark_utils.configs import get_config


class Solver(BaseSolver):
    name = "Prox-PnP-Relaxed"
    sampling_strategy = "callback"

    def skip(self, A, y, noise_value, noise_type, config):
        if self.name not in get_config(config)["solvers"]:
            return True, f"{self.name} not used in config '{config}'"
        return False, None

    def set_objective(self, A, y, noise_value, noise_type, config):
        self.physics = A
        self.y = y
        self.noise_value = noise_value
        self.noise_type = noise_type
        self.config = config
        self.device = self.y.device

        p = get_config(config)["prox_pnp_relaxed"]
        self.denoiser = RelaxedHuraultProxDenoiser(
            gamma_relax=p["gamma_relax"], device=self.device
        )

    def run(self, callback):
        p = get_config(self.config)["prox_pnp_relaxed"]
        stepsize = p["stepsize"]
        sigma_den = p["sigma_factor"] * self.noise_value
        tol = p["tol"]

        self.x = self.physics.A_adjoint(self.y)

        with torch.no_grad():
            while callback():
                self.x_prev = self.x.clone()
                grad_f = self.physics.A_adjoint(self.physics.A(self.x) - self.y)
                z = self.x - stepsize * grad_f
                self.x = self.denoiser(z, sigma_den)

                if torch.norm(self.x - self.x_prev) / (torch.norm(self.x_prev) + 1e-8) < tol:
                    break

    def get_result(self):
        x = getattr(self, 'x', self.y)
        x_prev = getattr(self, 'x_prev', None)
        return dict(
            x=x.detach().clone() if x is not None else None,
            x_prev=x_prev.detach().clone() if x_prev is not None else None,
        )

