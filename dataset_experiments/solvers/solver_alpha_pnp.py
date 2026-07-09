# alpha-PnP solver (relaxed/averaged Plug-and-Play with a relaxed denoiser).
# Gaussian-noise method only: it is skipped for the Cauchy config.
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
    name = "alpha-PnP"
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

        p = get_config(config)["alpha_pnp"]
        self.denoiser = RelaxedHuraultProxDenoiser(
            gamma_relax=p["gamma_relax"], device=self.device
        )

    def run(self, callback):
        p = get_config(self.config)["alpha_pnp"]
        lamb_val = p["lamb"]
        alpha_val = p["alpha"]
        sigma_den = p["sigma_factor"] * self.noise_value
        tol = p["tol"]

        self.x = self.physics.A_adjoint(self.y)
        y_var = self.x.clone()

        with torch.no_grad():
            while callback():
                self.x_prev = self.x.clone()

                q = (1 - alpha_val) * y_var + alpha_val * self.x
                grad_f = self.physics.A_adjoint(self.physics.A(q) - self.y)
                x_input = self.x - lamb_val * grad_f
                self.x = self.denoiser(x_input, sigma_den)
                y_var = (1 - alpha_val) * y_var + alpha_val * self.x

                if torch.norm(self.x - self.x_prev) / (torch.norm(self.x_prev) + 1e-8) < tol:
                    break

    def get_result(self):
        x = getattr(self, 'x', self.y)
        x_prev = getattr(self, 'x_prev', None)
        return dict(
            x=x.detach().clone() if x is not None else None,
            x_prev=x_prev.detach().clone() if x_prev is not None else None,
        )

