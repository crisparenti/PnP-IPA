# Prox-PnP solver (proximal Plug-and-Play, gradient step + proximal denoiser).
# Availabe for every config.
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from custom_utils import HuraultProxDenoiser, CauchyFidelity
    from benchmark_utils.configs import get_config


class Solver(BaseSolver):
    name = "Prox-PnP"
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

        if noise_type == "cauchy":
            self.data_fidelity = CauchyFidelity(gamma=noise_value)
        else:
            self.data_fidelity = dinv.optim.data_fidelity.L2()

        self.prox_denoiser = HuraultProxDenoiser(device=self.device)

    def run(self, callback):
        p = get_config(self.config)["prox_pnp"]
        stepsize = p["stepsize"]
        g_param = self.noise_value * p["noise_factor"]
        tol = p["tol"]

        self.x = self.physics.A_adjoint(self.y) 

        with torch.no_grad():
            while callback():
                self.x_prev = self.x.clone()
                grad_f = self.data_fidelity.grad(self.x, self.y, self.physics)
                z = self.x - stepsize * grad_f
                self.x = self.prox_denoiser(z, g_param)

                if torch.norm(self.x - self.x_prev) / (torch.norm(self.x_prev) + 1e-8) < tol:
                    break

    def get_result(self):
        x = getattr(self, 'x', self.y)
        x_prev = getattr(self, 'x_prev', None)
        return dict(
            x=x.detach().clone() if x is not None else None,
            x_prev=x_prev.detach().clone() if x_prev is not None else None,
        )

