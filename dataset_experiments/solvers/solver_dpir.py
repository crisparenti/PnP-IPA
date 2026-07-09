# DPIR solver (Deep Plug-and-Play Image Restoration, HQS with a DRUNet denoiser).
# Gaussian-noise method only: it is skipped for the Cauchy config.
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from deepinv.optim.dpir import get_DPIR_params
    from benchmark_utils.configs import get_config


class Solver(BaseSolver):
    name = "DPIR"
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

        self.denoiser = dinv.models.DRUNet(pretrained="download", device=self.device)
        self.denoiser.eval()

    def run(self, callback):
        self.x = self.physics.A_adjoint(self.y)
        self.x_prev = None

        sigmas, stepsizes, max_iter = get_DPIR_params(self.noise_value, device=self.device)
        data_fidelity = dinv.optim.data_fidelity.L2()
        tol = 1e-4
        it = 0

        with torch.no_grad():
            while callback():
                if it >= max_iter:
                    break

                self.x_prev = self.x.clone()
                sig = sigmas[it] if isinstance(sigmas, (list, tuple, torch.Tensor)) else sigmas
                step = stepsizes[it] if isinstance(stepsizes, (list, tuple, torch.Tensor)) else stepsizes

                # 1. Data-fidelity proximal step (HQS).
                z = data_fidelity.prox(self.x, self.y, self.physics, gamma=step)
                # 2. Denoising step.
                self.x = self.denoiser(z, sig)

                if torch.norm(self.x - self.x_prev) / (torch.norm(self.x_prev) + 1e-8) < tol:
                    break
                it += 1

    def get_result(self):
        x = getattr(self, 'x', self.y)
        x_prev = getattr(self, 'x_prev', None)
        return dict(
            x=x.detach().clone() if x is not None else None,
            x_prev=x_prev.detach().clone() if x_prev is not None else None,
        )

