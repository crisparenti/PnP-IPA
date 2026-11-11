# DPIR solver (Deep Plug-and-Play Image Restoration, HQS with a DRUNet denoiser).
# Gaussian-noise method only: it is skipped for the Cauchy config.
# Super-resolution: schedule of the original code (cszn/DPIR, main_dpir_sisr.py).
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    import torchvision
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from deepinv.optim.dpir import get_DPIR_params
    from benchmark_utils.configs import get_config
    from benchmark_utils.overrides import OverridableSolverMixin


def get_DPIR_SR_params(noise_level_img, sf, device="cpu"):
    """SR counterpart of deepinv's get_DPIR_params (same output convention)."""
    max_iter = 24
    s1 = 49.0 / 255.0
    s2 = max(sf / 255.0, noise_level_img)
    sigma_denoiser = torch.logspace(
        torch.log10(torch.tensor(s1)), torch.log10(torch.tensor(s2)),
        steps=max_iter, dtype=torch.float32, device=device,
    )
    stepsize = (sigma_denoiser / max(0.255 / 255.0, noise_level_img)) ** 2 / 0.23
    return sigma_denoiser, stepsize, max_iter


class Solver(OverridableSolverMixin, BaseSolver):
    name = "DPIR"
    sampling_strategy = "callback"

    def skip(self, A, y, x_init, noise_value, noise_type, config, recon_tag):
        if self.name not in get_config(config)["solvers"]:
            return True, f"{self.name} not used in config '{config}'"
        return False, None

    def set_objective(self, A, y, x_init, noise_value, noise_type, config, recon_tag):
        self.physics = A
        self.y = y
        self.x_init = x_init
        self.noise_value = noise_value
        self.noise_type = noise_type
        self.config = config
        self.recon_tag = recon_tag
        self.device = self.y.device

        self.denoiser = dinv.models.DRUNet(pretrained="download", device=self.device)
        self.denoiser.eval()

    def run(self, callback):
        self.converged = False
        self.x = self.x_init.clone()
        self.x_prev = None

        if get_config(self.config)["task"] == "sr":
            sigmas, stepsizes, max_iter = get_DPIR_SR_params(
                self.noise_value, self.physics.factor, device=self.device)
        else:
            sigmas, stepsizes, max_iter = get_DPIR_params(self.noise_value, device=self.device)
        data_fidelity = dinv.optim.data_fidelity.L2()
        tol = 1e-4
        it = 0

        with torch.no_grad():
            while callback():
                if it >= max_iter:
                    self.converged = True
                    break

                self.x_prev = self.x.clone()
                sig = sigmas[it] if isinstance(sigmas, (list, tuple, torch.Tensor)) else sigmas
                step = stepsizes[it] if isinstance(stepsizes, (list, tuple, torch.Tensor)) else stepsizes

                # 1. Data-fidelity proximal step (HQS).
                z = data_fidelity.prox(self.x, self.y, self.physics, gamma=step)

                # 2. Denoising step.
                self.x = self.denoiser(z, sig)

                if torch.norm(self.x - self.x_prev) / (torch.norm(self.x_prev) + 1e-8) < tol:
                    self.converged = True
                    break
                it += 1

        # One more call, so that benchopt records the final iterate.
        if self.converged:
            callback()

        _save_reconstruction(self)

    def get_result(self):
        x = getattr(self, 'x', self.y)
        x_prev = getattr(self, 'x_prev', None)
        return dict(
            x=x.detach().clone() if x is not None else None,
            x_prev=x_prev.detach().clone() if x_prev is not None else None,
            converged=int(getattr(self, 'converged', False)),
        )


def _save_reconstruction(solver):
    """Save the final reconstruction into reconstructions/<config>/."""
    img_folder = Path(__file__).resolve().parent.parent / "reconstructions" / solver.config
    img_folder.mkdir(parents=True, exist_ok=True)
    prefix = f"{solver.recon_tag}_" if solver.recon_tag else ""
    torchvision.utils.save_image(solver.x, img_folder / f"{prefix}recon_{solver.name}.png")
