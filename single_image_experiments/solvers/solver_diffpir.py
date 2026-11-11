# DiffPIR solver (Zhu et al., 2023): diffusion sampling with a data step at every
# step, using the ImageNet 256x256 diffusion model of deepinv.
# Gaussian-noise method only.
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    import torchvision
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from benchmark_utils.configs import get_config, solver_params
    from benchmark_utils.overrides import resolve_params, OverridableSolverMixin

OVERRIDABLE = ["zeta", "lambda_"]

# The model is loaded once per process and per device.
_MODELS = {}


def get_model(device):
    key = str(device)
    if key not in _MODELS:
        _MODELS[key] = dinv.models.DiffUNet(large_model=True).to(device).eval()
    return _MODELS[key]


class Solver(OverridableSolverMixin, BaseSolver):
    name = "DiffPIR"
    sampling_strategy = "callback"
    parameters = {k: [None] for k in OVERRIDABLE}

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

        # Loaded here, so that the loading time is not measured.
        self.model = get_model(self.device)

    def run(self, callback):
        self.converged = False
        p = resolve_params(solver_params(self.config, "diffpir", self.noise_value), self, OVERRIDABLE)
        self.x = self.x_init.clone()
        self.x_prev = None

        # Register the initial point so Benchopt evaluates iteration 0.
        if not callback():
            return

        sampler = dinv.sampling.DiffPIR(
            self.model, data_fidelity=dinv.optim.data_fidelity.L2(),
            sigma=self.noise_value, max_iter=p["max_iter"],
            zeta=p["zeta"], lambda_=p["lambda_"], device=self.device,
        )
        with torch.no_grad():
            x = sampler(self.y, self.physics, seed=p["seed"], x_init=self.x_init)
        self.x_prev = self.x
        self.x = x.clamp(0, 1)
        self.converged = True
        # One more call, so that benchopt records the final iterate.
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
