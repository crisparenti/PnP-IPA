# Prox-PnP solver (proximal Plug-and-Play, gradient step + proximal denoiser).
# Available for every config.
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    import torchvision
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from custom_utils import HuraultProxDenoiser, CauchyFidelity
    from benchmark_utils.configs import get_config, solver_params, lipschitz_fdata
    from benchmark_utils.overrides import resolve_params, OverridableSolverMixin

OVERRIDABLE = ['stepsize', 'stepsize_factor', 'noise_factor']


class Solver(OverridableSolverMixin, BaseSolver):
    name = "Prox-PnP"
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

        if noise_type == "cauchy":
            self.data_fidelity = CauchyFidelity(gamma=noise_value)
        else:
            self.data_fidelity = dinv.optim.data_fidelity.L2()

        self.prox_denoiser = HuraultProxDenoiser(device=self.device)

    def run(self, callback):
        # benchopt reuses the solver object: reset the state of the previous problem.
        self.x_prev = None
        self.converged = False
        p = resolve_params(solver_params(self.config, "prox_pnp", self.noise_value), self, OVERRIDABLE)
        if self.stepsize is None and "stepsize_factor" in p:
            stepsize = p["stepsize_factor"] / lipschitz_fdata(self.noise_type, self.noise_value)
        else:
            stepsize = p["stepsize"]
        g_param = max(self.noise_value * p["noise_factor"], p.get("sigma_min", 0.0))
        tol = p["tol"]

        self.x = self.x_init.clone()

        with torch.no_grad():
            while callback():
                self.x_prev = self.x.clone()

                grad_f = self.data_fidelity.grad(self.x, self.y, self.physics)
                z = self.x - stepsize * grad_f
                self.x = self.prox_denoiser(z, g_param)

                if torch.norm(self.x - self.x_prev) / (torch.norm(self.x_prev) + 1e-8) < tol:
                    self.converged = True
                    break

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
