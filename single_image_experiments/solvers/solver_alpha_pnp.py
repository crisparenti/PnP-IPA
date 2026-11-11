# alpha-PnP solver (relaxed/averaged Plug-and-Play with a relaxed denoiser).
# Gaussian-noise method only: it is skipped for the Cauchy config.
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    import torchvision
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from custom_utils import RelaxedHuraultProxDenoiser
    from benchmark_utils.configs import get_config, solver_params
    from benchmark_utils.overrides import resolve_params, OverridableSolverMixin

OVERRIDABLE = ['lamb', 'alpha', 'sigma_factor', 'gamma_relax']


class Solver(OverridableSolverMixin, BaseSolver):
    name = "alpha-PnP"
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

        p = resolve_params(solver_params(config, "alpha_pnp", noise_value), self, OVERRIDABLE)
        self.denoiser = RelaxedHuraultProxDenoiser(
            gamma_relax=p["gamma_relax"], device=self.device
        )

    def run(self, callback):
        # benchopt reuses the solver object: reset the state of the previous problem.
        self.x_prev = None
        self.converged = False
        p = resolve_params(solver_params(self.config, "alpha_pnp", self.noise_value), self, OVERRIDABLE)
        lamb_val = p["lamb"]
        alpha_val = p["alpha"]
        sigma_den = p["sigma_factor"] * self.noise_value
        tol = p["tol"]

        self.x = self.x_init.clone()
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
