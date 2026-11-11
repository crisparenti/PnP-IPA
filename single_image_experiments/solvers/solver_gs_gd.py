# GS-GD-Backtracking solver (Gradient-Step denoiser + gradient descent with an
# Armijo backtracking line search on F = data-fidelity + lambda * regularizer).
# Cauchy-noise method only: it is skipped for the Gaussian configs.
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    import torchvision
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from custom_utils import CauchyFidelity
    from benchmark_utils.configs import get_config, solver_params
    from benchmark_utils.overrides import resolve_params, OverridableSolverMixin

OVERRIDABLE = ['stepsize', 'beta', 'sigma_factor', 'lambda_reg']


class Solver(OverridableSolverMixin, BaseSolver):
    name = "GS-GD-Backtracking"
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
        self.data_fidelity = CauchyFidelity(gamma=noise_value)

        self.denoiser = dinv.models.GSDRUNet(pretrained="download").to(self.device)

    def run(self, callback):
        # benchopt reuses the solver object: reset the state of the previous problem.
        self.x_prev = None
        self.converged = False
        p = resolve_params(solver_params(self.config, "gs_gd", self.noise_value), self, OVERRIDABLE)
        stepsize_init = p["stepsize"]
        beta = p["beta"]
        sigma_denoiser = self.noise_value * p["sigma_factor"]
        lambda_reg = p["lambda_reg"]
        tol = p["tol"]

        self.x = self.x_init.clone().detach()

        def eval_objective(x_val):
            f_val = self.data_fidelity(x_val, self.y, self.physics)
            g_val = self.denoiser.potential(x_val, sigma_denoiser)
            return f_val + lambda_reg * g_val

        stepsize = stepsize_init

        while callback():
            self.x_prev = self.x.clone()

            F_curr = eval_objective(self.x)

            grad_f = self.data_fidelity.grad(self.x, self.y, self.physics)
            grad_g = self.x - self.denoiser(self.x, sigma_denoiser)
            grad_total = grad_f + lambda_reg * grad_g
            grad_norm_sq = torch.sum(grad_total ** 2)

            # Backtracking line search (Armijo / descent lemma).
            x_next = (self.x - stepsize * grad_total).detach()
            F_next = eval_objective(x_next)
            while F_next > F_curr - 0.5 * stepsize * grad_norm_sq:
                stepsize = stepsize / beta
                x_next = (self.x - stepsize * grad_total).detach()
                F_next = eval_objective(x_next)
                if stepsize < 1e-12:  # numerical safeguard
                    print(f"[GS-GD] warning: stepsize collapsed below 1e-12 ", flush=True)
                    break

            self.x = x_next.detach()
            self.x_prev = self.x_prev.detach()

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
