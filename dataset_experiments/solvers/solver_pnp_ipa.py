# PnP-IPA solver (Plug-and-Play Inexact Proximal Algorithm).
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torch
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from custom_utils import HuraultProxDenoiser, CauchyFidelity
    from pnp_ipa_restoration import PnP_IPA
    from benchmark_utils.configs import get_config, solver_params
    from benchmark_utils.overrides import resolve_params, OverridableSolverMixin

OVERRIDABLE = ["lamb", "sigma_factor", "alpha", "alpha_decrease_every",
               "alpha_decrease_factor", "alpha_min", "alpha_max", "max_iter_inner"]


class Solver(OverridableSolverMixin, BaseSolver):
    name = "PnP-IPA"
    sampling_strategy = "callback"
    parameters = {k: [None] for k in OVERRIDABLE}

    def skip(self, A, y, x_init, noise_value, noise_type, config):
        if self.name not in get_config(config)["solvers"]:
            return True, f"{self.name} not used in config '{config}'"
        return False, None

    def set_objective(self, A, y, x_init, noise_value, noise_type, config):
        self.physics = A
        self.y = y
        self.x_init = x_init
        self.noise_value = noise_value
        self.noise_type = noise_type
        self.config = config
        self.device = self.y.device

        if noise_type == "cauchy":
            self.data_fidelity = CauchyFidelity(gamma=noise_value)
        else:
            self.data_fidelity = dinv.optim.data_fidelity.L2()

        self.prox_denoiser = HuraultProxDenoiser(device=self.device)

        # Initialize per-iteration diagnostics
        self.last_alpha = float('nan')
        self.last_ls_iters = -1
        self.last_inner_iters = -1

        self.sum_inner_iters = 0
        self.sum_inner_iters_sq = 0
        self.sum_ls_iters = 0
        self.sum_ls_iters_sq = 0
        self.n_outer = 0
        self.algo_ipa = None

    def run(self, callback):
        # benchopt reuses the solver object: reset the state of the previous problem.
        self.x_prev = None
        p = resolve_params(solver_params(self.config, "pnp_ipa", self.noise_value), self, OVERRIDABLE)
        self.x = self.x_init

        # Register the initial point so Benchopt evaluates iteration 0.
        if not callback():
            return

        def benchopt_bridge(x_new, x_old):
            self.x = x_new
            self.x_prev = x_old
            # Pull the latest per-iteration diagnostics from the engine
            self.last_alpha = algo_ipa.last_alpha
            self.last_ls_iters = algo_ipa.last_ls_iters
            self.last_inner_iters = algo_ipa.last_inner_iters
            if self.last_inner_iters >= 0 and self.last_ls_iters >= 0:
                self.sum_inner_iters    += self.last_inner_iters
                self.sum_inner_iters_sq += self.last_inner_iters ** 2
                self.sum_ls_iters       += self.last_ls_iters
                self.sum_ls_iters_sq    += self.last_ls_iters ** 2
                self.n_outer            += 1
            if not callback():
                raise StopIteration()

        # [alpha_min, alpha_max] must contain alpha_0.
        alpha_min = min(p.get("alpha_min", 1e2), p["alpha"])
        alpha_max = max(p.get("alpha_max", 1e6), p["alpha"])

        algo_ipa = PnP_IPA(
            prior=self.prox_denoiser,
            data_fidelity=self.data_fidelity,
            lamb=p["lamb"],
            alpha=p["alpha"],
            sigma_denoiser=self.noise_value * p["sigma_factor"],
            maxitr=p["maxitr"],
            max_iter_inner=p["max_iter_inner"],
            alpha_decrease_every=p["alpha_decrease_every"],
            alpha_decrease_factor=p.get("alpha_decrease_factor", 3.0),
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )
        self.algo_ipa = algo_ipa

        try:
            _ = algo_ipa(
                y=self.y, physics=self.physics, x_init=self.x,
                clean_img=None, callback=benchopt_bridge,
            )
        except StopIteration:
            pass

        # One more call, so that benchopt records the final iterate.
        if algo_ipa.converged or algo_ipa.stationary:
            callback()

    def get_result(self):
        x = getattr(self, 'x', self.y)
        x_prev = getattr(self, 'x_prev', None)
        eng = self.algo_ipa
        return dict(
            x=x.detach().clone() if x is not None else None,
            x_prev=x_prev.detach().clone() if x_prev is not None else None,
            # Per-iteration diagnostics consumed by Objective.evaluate_result.
            alpha_k=float(self.last_alpha),
            ls_iters=int(self.last_ls_iters) if self.last_ls_iters >= 0 else -1,
            inner_iters=int(self.last_inner_iters) if self.last_inner_iters >= 0 else -1,
            sum_inner_iters=int(self.sum_inner_iters),
            sum_inner_iters_sq=int(self.sum_inner_iters_sq),
            sum_ls_iters=int(self.sum_ls_iters),
            sum_ls_iters_sq=int(self.sum_ls_iters_sq),
            n_outer=int(self.n_outer),
            # Safeguards: inner/line-search caps reached, stationarity test, d_C.
            inner_cap_hits=eng.inner_cap_hits if eng is not None and hasattr(eng, "inner_cap_hits") else None,
            ls_cap_hits=eng.ls_cap_hits if eng is not None and hasattr(eng, "ls_cap_hits") else None,
            min_r_rel=eng.min_r_rel if eng is not None and hasattr(eng, "min_r_rel") else None,
            stationary=int(eng.stationary) if eng is not None and hasattr(eng, "stationary") else None,
            max_dist_C=eng.max_dist_C if eng is not None and hasattr(eng, "max_dist_C") else None,
            converged=int(eng.converged) if eng is not None and hasattr(eng, "converged") else 0,
        )
