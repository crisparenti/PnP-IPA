# PnP-IPA solver (Plug-and-Play Inexact Proximal Algorithm).
from pathlib import Path
from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    from datetime import datetime
    import numpy as np
    import torch
    import torchvision
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import deepinv as dinv
    from custom_utils import HuraultProxDenoiser, CauchyFidelity
    from pnp_ipa_restoration import PnP_IPA
    from benchmark_utils.configs import get_config, solver_params
    from benchmark_utils.overrides import resolve_params, OverridableSolverMixin

OVERRIDABLE = ['lamb', 'sigma_factor', 'alpha', 'alpha_decrease_every', 'alpha_decrease_factor', 'alpha_min', 'alpha_max', 'max_iter_inner']


class Solver(OverridableSolverMixin, BaseSolver):
    name = "PnP-IPA"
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
        self.algo_ipa = None

    def run(self, callback):
        # benchopt reuses the solver object: reset the state of the previous problem.
        self.x_prev = None
        p = resolve_params(solver_params(self.config, "pnp_ipa", self.noise_value), self, OVERRIDABLE)
        self.x = self.x_init.clone()

        # Register the initial point so Benchopt evaluates iteration 0.
        if not callback():
            return

        def benchopt_bridge(x_new, x_old):
            self.x = x_new
            self.x_prev = x_old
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

        _save_convergence(self, algo_ipa)
        _save_reconstruction(self)

    def get_result(self):
        x = getattr(self, 'x', self.y)
        x_prev = getattr(self, 'x_prev', None)
        return dict(
            x=x.detach().clone() if x is not None else None,
            x_prev=x_prev.detach().clone() if x_prev is not None else None,
            # Safeguards: inner/line-search caps reached, stationarity test, d_C.
            **_safeguards(self.algo_ipa),
        )


def _safeguards(eng):
    """Safeguard diagnostics of the PnP_IPA engine (None before it runs)."""
    keys = ["inner_cap_hits", "ls_cap_hits", "min_r_rel", "stationary", "max_dist_C", "converged"]
    if eng is None or not hasattr(eng, "inner_cap_hits"):
        return {k: None for k in keys}
    out = {k: getattr(eng, k) for k in keys}
    out["stationary"] = int(out["stationary"])
    out["converged"] = int(out["converged"])
    return out


def _save_reconstruction(solver):
    """Save the final reconstruction into reconstructions/<config>/."""
    img_folder = Path(__file__).resolve().parent.parent / "reconstructions" / solver.config
    img_folder.mkdir(parents=True, exist_ok=True)
    prefix = f"{solver.recon_tag}_" if solver.recon_tag else ""
    torchvision.utils.save_image(solver.x, img_folder / f"{prefix}recon_{solver.name}.png")


def _save_convergence(solver, engine):
    """Save the PnP-IPA per-iteration histories (merit Phi, line searches, alpha_k,
    inner iterations) to outputs/convergence_<config>_<timestamp>.npz."""
    outputs_dir = Path(__file__).resolve().parent.parent / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%S")
    out_file = outputs_dir / f"convergence_{solver.config}_{timestamp}.npz"
    np.savez(
        out_file,
        merit=np.asarray(getattr(engine, "merit_history", []), dtype=float),
        line_searches=np.asarray(getattr(engine, "ls_history", []), dtype=int),
        alphas=np.asarray(getattr(engine, "alpha_history", []), dtype=float),
        inner_iters=np.asarray(getattr(engine, "inner_iters_history", []), dtype=int),
        min_r_rel=getattr(engine, "min_r_rel", np.nan),
        inner_cap_hits=getattr(engine, "inner_cap_hits", -1),
        ls_cap_hits=getattr(engine, "ls_cap_hits", -1),
    )
    print(f"[PnP-IPA convergence] saved {out_file.name}", flush=True)
