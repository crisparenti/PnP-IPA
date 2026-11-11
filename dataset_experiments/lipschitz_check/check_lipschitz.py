# Empirical check of the assumption L_{g_sigma} < 1 along PnP-IPA trajectories.
#
# The extreme eigenvalues of Hess g_sigma are estimated with Lanczos (Hessian-vector
# products by double backpropagation) at p_start = A^T y and at the points p~_k where
# PnP-IPA evaluates the denoiser (x_k = D(p~_k)). The problems are those of the
# benchmark and PnP-IPA runs with the hyperparameters of the config table.
#
# Example:
#   python check_lipschitz.py --configs gaussian_low gaussian_high cauchy --images 0000.png 0001.png 0002.png --kernels 0 1
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.append(str(BASE))

import deepinv as dinv
from deepinv.models.utils import get_weights_url
from custom_utils import CauchyFidelity, HuraultProxDenoiser
from pnp_ipa_restoration import PnP_IPA
from benchmark_utils.configs import get_config
from benchmark_utils.problems import DEVICE, make_problem as _make_problem


# --------------------------------------------------------------------------- #
# Problem generation (same generator as datasets/dataset_restoration.py)
# --------------------------------------------------------------------------- #
def make_problem(cfg, img_name, kernel_index, device, split="test"):
    pb = _make_problem(cfg, img_name, kernel_index, split=split, device=device)
    return pb["physics"], pb["y"], pb["x_true"], pb["x_init"]


# --------------------------------------------------------------------------- #
# Denoiser wrapper recording the last point where grad g_sigma was evaluated
# --------------------------------------------------------------------------- #
class RecordingPrior(torch.nn.Module):
    """Transparent wrapper: the last call to calculate_grad inside prox_inner is
    exactly at p~_k (y~_k = D(p~_k)), so after each outer iteration `last_p`
    holds the point at which the assumption must be checked."""

    def __init__(self, prior):
        super().__init__()
        self.prior = prior
        self.last_p = None

    def calculate_grad(self, x, sigma):
        self.last_p = x.detach().clone()
        return self.prior.calculate_grad(x, sigma)


def check_weights_loaded(prior, device):
    """HuraultProxDenoiser loads with strict=False: make sure no key is silently
    missing (otherwise part of the network would keep random weights)."""
    url = get_weights_url(model_name="gradientstep", file_name="Prox-DRUNet.ckpt")
    ckpt = torch.hub.load_state_dict_from_url(url, map_location=device,
                                              file_name="Prox-DRUNet.ckpt")
    sd = ckpt.get("state_dict", ckpt)
    clean = {k.replace("student_grad.model.", ""): v for k, v in sd.items()
             if k.startswith("student_grad.model.")}
    res = prior.net.load_state_dict(clean, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"Weight mismatch: missing={res.missing_keys}, "
                           f"unexpected={res.unexpected_keys}")
    print(f"[weights] Prox-DRUNet: {len(clean)} tensors loaded, no missing/unexpected keys")


# --------------------------------------------------------------------------- #
# Extreme eigenvalues of Hess g_sigma(p) via Lanczos
# --------------------------------------------------------------------------- #
def hessian_extreme_eigs(prior, p, sigma, n_lanczos=30, seed=0):
    """Lanczos (full reorthogonalization) on v -> Hess g_sigma(p) v.

    Returns the extreme Ritz values and their residual bounds: for each Ritz
    pair (theta, u), ||H u - theta u|| = res, hence H has an eigenvalue in
    [theta - res, theta + res]. Ritz values are inner estimates
    (theta_max <= lambda_max, theta_min >= lambda_min)."""
    with torch.enable_grad():
        p = p.detach().clone().float().requires_grad_(True)
        grad_g, _ = prior.calculate_grad(p, sigma)   # built with create_graph=True

        def hvp(v):
            return torch.autograd.grad(grad_g, p, grad_outputs=v, retain_graph=True)[0]

        gen = torch.Generator(device=p.device).manual_seed(seed)
        q = torch.randn(p.shape, device=p.device, generator=gen)
        q = q / q.norm()
        Q, alphas, betas = [q], [], []
        for j in range(n_lanczos):
            w = hvp(Q[-1]).detach()
            a = torch.sum(w * Q[-1])
            alphas.append(a.item())
            for _ in range(2):                          # full reorthogonalization
                for qi in Q:
                    w = w - torch.sum(w * qi) * qi
            b = w.norm()
            if b.item() < 1e-10 or j == n_lanczos - 1:
                betas.append(b.item())
                break
            betas.append(b.item())
            Q.append(w / b)

    m = len(alphas)
    T = np.diag(alphas) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1)
    evals, evecs = np.linalg.eigh(T)
    res = np.abs(betas[m - 1] * evecs[-1, :])          # Ritz residuals
    del grad_g, Q
    return dict(lam_max=float(evals[-1]), res_max=float(res[-1]),
                lam_min=float(evals[0]), res_min=float(res[0]),
                spec_norm=float(max(abs(evals[-1]), abs(evals[0]))),
                n_lanczos=m)


def symmetry_check(prior, p, sigma):
    """Sanity check <u, H v> == <v, H u> (H must be symmetric: it is a Hessian)."""
    with torch.enable_grad():
        p = p.detach().clone().float().requires_grad_(True)
        grad_g, _ = prior.calculate_grad(p, sigma)
        u, v = torch.randn_like(p), torch.randn_like(p)
        Hv = torch.autograd.grad(grad_g, p, grad_outputs=v, retain_graph=True)[0]
        Hu = torch.autograd.grad(grad_g, p, grad_outputs=u)[0]
    a, b = torch.sum(u * Hv).item(), torch.sum(v * Hu).item()
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


# --------------------------------------------------------------------------- #
# One (config, image, kernel) case
# --------------------------------------------------------------------------- #
def run_case(config, img_name, kernel_index, prior, device, args):
    cfg = get_config(config)
    p_cfg = cfg["pnp_ipa"]
    sigma = cfg["noise_value"] * p_cfg["sigma_factor"]
    physics, y, x_true, x_init = make_problem(cfg, img_name, kernel_index, device, args.split)

    if cfg["noise_type"] == "cauchy":
        data_fidelity = CauchyFidelity(gamma=cfg["noise_value"])
    else:
        data_fidelity = dinv.optim.data_fidelity.L2()

    rec = RecordingPrior(prior)
    # Same alpha schedule as solvers/solver_pnp_ipa.py (interval widened to contain alpha_0).
    algo = PnP_IPA(prior=rec, data_fidelity=data_fidelity, lamb=p_cfg["lamb"],
                   alpha=p_cfg["alpha"], sigma_denoiser=sigma,
                   maxitr=p_cfg["maxitr"], max_iter_inner=p_cfg["max_iter_inner"],
                   alpha_decrease_every=p_cfg["alpha_decrease_every"],
                   alpha_decrease_factor=p_cfg.get("alpha_decrease_factor", 3.0),
                   alpha_min=min(p_cfg.get("alpha_min", 1e2), p_cfg["alpha"]),
                   alpha_max=max(p_cfg.get("alpha_max", 1e6), p_cfg["alpha"]),
                   print_each_step=False)

    records = []
    state = {"k": 0, "pending": None}

    def evaluate(k, p, rel_diff):
        out = hessian_extreme_eigs(prior, p, sigma, n_lanczos=args.n_lanczos, seed=k)
        # Near the threshold the estimate must be sharp: refine with more steps.
        if max(out["lam_max"] + out["res_max"], -(out["lam_min"] - out["res_min"])) >= args.refine_above:
            out = hessian_extreme_eigs(prior, p, sigma, n_lanczos=args.n_refine, seed=k)
            out["refined"] = True
        out.update(k=k, rel_diff=rel_diff)
        records.append(out)

    def callback(x, x_old):
        # Called after outer iteration k (1-based); rec.last_p = p~_k.
        state["k"] += 1
        k = state["k"]
        rel_diff = (torch.norm(x - x_old) / (torch.norm(x_old) + 1e-8)).item()
        if k <= args.dense_first or k % args.every == 0:
            evaluate(k, rec.last_p, rel_diff)
            state["pending"] = None
        else:
            state["pending"] = (k, rec.last_p, rel_diff)   # evaluated if it is the last one
        if args.max_iter is not None and k >= args.max_iter:
            raise StopIteration

    t0 = time.time()
    # k = 0: p_start = x_init, the first point where the denoiser is evaluated.
    evaluate(0, x_init, float("nan"))
    sym_err = symmetry_check(prior, x_init, sigma)
    try:
        with torch.no_grad():
            x = algo(y=y, physics=physics, x_init=x_init, callback=callback)
    except StopIteration:
        x = None
    if state["pending"] is not None:                      # always check the final p~_k
        evaluate(*state["pending"])
    elapsed = time.time() - t0

    psnr = None
    if x is not None:
        psnr = dinv.metric.PSNR(max_pixel=1.0)(x, x_true).item()

    lam_max = [r["lam_max"] for r in records]
    lam_min = [r["lam_min"] for r in records]
    spec = [r["spec_norm"] for r in records]
    result = dict(
        config=config, noise_type=cfg["noise_type"], noise_value=cfg["noise_value"],
        sigma_denoiser=sigma, lamb=p_cfg["lamb"], image=img_name, kernel=kernel_index,
        n_outer=state["k"], converged=x is not None, psnr=psnr, elapsed_s=elapsed,
        n_checked=len(records), symmetry_rel_err=sym_err,
        max_lam_max=max(lam_max), min_lam_min=min(lam_min), max_spec_norm=max(spec),
        final_lam_max=records[-1]["lam_max"], final_lam_min=records[-1]["lam_min"],
        final_spec_norm=records[-1]["spec_norm"],
        n_violations_lam_max=int(sum(v >= 1 for v in lam_max)),
        n_violations_spec=int(sum(v >= 1 for v in spec)),
        # Behaviour of the algorithm along the same run (robustness w.r.t. violations).
        algo_converged=bool(getattr(algo, "converged", False)),
        algo_stationary=bool(getattr(algo, "stationary", False)),
        inner_cap_hits=int(getattr(algo, "inner_cap_hits", -1)),
        ls_cap_hits=int(getattr(algo, "ls_cap_hits", -1)),
        merit_nonincreasing=bool(np.all(np.diff(algo.merit_history) <= 1e-6 * np.abs(algo.merit_history[:-1]))) if len(algo.merit_history) > 1 else True,
        n_merit_increases=int(np.sum(np.diff(algo.merit_history) > 1e-6 * np.abs(algo.merit_history[:-1]))) if len(algo.merit_history) > 1 else 0,
        records=records,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+",
                        default=["gaussian_low", "gaussian_high", "cauchy"])
    parser.add_argument("--images", nargs="+",
                        default=["0000.png", "0001.png", "0002.png"])
    parser.add_argument("--kernels", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--split", default="test",
                        help="image split (test = CBSD68, whose first images are those of CBSD10)")
    parser.add_argument("--n-lanczos", type=int, default=30,
                        help="Lanczos steps (= Hessian-vector products) per checked point")
    parser.add_argument("--n-refine", type=int, default=100,
                        help="Lanczos steps used to refine points close to the threshold")
    parser.add_argument("--refine-above", type=float, default=0.98,
                        help="refine when lam_max + residual (or -lam_min + residual) exceeds this")
    parser.add_argument("--dense-first", type=int, default=10,
                        help="check every p~_k for the first iterations")
    parser.add_argument("--every", type=int, default=1,
                        help="afterwards, check p~_k every this many iterations")
    parser.add_argument("--max-iter", type=int, default=None,
                        help="optional cap on outer iterations (debug)")
    parser.add_argument("--out-dir", default=str(HERE / "results"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = DEVICE
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior = HuraultProxDenoiser(device=device)
    check_weights_loaded(prior, device)
    for prm in prior.net.parameters():
        prm.requires_grad_(False)

    for config in args.configs:
        for img_name in args.images:
            for kernel_index in args.kernels:
                split_tag = "" if args.split in ("test", "paper") else f"{args.split}_"
                tag = f"{config}_{split_tag}{Path(img_name).stem}_k{kernel_index}"
                out_file = out_dir / f"{tag}.json"
                if out_file.exists() and not args.overwrite:
                    print(f"[skip] {tag} (already done)")
                    continue
                print(f"[run ] {tag}", flush=True)
                res = run_case(config, img_name, kernel_index, prior, device, args)
                out_file.write_text(json.dumps(res, indent=1))
                print(f"       outer={res['n_outer']} checked={res['n_checked']} "
                      f"PSNR={res['psnr']} time={res['elapsed_s']:.0f}s | "
                      f"max lam_max={res['max_lam_max']:.4f} "
                      f"min lam_min={res['min_lam_min']:.4f} "
                      f"max ||H||={res['max_spec_norm']:.4f} "
                      f"(sym err {res['symmetry_rel_err']:.1e})", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
