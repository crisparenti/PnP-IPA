# Benchopt objective for PnP deblurring on the CBSD10 dataset.
# Receives the degraded problem (A, y) and ground truth from the dataset and
# scores each solver iterate by relative change (stopping metric) and PSNR.
# The selected experiment "config" (noise type + level) is forwarded to the
# solvers.
from benchopt import BaseObjective, safe_import_context

with safe_import_context() as import_ctx:
    import torch
    import deepinv as dinv


class Objective(BaseObjective):
    name = "PnP-IPA Deblurring Benchmark"
    min_benchopt_version = "1.5"

    def set_data(self, A, y, x_true, noise_value, noise_type, config):
        self.A = A
        self.y = y
        self.x_true = x_true
        self.noise_value = noise_value
        self.noise_type = noise_type
        self.config = config
        self.psnr_metric = dinv.metric.PSNR(max_pixel=1.0)

    def get_objective(self):
        self.iter_count = 1

        # Free CUDA memory before each solver starts.
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return dict(
            A=self.A, y=self.y,
            noise_value=self.noise_value, noise_type=self.noise_type,
            config=self.config,
        )

    def get_one_result(self):
        """Dummy empty result used by Benchopt for initialization."""
        return dict(x=torch.zeros_like(self.x_true), x_prev=None)

    def evaluate_result(self, x, x_prev=None,
                        alpha_k=None, ls_iters=None, inner_iters=None,
                        sum_inner_iters=None, sum_inner_iters_sq=None,
                        sum_ls_iters=None, sum_ls_iters_sq=None,
                        n_outer=None):
        if x_prev is None:
            dist = 1.0  # avoid inf, which breaks log-scale plots
        else:
            dist = (torch.norm(x - x_prev) / (torch.norm(x_prev) + 1e-8)).item()

        psnr = self.psnr_metric(x, self.x_true).item()

        print(f"Iter: {self.iter_count:3d} | PSNR: {psnr:.2f} dB | Dist: {dist:.2e}", flush=True)
        self.iter_count += 1


        result = dict(value=dist, psnr=psnr)
        if alpha_k is not None:
            result["alpha_k"] = float(alpha_k)
        if ls_iters is not None:
            result["ls_iters"] = int(ls_iters)
        if inner_iters is not None:
            result["inner_iters"] = int(inner_iters)
        if sum_inner_iters is not None:
            result["sum_inner_iters"] = int(sum_inner_iters)
        if sum_inner_iters_sq is not None:
            result["sum_inner_iters_sq"] = int(sum_inner_iters_sq)
        if sum_ls_iters is not None:
            result["sum_ls_iters"] = int(sum_ls_iters)
        if sum_ls_iters_sq is not None:
            result["sum_ls_iters_sq"] = int(sum_ls_iters_sq)
        if n_outer is not None:
            result["n_outer"] = int(n_outer)

        return result
