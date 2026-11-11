# Benchopt objective for the PnP single-image experiments.
# Saves the clean, degraded and initial images into reconstructions/<config>/ and
# scores each solver iterate by relative change (stopping metric), PSNR and SSIM;
# extra diagnostics returned by a solver are stored as additional columns.
from pathlib import Path
from benchopt import BaseObjective, safe_import_context

with safe_import_context() as import_ctx:
    import torch
    import torchvision
    import deepinv as dinv


class Objective(BaseObjective):
    name = "PnP-IPA Restoration Benchmark"
    min_benchopt_version = "1.5"

    def set_data(self, A, y, x_true, x_init, noise_value, noise_type, config, recon_tag=""):
        self.A = A
        self.y = y
        self.x_true = x_true
        self.x_init = x_init
        self.noise_value = noise_value
        self.noise_type = noise_type
        self.config = config
        self.recon_tag = recon_tag
        self.psnr_metric = dinv.metric.PSNR(max_pixel=1.0)
        self.ssim_metric = dinv.metric.SSIM(max_pixel=1.0)

        # Per-config folder for reconstructed/base images
        benchmark_dir = Path(__file__).resolve().parent
        self.img_folder = benchmark_dir / "reconstructions" / config
        self.img_folder.mkdir(parents=True, exist_ok=True)

        prefix = f"{recon_tag}_" if recon_tag else ""
        torchvision.utils.save_image(self.x_true, self.img_folder / f"{prefix}01_clean.png")
        torchvision.utils.save_image(self.y, self.img_folder / f"{prefix}02_blurred.png")
        torchvision.utils.save_image(self.x_init.clamp(0, 1), self.img_folder / f"{prefix}03_init.png")

    def get_objective(self):
        self.iter_count = 1

        # Free CUDA memory before each solver starts.
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return dict(
            A=self.A, y=self.y, x_init=self.x_init,
            noise_value=self.noise_value, noise_type=self.noise_type,
            config=self.config, recon_tag=self.recon_tag,
        )

    def get_one_result(self):
        """Dummy empty result used by Benchopt for initialization."""
        return dict(x=torch.zeros_like(self.x_true), x_prev=None)

    def evaluate_result(self, x, x_prev=None, **diagnostics):
        if x_prev is None:
            dist = 1.0  # avoid inf, which breaks log-scale plots
        else:
            dist = (torch.norm(x - x_prev) / (torch.norm(x_prev) + 1e-8)).item()

        with torch.no_grad():
            psnr = self.psnr_metric(x, self.x_true).item()
            ssim = self.ssim_metric(x, self.x_true).item()

        print(f"Iter: {self.iter_count:3d} | PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f} "
              f"| Dist: {dist:.2e}", flush=True)
        self.iter_count += 1

        result = dict(value=dist, psnr=psnr, ssim=ssim)
        result.update({k: v for k, v in diagnostics.items() if v is not None})
        return result
