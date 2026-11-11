# Benchopt dataset for the SINGLE-IMAGE experiments.
# The benchopt parameter `config` selects the experiment; the test image, kernel,
# noise model and seed are read from the central config table. `noise_value` and
# `sf` override the config value when not None.
from pathlib import Path
from benchopt import BaseDataset, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import torchvision
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from benchmark_utils.configs import CONFIGS, get_config, CODE_HASH
    from benchmark_utils.problems import make_problem


class Dataset(BaseDataset):
    name = "Restoration_Dataset"

    parameters = {
        'config': list(CONFIGS),
        'noise_value': [None],
        'sf': [None],
        'code_hash': [CODE_HASH],
    }

    def get_data(self):
        cfg = get_config(self.config)
        pb = make_problem(cfg, cfg["image"], cfg["kernel_index"], split="single",
                          noise_value=self.noise_value, sf=self.sf)

        # Save the kernel visualization in the per-config reconstruction folder.
        img_folder = Path(__file__).resolve().parent.parent / "reconstructions" / self.config
        img_folder.mkdir(parents=True, exist_ok=True)
        kernel = pb["physics"].filter
        torchvision.utils.save_image(kernel / kernel.max(), img_folder / "00_kernel.png")

        return dict(
            A=pb["physics"], y=pb["y"], x_true=pb["x_true"], x_init=pb["x_init"],
            noise_value=pb["noise_value"], noise_type=cfg["noise_type"],
            config=self.config, recon_tag="",
        )
