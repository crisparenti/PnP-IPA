# Benchopt dataset for the SINGLE-IMAGE deblurring experiments.
# The benchopt parameter `config` selects the experiment (noise type + level);
# the test image, Levin09 blur kernel, noise model and seed are then read from
# the central config table.
from pathlib import Path
from benchopt import BaseDataset, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    import random
    import numpy as np
    import torch
    import torchvision.transforms as transforms
    from PIL import Image
    import deepinv as dinv
    from deepinv.utils import load_degradation
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from custom_utils import CauchyNoise
    from benchmark_utils.configs import CONFIGS, get_config


class Dataset(BaseDataset):
    name = "Deblurring_Dataset"

    parameters = {
        'config': list(CONFIGS),
    }

    def get_data(self):
        cfg = get_config(self.config)

        seed_val = cfg["seed"]
        torch.manual_seed(seed_val)
        np.random.seed(seed_val)
        random.seed(seed_val)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed_val)
            torch.cuda.manual_seed_all(seed_val)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        base_dir = Path(__file__).resolve().parent.parent

        # Load and center-crop the single test image of this config.
        img_path = base_dir / "datasets" / cfg["image"]
        img = Image.open(img_path).convert("RGB")
        transform = transforms.Compose([
            transforms.CenterCrop(256),
            transforms.ToTensor(),
        ])
        x_true = transform(img).unsqueeze(0).to(device)

        # Load the Levin09 blur kernel for this config.
        deg_dir = base_dir / "datasets" / "kernels"
        deg_dir.mkdir(parents=True, exist_ok=True)
        kernel_torch = load_degradation(
            "Levin09.npy", deg_dir, index=cfg["kernel_index"]
        ).to(torch.float32)
        kernel_torch = kernel_torch.unsqueeze(0).unsqueeze(0)

        # Noise model: Gaussian or Cauchy depending on the config.
        if cfg["noise_type"] == "cauchy":
            noise_model = CauchyNoise(gamma=cfg["noise_value"])
        else:
            noise_model = dinv.physics.noise.GaussianNoise(sigma=cfg["noise_value"])

        physics = dinv.physics.BlurFFT(
            img_size=(3, 256, 256), filter=kernel_torch,
            device=device, noise_model=noise_model,
        )
        y = physics(x_true)

        # Save the kernel visualization in the per-config reconstruction folder.
        img_folder = base_dir / "reconstructions" / self.config
        img_folder.mkdir(parents=True, exist_ok=True)
        import torchvision
        torchvision.utils.save_image(kernel_torch / kernel_torch.max(),
                                     img_folder / "00_kernel.png")

        return dict(
            A=physics, y=y, x_true=x_true,
            noise_value=cfg["noise_value"], noise_type=cfg["noise_type"],
            config=self.config, recon_tag="",
        )
