# Benchopt dataset for the CBSD10 deblurring experiments.
# The benchopt parameter `config` selects the experiment (noise type + level),
# while `img_name` and `kernel_index` sweep the whole CBSD10 dataset over all
# Levin09 blur kernels. Noise model, noise level and seed come from the central
# config table.
from pathlib import Path
import os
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
    from benchmark_utils.configs import CONFIGS, get_config, KERNEL_INDICES

# Image list discovered once from the CBSD10 folder.
_base_dir = Path(__file__).resolve().parent.parent
_img_dir = _base_dir / "datasets" / "CBSD10"
_img_names = sorted([f for f in os.listdir(_img_dir) if f.endswith(('.png', '.jpg'))])


class Dataset(BaseDataset):
    name = "Deblurring_Dataset"

    parameters = {
        'config': list(CONFIGS),
        'img_name': _img_names,
        'kernel_index': KERNEL_INDICES,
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

        # Load and center-crop the current CBSD10 image.
        img_path = base_dir / "datasets" / cfg["dataset_dir"] / self.img_name
        img = Image.open(img_path).convert("RGB")
        transform = transforms.Compose([
            transforms.CenterCrop(256),
            transforms.ToTensor(),
        ])
        x_true = transform(img).unsqueeze(0).to(device)

        # Load the current Levin09 blur kernel.
        deg_dir = base_dir / "datasets" / "kernels"
        deg_dir.mkdir(parents=True, exist_ok=True)
        kernel_torch = load_degradation(
            "Levin09.npy", deg_dir, index=self.kernel_index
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

        return dict(
            A=physics, y=y, x_true=x_true,
            noise_value=cfg["noise_value"], noise_type=cfg["noise_type"],
            config=self.config,
        )
