# Generation of the degraded problems, shared by the benchopt dataset and the
# stand-alone scripts.
#   - deblur: Levin09 motion blur, initialization A^T y.
#   - sr:     Gaussian blur + downsampling by sf (Hurault et al.), bicubic initialization.
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import deepinv as dinv
from deepinv.utils import load_degradation

from custom_utils import CauchyNoise
from benchmark_utils.configs import SPLITS

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"
CROP = 256

# Device of the problems: every solver runs on the device of y (e.g. set "cuda:1").
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def list_images(split):
    """Sorted image names of a dataset split (empty if not prepared yet)."""
    folder = DATASETS_DIR / SPLITS[split]
    if not folder.exists():
        return []
    return sorted(f.name for f in folder.iterdir() if f.suffix in (".png", ".jpg"))


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def shift_pixel(x, sf):
    """Torch version of Hurault's utils_sr.shift_pixel (upper_left=True): bilinear
    resampling at (i + (sf-1)/2, j + (sf-1)/2), coordinates clipped to the image."""
    shift = (sf - 1) * 0.5
    if shift == 0:
        return x
    h, w = x.shape[-2:]
    ys = torch.clamp(torch.arange(h, device=x.device, dtype=x.dtype) + shift, 0, h - 1)
    xs = torch.clamp(torch.arange(w, device=x.device, dtype=x.dtype) + shift, 0, w - 1)
    gy, gx = torch.meshgrid(2 * ys / (h - 1) - 1, 2 * xs / (w - 1) - 1, indexing="ij")
    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def bicubic_init(y, sf, size):
    """Bicubic upsampling of the low-resolution image, realigned with the
    top-left sampling of the downsampling operator."""
    x0 = F.interpolate(y, size=size, mode="bicubic", align_corners=False)
    return shift_pixel(x0, sf)


def observe(physics, x_true, cfg, noise_value):
    """Noisy observation y = A x_true + noise, with the noise drawn on the CPU
    so that it does not depend on the GPU"""
    if cfg["noise_type"] == "cauchy":
        return physics(x_true)
    clean = physics.A(x_true)
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    noise = torch.randn(clean.shape, generator=gen, dtype=clean.dtype)
    return clean + noise_value * noise.to(clean.device)


def make_problem(cfg, img_name, kernel_index, split="test", noise_value=None, sf=None,
                 device=DEVICE):
    """Build (physics, y, x_true, x_init, noise_value) for one image and kernel."""
    set_seed(cfg["seed"])
    task = cfg.get("task", "deblur")
    noise_value = cfg["noise_value"] if noise_value is None else noise_value

    # Load and center-crop the image (and crop to a multiple of sf for SR).
    img = Image.open(DATASETS_DIR / SPLITS[split] / img_name).convert("RGB")
    transform = transforms.Compose([transforms.CenterCrop(CROP), transforms.ToTensor()])
    x_true = transform(img).unsqueeze(0).to(device)
    if task == "sr":
        sf = cfg["sf"] if sf is None else sf
        h, w = x_true.shape[-2:]
        x_true = x_true[..., : h - h % sf, : w - w % sf].contiguous()

    if cfg["noise_type"] == "cauchy":
        noise_model = CauchyNoise(gamma=noise_value)  # drawn on CPU
    else:
        # Not used to draw the noise (see observe), but DiffPIR reads its sigma.
        noise_model = dinv.physics.noise.GaussianNoise(sigma=noise_value)

    if "kernel_indices" in cfg and kernel_index not in cfg["kernel_indices"]:
        raise ValueError(f"kernel_index {kernel_index} not available for task '{task}' "
                         f"(choices: {cfg['kernel_indices']})")
    img_size = tuple(x_true.shape[1:])

    if task == "deblur":
        kernel = load_degradation("Levin09.npy", DATASETS_DIR / "kernels",
                                  index=kernel_index).to(torch.float32)
        kernel = kernel.unsqueeze(0).unsqueeze(0)
        physics = dinv.physics.BlurFFT(img_size=img_size, filter=kernel,
                                       device=device, noise_model=noise_model)
        y = observe(physics, x_true, cfg, noise_value)
        x_init = physics.A_adjoint(y)
    elif task == "sr":
        kernels = np.load(DATASETS_DIR / "kernels" / "kernels_sr.npy")
        kernel = torch.from_numpy(kernels[kernel_index]).float()[None, None].to(device)
        physics = dinv.physics.Downsampling(img_size=img_size, filter=kernel, factor=sf,
                                            padding="circular", device=device,
                                            noise_model=noise_model)
        y = observe(physics, x_true, cfg, noise_value)
        x_init = bicubic_init(y, sf, img_size[-2:])
    else:
        raise ValueError(f"Unknown task '{task}'")

    return dict(physics=physics, y=y, x_true=x_true, x_init=x_init,
                noise_value=noise_value)
