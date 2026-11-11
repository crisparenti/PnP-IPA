# Download the pretrained weights used by the benchmarks into the torch hub
# cache, so that the runs do not need network access.
# Usage:  python download_weights.py
import torch
import deepinv as dinv
from deepinv.models.utils import get_weights_url


def main():
    print(f"torch hub cache: {torch.hub.get_dir()}")
    url = get_weights_url(model_name="gradientstep", file_name="Prox-DRUNet.ckpt")
    torch.hub.load_state_dict_from_url(url, map_location="cpu", file_name="Prox-DRUNet.ckpt")
    print("Prox-DRUNet: OK")
    dinv.models.DRUNet(pretrained="download", device="cpu")
    print("DRUNet (DPIR): OK")
    dinv.models.GSDRUNet(pretrained="download", device="cpu")
    print("GSDRUNet: OK")
    dinv.models.DiffUNet(large_model=True)
    print("DiffUNet ImageNet (DiffPIR): OK")


if __name__ == "__main__":
    main()
