# Download the image splits used by the dataset benchmark:
#   - CBSD68/     test split: the 68 color images of CBSD68 (0000.png ... 0067.png),
#                 from the DeepInverse copy on HuggingFace. CBSD10/ = first 10 of them.
#   - BSD32_val/  validation split, used for all hyperparameter selection: the 32
#                 images of the BSDS500 "val" split (= BSD100) that are not in
#                 CBSD68. They are disjoint from the test split and from the
#                 BSD400 training set of the DRUNet denoisers.
# Usage (from this folder or anywhere):  python prepare_datasets.py
import io
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CBSD68_URL = "https://huggingface.co/datasets/deepinv/CBSD68/resolve/main/CBSD68.tar.gz"
BSDS_VAL_URL = "https://raw.githubusercontent.com/BIDS/BSDS500/master/BSDS500/data/images/val/{}.jpg"
VAL_IDS = [
    "156065", "361010", "37073", "376043", "38082", "38092", "385039", "41033",
    "41069", "42012", "42049", "43074", "45096", "54082", "55073", "58060",
    "62096", "65033", "66053", "69015", "69020", "69040", "76053", "78004",
    "8023", "85048", "86000", "86016", "86068", "87046", "89072", "97033",
]  # 32 images of the BSDS500 "val" split that are not in CBSD68


def download(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def prepare_cbsd68():
    out = HERE / "CBSD68"
    if out.exists() and len(list(out.glob("*.png"))) == 68:
        print("CBSD68 already prepared")
        return
    out.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(download(CBSD68_URL)), mode="r:gz") as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.endswith(".png"):
                (out / Path(m.name).name).write_bytes(tar.extractfile(m).read())
    print(f"CBSD68: {len(list(out.glob('*.png')))} images")


def prepare_val():
    out = HERE / "BSD32_val"
    out.mkdir(exist_ok=True)
    for i in VAL_IDS:
        target = out / f"{i}.png"
        if not target.exists():
            Image.open(io.BytesIO(download(BSDS_VAL_URL.format(i)))).convert("RGB").save(target)
    print(f"BSD32_val: {len(list(out.glob('*.png')))} images")


def check_cbsd10():
    """CBSD10 (used in the first version of the paper) must be the first 10 images of CBSD68."""
    arr = lambda p: np.asarray(Image.open(p).convert("RGB"))
    for p in sorted((HERE / "CBSD10").glob("*.png")):
        assert np.array_equal(arr(p), arr(HERE / "CBSD68" / p.name)), p.name
    print("CBSD10 == first 10 images of CBSD68: OK")


if __name__ == "__main__":
    prepare_cbsd68()
    prepare_val()
    check_cbsd10()
