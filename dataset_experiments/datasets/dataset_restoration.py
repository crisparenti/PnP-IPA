# Benchopt dataset for the dataset experiments.
# The benchopt parameter `config` selects the experiment, `split` the image set,
# while `img_name` and `kernel_index` sweep the images and the kernels.
# `noise_value` and `sf` override the config value when not None.
# Use run.py, which selects the images and kernels matching the config and split.
from pathlib import Path
from benchopt import BaseDataset, safe_import_context

with safe_import_context() as import_ctx:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from benchmark_utils.configs import CONFIGS, get_config, KERNEL_INDICES, CODE_HASH
    from benchmark_utils.problems import make_problem, list_images


class Dataset(BaseDataset):
    name = "Restoration_Dataset"

    parameters = {
        'config': list(CONFIGS),
        'split': ['test'],
        'img_name': list_images('test') or list_images('paper'),
        'kernel_index': KERNEL_INDICES,
        'noise_value': [None],
        'sf': [None],
        'code_hash': [CODE_HASH],
    }

    def get_data(self):
        cfg = get_config(self.config)
        pb = make_problem(cfg, self.img_name, self.kernel_index, split=self.split,
                          noise_value=self.noise_value, sf=self.sf)

        return dict(
            A=pb["physics"], y=pb["y"], x_true=pb["x_true"], x_init=pb["x_init"],
            noise_value=pb["noise_value"], noise_type=cfg["noise_type"],
            config=self.config,
        )
