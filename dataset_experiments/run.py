# Launcher for the dataset benchmark.
# Select the config and the image split; this resolves the images and kernels to
# sweep and calls `benchopt run` with the output
# outputs/run_<config>_<split>_<...>_<timestamp>.parquet.
#
# Examples:
#   python run.py --noise-type gaussian --noise-level high            # test split (CBSD68)
#   python run.py --config cauchy --split val --noise-value 0.005     # other Cauchy gamma
#   python run.py --config sr_low --sf 3                              # super-resolution x3
#   python run.py --config cauchy --kernel 5 --image 0003.png         # one (image, kernel) cell
#   python run.py --config cauchy --split val -- -s "PnP-IPA[lamb=[100,300]]"   # overrides
#   python run.py --config gaussian_low -- -n 1 --no-html             # extra benchopt args after --
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from benchmark_utils.configs import CONFIGS, SPLITS
from benchmark_utils.problems import list_images

HERE = Path(__file__).resolve().parent

BY_TYPE_LEVEL = {
    (c["task"], c["noise_type"], c["noise_label"]): name for name, c in CONFIGS.items()
}


def resolve_config(args):
    if args.config:
        if args.config not in CONFIGS:
            sys.exit(f"Unknown --config '{args.config}'. Available: {list(CONFIGS)}")
        return args.config

    if not args.noise_type:
        sys.exit("Provide either --config or --noise-type (with --noise-level).")

    levels = [lvl for (t, nt, lvl) in BY_TYPE_LEVEL if t == args.task and nt == args.noise_type]
    level = args.noise_level or (levels[0] if len(levels) == 1 else None)
    if level is None:
        sys.exit(f"--noise-level required for '{args.noise_type}'. Choices: {sorted(levels)}")

    key = (args.task, args.noise_type, level)
    if key not in BY_TYPE_LEVEL:
        sys.exit(f"No config for task='{args.task}', noise-type='{args.noise_type}', "
                 f"noise-level='{level}'.")
    return BY_TYPE_LEVEL[key]


def as_list(values):
    """benchopt selector syntax for one value or a list of values."""
    fmt = lambda v: repr(v) if isinstance(v, str) else str(v)
    return fmt(values[0]) if len(values) == 1 else "[" + ",".join(map(fmt, values)) + "]"


def main():
    parser = argparse.ArgumentParser(description="Run the PnP dataset benchmark.")
    parser.add_argument("--task", choices=["deblur", "sr"], default="deblur")
    parser.add_argument("--noise-type", choices=sorted({nt for _, nt, _ in BY_TYPE_LEVEL}))
    parser.add_argument("--noise-level", help="e.g. low / high / standard")
    parser.add_argument("--config", help="select a config directly (overrides task/type/level)")
    parser.add_argument("--split", choices=list(SPLITS), default="test",
                        help="image set: test (CBSD68), val (BSD32_val), paper (CBSD10)")
    parser.add_argument("--noise-value", type=float,
                        help="override the noise level of the config (e.g. the Cauchy gamma)")
    parser.add_argument("--sf", type=int, help="super-resolution factor (sr configs only)")
    parser.add_argument("--kernel", type=int, nargs="+",
                        help="restrict to these kernel indices (default: all kernels of the task)")
    parser.add_argument("--image", nargs="+",
                        help="restrict to these image filenames of the split (default: all)")
    parser.add_argument("--timeout", default="2m",
                        help="per-run wall-clock cap passed to benchopt")
    parser.add_argument("--tag", help="extra label appended to the output name")
    parser.add_argument("--max-runs", default="100000",
                        help="cap on the number of benchopt evaluations per run")
    parser.add_argument("--dry-run", action="store_true", help="print the command and exit")
    parser.add_argument("benchopt_args", nargs="*",
                        help="extra args forwarded to benchopt (after --)")
    args = parser.parse_args()

    config = resolve_config(args)
    cfg = CONFIGS[config]

    images = args.image or list_images(args.split)
    if not images:
        sys.exit(f"No images found for split '{args.split}' (datasets/{SPLITS[args.split]}/). "
                 "Run datasets/prepare_datasets.py first.")
    kernels = args.kernel if args.kernel is not None else cfg["kernel_indices"]
    if args.sf is not None and cfg["task"] != "sr":
        sys.exit("--sf is only meaningful for super-resolution configs.")

    filters = [f"config={config}", f"split={args.split}",
               f"img_name={as_list(images)}", f"kernel_index={as_list(kernels)}"]
    suffix_parts = [config, args.split]
    if args.noise_value is not None:
        filters.append(f"noise_value={args.noise_value}")
        suffix_parts.append("nv" + f"{args.noise_value:g}".replace(".", "p"))
    if args.sf is not None:
        filters.append(f"sf={args.sf}")
        suffix_parts.append(f"x{args.sf}")
    if args.kernel is not None:
        suffix_parts.append("k" + "-".join(map(str, kernels)))
    if args.image is not None and len(images) == 1:
        suffix_parts.append(Path(images[0]).stem)
    dataset_spec = f"Restoration_Dataset[{','.join(filters)}]"

    if args.tag:
        suffix_parts.append(args.tag)
    timestamp = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%S")
    output_name = f"run_{'_'.join(suffix_parts)}_{timestamp}"

    cmd = [
        "benchopt", "run", str(HERE),
        "-d", dataset_spec,
        "--output", output_name,
        "--timeout", args.timeout,
        "--max-runs", args.max_runs,
    ] + args.benchopt_args

    print(f"[config = {config}, split = {args.split}: {len(images)} images x {len(kernels)} kernels]")
    print(f"[parquet = outputs/{output_name}.parquet]")
    print("Command:", " ".join(cmd))
    if args.dry_run:
        return

    # Expected runs, read by check_results.py.
    solver_selected = any(a == "-s" or a.startswith("--solver") for a in args.benchopt_args)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"{output_name}.expected.json").write_text(json.dumps(dict(
        config=config, split=args.split, images=images, kernels=kernels,
        solvers=None if solver_selected else cfg["solvers"],
    ), indent=1))

    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
