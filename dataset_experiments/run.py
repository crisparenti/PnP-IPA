# launcher for the dataset (CBSD10) benchmark.
# Select the noise type and level; this resolves the experiment "config"
# and calls `benchopt run` with an output whose name contains the noise
# type/level and the run timestamp
# (outputs/run_<config>_<YYYY-MM-DD_HHhMMmSS>.parquet, and the same name for the
# benchopt HTML report). Compatible solvers are selected automatically by each
# solver's skip() method, so Cauchy and Gaussian use their own sets.
# Reconstructed images are NOT saved on disk in the dataset benchmark.
#
# Examples:
#   python run.py --noise-type gaussian --noise-level high
#   python run.py --noise-type cauchy
#   python run.py --noise-type cauchy --kernel 5            # only the 6th Levin09 kernel
#   python run.py --noise-type cauchy --kernel 5 --image 0003.png   # one (image, kernel) cell
#   python run.py --config gaussian_low -- -n 1 --no-html   # extra benchopt args after --
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from benchmark_utils.configs import CONFIGS

HERE = Path(__file__).resolve().parent

# Build the (noise_type, noise_label) -> config lookup from the config table.
BY_TYPE_LEVEL = {
    (c["noise_type"], c["noise_label"]): name for name, c in CONFIGS.items()
}


def resolve_config(args):
    if args.config:
        if args.config not in CONFIGS:
            sys.exit(f"Unknown --config '{args.config}'. Available: {list(CONFIGS)}")
        return args.config

    if not args.noise_type:
        sys.exit("Provide either --config or --noise-type (with --noise-level).")


    levels = [lvl for (nt, lvl) in BY_TYPE_LEVEL if nt == args.noise_type]
    level = args.noise_level or (levels[0] if len(levels) == 1 else None)
    if level is None:
        sys.exit(f"--noise-level required for '{args.noise_type}'. Choices: {sorted(levels)}")

    key = (args.noise_type, level)
    if key not in BY_TYPE_LEVEL:
        sys.exit(f"No config for noise-type='{args.noise_type}', noise-level='{level}'.")
    return BY_TYPE_LEVEL[key]


def main():
    parser = argparse.ArgumentParser(description="Run the PnP deblurring benchmark.")
    parser.add_argument("--noise-type", choices=sorted({nt for nt, _ in BY_TYPE_LEVEL}))
    parser.add_argument("--noise-level", help="e.g. low / high / standard")
    parser.add_argument("--config", help="select a config directly (overrides type/level)")
    parser.add_argument("--kernel", type=int,
                        help="restrict to a single Levin09 kernel index (0-7); "
                             "skips the dataset's other kernels for this run only")
    parser.add_argument("--image",
                        help="restrict to a single CBSD10 image filename (e.g. 0003.png); "
                             "skips the dataset's other images for this run only")
    parser.add_argument("--dry-run", action="store_true", help="print the command and exit")
    parser.add_argument("benchopt_args", nargs="*",
                        help="extra args forwarded to benchopt (after --)")
    args = parser.parse_args()

    config = resolve_config(args)

    filters = [f"config={config}"]
    suffix_parts = [config]
    if args.kernel is not None:
        filters.append(f"kernel_index={args.kernel}")
        suffix_parts.append(f"k{args.kernel}")
    if args.image is not None:
        filters.append(f"img_name={args.image}")
        suffix_parts.append(Path(args.image).stem)
    dataset_spec = f"Deblurring_Dataset[{','.join(filters)}]"

   
    timestamp = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%S")
    output_name = f"run_{'_'.join(suffix_parts)}_{timestamp}"

    cmd = [
        "benchopt", "run", str(HERE),
        "-d", dataset_spec,
        "--output", output_name,
    ] + args.benchopt_args

    print(f"[config = {config}]")
    if args.kernel is not None or args.image is not None:
        print(f"[filter = {dataset_spec}]")
    print(f"[parquet = outputs/{output_name}.parquet]")
    print("Command:", " ".join(cmd))
    if args.dry_run:
        return

    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
