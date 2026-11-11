# Launcher for the benchmark.
# Select the noise type and level (or the config); this calls `benchopt run` with
# the output outputs/run_<config>_<...>_<timestamp>.parquet.
#
# Examples:
#   python run.py --noise-type gaussian --noise-level high
#   python run.py --noise-type cauchy
#   python run.py --config sr_low --sf 3                    # super-resolution x3
#   python run.py --config cauchy --noise-value 0.005       # other Cauchy gamma
#   python run.py --config gaussian_low -- -n 1 --no-html   # extra benchopt args after --
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from benchmark_utils.configs import CONFIGS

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


def main():
    parser = argparse.ArgumentParser(description="Run the PnP restoration benchmark.")
    parser.add_argument("--task", choices=["deblur", "sr"], default="deblur")
    parser.add_argument("--noise-type", choices=sorted({nt for _, nt, _ in BY_TYPE_LEVEL}))
    parser.add_argument("--noise-level", help="e.g. low / high / standard")
    parser.add_argument("--config", help="select a config directly (overrides type/level)")
    parser.add_argument("--noise-value", type=float,
                        help="override the noise level of the config (e.g. the Cauchy gamma)")
    parser.add_argument("--sf", type=int, help="super-resolution factor (sr configs only)")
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

    filters = [f"config={config}"]
    suffix_parts = [config]
    if args.noise_value is not None:
        filters.append(f"noise_value={args.noise_value}")
        suffix_parts.append("nv" + f"{args.noise_value:g}".replace(".", "p"))
    if args.sf is not None:
        if CONFIGS[config]["task"] != "sr":
            sys.exit("--sf is only meaningful for super-resolution configs.")
        filters.append(f"sf={args.sf}")
        suffix_parts.append(f"x{args.sf}")

    if args.tag:
        suffix_parts.append(args.tag)

    timestamp = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%S")
    output_name = f"run_{'_'.join(suffix_parts)}_{timestamp}"

    cmd = [
        "benchopt", "run", str(HERE),
        "-d", f"Restoration_Dataset[{','.join(filters)}]",
        "--output", output_name,
        "--timeout", args.timeout,
        "--max-runs", args.max_runs,
    ] + args.benchopt_args

    print(f"[config = {config}]  reconstructions -> reconstructions/{config}/")
    print(f"[parquet = outputs/{output_name}.parquet]")
    print("Command:", " ".join(cmd))
    if args.dry_run:
        return

    (HERE / "reconstructions" / config).mkdir(parents=True, exist_ok=True)
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
