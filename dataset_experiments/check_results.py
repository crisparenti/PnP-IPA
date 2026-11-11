# Sanity check of benchopt result files of the dataset benchmark:
#   - completeness: every solver has a row for every (image, kernel) of the run;
#   - termination: every run reached its own stopping rule, not the timeout;
#   - drift (warning only): final PSNR more than DRIFT_DB below the best one;
#   - PnP-IPA safeguards.
# The expected runs are read from <output>.expected.json, written by run.py.
# Usage:
#   python check_results.py outputs/run_cauchy_test_<...>.parquet [more files]
#   python check_results.py outputs/<file>.parquet --images 0000.png --kernels 0 1 --solvers PnP-IPA
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from benchmark_utils.configs import get_config
from benchmark_utils.problems import list_images

CELL = ["p_dataset_img_name", "p_dataset_kernel_index"]
DRIFT_DB = 1.0   # final PSNR more than this below the peak PSNR of the run


def final_rows(df):
    """Last evaluated point of every (problem, solver) run."""
    keys = [c for c in df.columns if c.startswith("p_dataset_")] + ["solver_name"]
    df = df.copy()
    if "objective_psnr" in df:
        df["peak_psnr"] = df.groupby(keys, dropna=False)["objective_psnr"].transform("max")
    return df.loc[df.groupby(keys, dropna=False)["stop_val"].idxmax()]


def short(items, n=5):
    items = list(items)
    return f"{items[:n]}{' ...' if len(items) > n else ''}"


def check(df, images=None, kernels=None, solvers=None):
    ok = True
    last = final_rows(df)
    for (config, split), d in last.groupby(["p_dataset_config", "p_dataset_split"]):
        cfg = get_config(config)
        imgs = images or list_images(split)
        kers = kernels or cfg["kernel_indices"]
        expected = {(i, int(k)) for i in imgs for k in kers}
        print(f"== config={config} split={split}: {len(imgs)} images x {len(kers)} kernels")

        # Expected solvers (variants with overrides count for their base solver).
        base_names = d["solver_name"].str.replace(r"\[.*\]$", "", regex=True)
        if solvers is not None:
            for name in sorted(set(solvers) - set(base_names)):
                print(f"  [MISSING] no row at all for solver {name}")
                ok = False

        for name, ds in d.groupby("solver_name"):
            found = set(zip(ds[CELL[0]], ds[CELL[1]].astype(int)))
            missing = sorted(expected - found)
            line = f"  {name}: {len(found & expected)}/{len(expected)} problems"
            if missing:
                ok = False
                line += f"  [MISSING {len(missing)}: {short(missing)}]"
            # Termination by the solver's own rule (or the stationarity test).
            if "objective_converged" in ds:
                done = ds["objective_converged"] == 1
                if "objective_stationary" in ds:
                    done |= ds["objective_stationary"] == 1
                not_done = ds[~done]
                if len(not_done):
                    ok = False
                    cells = zip(not_done[CELL[0]], not_done[CELL[1]].astype(int))
                    line += f"  [NOT CONVERGED {len(not_done)}: {short(cells)}]"
            # Drift: reported as a warning, it does not make the check fail.
            if "peak_psnr" in ds:
                drift = ds[ds["peak_psnr"] - ds["objective_psnr"] > DRIFT_DB]
                if len(drift):
                    cells = zip(drift[CELL[0]], drift[CELL[1]].astype(int),
                                (drift["peak_psnr"] - drift["objective_psnr"]).round(1))
                    line += f"  [warning: DRIFT > {DRIFT_DB:g} dB in {len(drift)}: {short(cells)}]"
            print(line)

        # PnP-IPA safeguards.
        ipa = d[base_names == "PnP-IPA"]
        if len(ipa) and "objective_inner_cap_hits" in ipa:
            print(f"  PnP-IPA safeguards: inner cap reached in "
                  f"{int((ipa['objective_inner_cap_hits'] > 0).sum())} runs "
                  f"(total {int(ipa['objective_inner_cap_hits'].sum())} iterations), "
                  f"line-search cap in {int((ipa['objective_ls_cap_hits'] > 0).sum())} runs, "
                  f"stationarity test triggered in {int(ipa['objective_stationary'].sum())} runs, "
                  f"min r/||x|| = {ipa['objective_min_r_rel'].min():.2e}, "
                  f"max d_C = {ipa['objective_max_dist_C'].max():.2e}")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Check benchopt result files.")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--images", nargs="+", help="images expected (default: whole split)")
    parser.add_argument("--kernels", nargs="+", type=int, help="kernels expected (default: all)")
    parser.add_argument("--solvers", nargs="+",
                        help="solvers expected (default: those found in the results)")
    args = parser.parse_args()

    ok = True
    for f in args.files:
        print(f"\n### {f}")
        manifest = Path(f).with_suffix(".expected.json")
        exp = json.loads(manifest.read_text()) if manifest.exists() else {}
        ok &= check(pd.read_parquet(f),
                    images=args.images or exp.get("images"),
                    kernels=args.kernels or exp.get("kernels"),
                    solvers=args.solvers or exp.get("solvers"))
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
