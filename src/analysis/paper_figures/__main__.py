"""Statistics and Supplementary Tables of the paper from the learning-curve caches and intermediate results.

Steps (run in this order by ``all``):
  curves       learning curves, per-disease gains and cohort-size reductions   (Tables S9-S18 inputs)
  aulc         disease-paired AULC tests vs each pipeline baseline
  baselines    seven-baseline comparison (incl. age/sex stratified) and reduction vs each baseline
  realtime     real-time enrollment statistics (Results, Figure 6B)
  tables       Supplementary Tables S9-S18 workbook
  sensitivity  smoothed-curve and mixed-model sensitivity analyses (not in ``all``)

Examples:
  python -m paper_figures all
  python -m paper_figures curves --settings diagnosis
"""
import argparse
import os
import runpy
import time

from .paths import OUT, SETTINGS

PIPELINE = ["curves", "aulc", "baselines", "realtime", "tables"]


def step_curves(args):
    from .regenerate import regenerate
    for s in args.settings:
        print(f"--- {s}")
        regenerate(s)


def step_aulc(args):
    from .aulc_tests import run
    run(args.settings)


def step_baselines(args):
    from .baseline_comparison import run
    run()


def step_realtime(args):
    from .online_al import run
    run()


def step_tables(args):
    from .supplementary_tables import run
    run()


def step_sensitivity(args):
    runpy.run_module("paper_figures.sensitivity_smoothing", run_name="__main__")
    runpy.run_module("paper_figures.sensitivity_mixed_model", run_name="__main__")


STEPS = {name: globals()[f"step_{name}"] for name in PIPELINE + ["sensitivity"]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m paper_figures", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["all"] + list(STEPS), help="step to run")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS),
                    help="task settings for the curves/aulc steps (default: all five)")
    args = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    for name in PIPELINE if args.step == "all" else [args.step]:
        t0 = time.time()
        print(f"\n========== {name}")
        STEPS[name](args)
        print(f"========== {name} done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
