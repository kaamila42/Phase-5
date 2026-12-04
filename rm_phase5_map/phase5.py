"""Phase 5 command line.

    phase5 run t1              one run: step 1 at the start, drive s by odometry, step 2 at s,
                               then steps 3, 4 and Stage 1 printed and saved in results/t1/
                               (with every picture used: start/NNN.jpg, halfway/NNN.jpg)
    phase5 travel t1 0.985     the taped distance run t1 really travelled (step 4: sigma_s)
    phase5 stage2              Stage 2 (K6-K10) for every finished run -> results/<run>/stage2.json
    phase5 stage5              Stages 2-5 (K6-K29) for every finished run -> stage2.json,
                               updates.csv, estimate.json, map.png in results/<run>/
    phase5 score 0.740 0.860 1.600   tape-measured d12 d13 d23 (m): errors of every trial
                               -> results/score.json, results/score.csv (never used by the filter)
"""
from __future__ import annotations

import argparse
import sys

from .params import load_params
from .results import (print_score, print_stage2, print_stage5, print_summary, score, sigma_rel_calibration,
                      sigma_s, stage2, stage5, store_travel, summarise, trial_runs)
from .trial_log import (HALF_HEADER, START_HEADER, list_runs, new_run_dir, read_json, run_dir,
                        write_csv, write_json)


def _print_sigma_s(results_dir):
    s = sigma_s(results_dir)
    if s:
        for x in s["drives"]:
            print(f"   {x['run']}: odometry {x['s_o_m']:.3f} m, tape {x['tape_m']:.3f} m, "
                  f"difference {x['difference_m']:+.3f} m")
        print(f"   sigma_s = rms of {s['n']} difference(s) = {s['sigma_s_m']:.3f} m")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="phase5", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", help="parameter file (default config/phase5_params.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("label")
    r.add_argument("--no-view", action="store_true", help="no camera window")
    t = sub.add_parser("travel")
    t.add_argument("label")
    t.add_argument("metres", type=float)
    sub.add_parser("stage2")
    sub.add_parser("stage5")
    sc = sub.add_parser("score")
    for k in ("d12", "d13", "d23"):
        sc.add_argument(k, type=float, help=f"tape-measured {k}, m")
    args = ap.parse_args(argv)
    params = load_params(args.params)

    if args.cmd == "run":
        d = new_run_dir(params.results_dir, args.label)
        from .live import run_live                       # needs ROS
        data = run_live(params, args.label, d, show_view=not args.no_view)
        write_csv(d / "start.csv", START_HEADER, data["start_rows"])
        write_csv(d / "halfway.csv", HALF_HEADER, data["half_rows"])
        summary = summarise(data["start_rows"], data["half_rows"], data["tof_readings"], data["s_o"],
                            data["alpha_px"], params, data["status"], data["reason"])
        write_json(d / "summary.json", summary)
        print_summary(args.label, summary)
        _print_sigma_s(params.results_dir)
        s = sigma_s(params.results_dir)
        if summary["status"] == "OK" and s:                 # Stages 2-5 straight away
            print_stage5(stage5(d, params, s["sigma_s_m"], sigma_rel_calibration(params.results_dir)))
        print(f"files in {d}")
        return 0 if summary["status"] == "OK" else 3

    if args.cmd == "score":
        print_score(score(params.results_dir, {"d12": args.d12, "d13": args.d13, "d23": args.d23}))
        return 0

    if args.cmd in ("stage2", "stage5"):
        s = sigma_s(params.results_dir)
        if not s:
            print("no calibration run with a taped travel in results/calibration: sigma_s is needed")
            return 2
        rel = sigma_rel_calibration(params.results_dir)
        print(f"calibration runs: sigma_s = {s['sigma_s_m']:.3f} m (rms of {s['n']} taped drives), "
              f"sigma_rel = {rel:.6f} rad; dx = {params.run.dx_m:.3f} m; sigma_r = 5 % of each reading")
        for d in trial_runs(params.results_dir):
            if read_json(d / "summary.json").get("status") == "OK":
                if args.cmd == "stage2":
                    print_stage2(stage2(d, params, s["sigma_s_m"], rel))
                else:
                    print_stage5(stage5(d, params, s["sigma_s_m"], rel))
        return 0

    store_travel(run_dir(params.results_dir, args.label), args.metres)
    print("Step 4:")
    _print_sigma_s(params.results_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
