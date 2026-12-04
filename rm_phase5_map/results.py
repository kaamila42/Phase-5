"""Steps 3 and 4 and Stage 1 (K1-K5) for one run.

step 3   z1 = beta2 - beta1, z2 = beta3 - beta1 (start pictures)
         z3 = beta4 - beta1, z4 = beta5 - beta1 (pictures at s)
         every z inside one picture (beta1 from the same picture) and wrapped.
step 4   sigma_beta = std of z over the pictures at s, Tag 2 and Tag 3, the larger,
                      never below sqrt(2)/alpha (N3-N5); R = sigma_beta^2
         sigma_r    = 5 % of the reading (N6, no correction)
         sigma_s    = rms of (tape - odometry) over the taped runs (N7: three of them)
K2       D_r = r + dx      K3  s_o from the odometry      K4, K5  the start and s readings z
"""
from __future__ import annotations

import math
from pathlib import Path

from . import measure
from .trial_log import list_runs, read_json, write_json


def _stats(values) -> dict:
    mean, std, n = measure.mean_std(values)
    return {"mean_rad": mean, "std_rad": std, "n": n,
            "mean_deg": math.degrees(mean) if n else None, "std_deg": math.degrees(std) if n else None}


def summarise(start_rows, half_rows, tof_readings, s_o, alpha_px, params,
              status: str = "OK", reason=None) -> dict:
    col = lambda rows, i: [row[i] for row in rows]
    r, r_std, r_n = measure.mean_std(tof_readings)
    dx = params.run.dx_m
    return {
        "status": status, "reason": reason, "alpha_px": alpha_px,
        "step1_start": {"beta1": _stats(col(start_rows, 2)), "beta2": _stats(col(start_rows, 3)),
                        "beta3": _stats(col(start_rows, 4))},
        "step2_at_s": {"s_target_m": (r + dx) / 2.0 if r_n else None, "s_o_m": s_o,
                       "beta1": _stats(col(half_rows, 2)), "beta4": _stats(col(half_rows, 3)),
                       "beta5": _stats(col(half_rows, 4))},
        "step3": {"z1": _stats(col(start_rows, 5)), "z2": _stats(col(start_rows, 6)),
                  "z3": _stats(col(half_rows, 5)), "z4": _stats(col(half_rows, 6))},
        "step4": {"sigma_beta": measure.sigma_beta(col(half_rows, 5), col(half_rows, 6), alpha_px)
                  if len(half_rows) > 1 and alpha_px else None,
                  "sigma_r_m": 0.05 * r if r_n else None},
        "stage1": {
            "K1": "origin = camera at the start; +x through Tag 1; +y left; "
                  "Tag 1 (D, 0), Tag 2 (D, y2), Tag 3 (D, y3)",
            "K2": {"r_m": r if r_n else None, "r_std_m": r_std if r_n else None, "n": r_n, "dx_m": dx,
                   "D_r_m": r + dx if r_n else None},
            "K3": {"s_o_m": s_o},
            "K4": {"start_readings_tag2": len(start_rows), "start_readings_tag3": len(start_rows)},
            "K5": {"s_readings_tag2": len(half_rows), "s_readings_tag3": len(half_rows)}},
        "tof_readings_m": list(tof_readings),
    }


def store_travel(run_dir: Path, tape_m: float):
    """Tape of the distance the run actually travelled (step 4, sigma_s)."""
    s = read_json(run_dir / "summary.json")
    s["tape_travel_m"] = float(tape_m)
    write_json(run_dir / "summary.json", s)


CALIBRATION_DIR = "calibration"      # results/calibration/<run>: the calibration runs (never trials)


def calibration_runs(results_dir: Path):
    return list_runs(Path(results_dir).expanduser() / CALIBRATION_DIR)


def trial_runs(results_dir: Path):
    """The trials: runs directly in results/ (results/calibration is not a run itself)."""
    return list_runs(results_dir)


def sigma_rel_calibration(results_dir: Path):
    """N3-N5 from the calibration runs: the largest sigma_rel of their 200 pictures at s (each
    already floored at sqrt(2)/alpha).  None if there is no calibration run."""
    values = [read_json(d / "summary.json").get("step4", {}).get("sigma_beta") for d in calibration_runs(results_dir)]
    values = [v["sigma_beta_rad"] for v in values if v]
    return max(values) if values else None


def sigma_s(results_dir: Path):
    """N7 from the calibration runs' taped travels (taped trials are not used)."""
    drives = []
    for d in calibration_runs(results_dir):
        s = read_json(d / "summary.json")
        s_o, tape = s.get("step2_at_s", {}).get("s_o_m"), s.get("tape_travel_m")
        if s_o is not None and tape is not None:
            drives.append({"run": d.name, "s_o_m": s_o, "tape_m": tape, "difference_m": tape - s_o})
    if not drives:
        return None
    return {"drives": drives, "n": len(drives),
            "sigma_s_m": measure.rms([x["difference_m"] for x in drives])}


def print_summary(label: str, s: dict):
    def b(x):
        return f"{x['mean_deg']:+.3f} deg (std {x['std_deg']:.3f}, n {x['n']})" if x["n"] else "-"

    def z(x):
        return f"{x['mean_rad']:+.6f} rad (std {x['std_rad']:.6f})" if x["n"] else "-"

    print(f"\n=== {label}: {s['status']}" + (f" ({s['reason']})" if s.get("reason") else "") + " ===")
    s1, s2, s3, k2 = s["step1_start"], s["step2_at_s"], s["step3"], s["stage1"]["K2"]
    print("Step 1, start:")
    for k in ("beta1", "beta2", "beta3"):
        print(f"   {k} = {b(s1[k])}")
    if k2["n"]:
        print(f"   ToF r = {k2['r_m']:.3f} m (n {k2['n']}) -> D_r = r + dx = {k2['D_r_m']:.3f} m")
    print("Step 2, at s:" + (f" s_o = {s2['s_o_m']:.3f} m by odometry (target D_r/2 = {s2['s_target_m']:.3f} m)"
                             if s2["s_o_m"] is not None and s2.get("s_target_m") else ""))
    for k in ("beta1", "beta4", "beta5"):
        print(f"   {k} = {b(s2[k])}")
    print("Step 3:")
    for k, f in (("z1", "beta2 - beta1"), ("z2", "beta3 - beta1"), ("z3", "beta4 - beta1"),
                 ("z4", "beta5 - beta1")):
        print(f"   {k} = {f} = {z(s3[k])}")
    st4 = s["step4"]
    print("Step 4:")
    sb = st4["sigma_beta"]
    if sb:
        print(f"   sigma_beta = {sb['sigma_beta_rad']:.6f} rad"
              + (" (floor sqrt(2)/alpha used)" if sb["floor_used"] else "")
              + f", R = {sb['R_rad2']:.8f}")
    if st4["sigma_r_m"] is not None:
        print(f"   sigma_r = 5 % of r = {st4['sigma_r_m']:.3f} m")


def stage2(run_dir: Path, params, sigma_s_m: float, sigma_rel_rad=None) -> dict:
    """Stage 2 (K6-K10) for one run; writes stage2.json in the run folder.  sigma_s_m and
    sigma_rel_rad come from the calibration runs; sigma_r = 5 % of this run's reading."""
    from .estimator import initialise
    from .trial_log import read_csv
    s = read_json(run_dir / "summary.json")
    first = read_csv(run_dir / "halfway.csv")[0]
    r = s["stage1"]["K2"]["r_m"]
    D_r = r + params.run.dx_m                                    # K2, with the current dx
    sigma_r = 0.05 * r                                           # N6, no correction
    sigma_rel = sigma_rel_rad or s["step4"]["sigma_beta"]["sigma_beta_rad"]     # N3-N5
    init = initialise(D_r, s["step2_at_s"]["s_o_m"], first["z3_rad"], first["z4_rad"],
                      sigma_r, sigma_s_m, sigma_rel)
    x, P = init["x"], init["P"]
    out = {"run": run_dir.name,
           "K6": {"sigma_rel_rad": sigma_rel, "R_rad2": init["R"]},
           "K7": {"D_m": x[0], "sigma_r_m": sigma_r, "var_m2": P[0, 0]},
           "K8": {"s_m": x[1], "sigma_s_m": sigma_s_m, "var_m2": P[1, 1]},
           "K9": {"first_halfway_picture": int(first["picture"]), "z_tag2_rad": first["z3_rad"],
                  "z_tag3_rad": first["z4_rad"], "y2_m": x[2], "y3_m": x[3], "var_m2": P[2, 2]},
           "K10": {"P": P.tolist()},
           "x": {"D": x[0], "s": x[1], "y2": x[2], "y3": x[3]}}
    write_json(run_dir / "stage2.json", out)
    return out


def print_stage2(o: dict):
    P = o["K10"]["P"]
    print(f"\n=== {o['run']}: Stage 2 ===")
    print(f"   K6  R = {o['K6']['sigma_rel_rad']:.6f}^2 = {o['K6']['R_rad2']:.8f} rad^2")
    print(f"   K7  D = {o['K7']['D_m']:.3f} m, variance {o['K7']['sigma_r_m']:.3f}^2 = {o['K7']['var_m2']:.6f}")
    print(f"   K8  s = {o['K8']['s_m']:.3f} m, variance {o['K8']['sigma_s_m']:.3f}^2 = {o['K8']['var_m2']:.6f}")
    k9 = o["K9"]
    print(f"   K9  first halfway picture: z = {k9['z_tag2_rad']:+.6f} (Tag 2), {k9['z_tag3_rad']:+.6f} (Tag 3)")
    print(f"       y2 = (D - s) tan z = {k9['y2_m']:+.3f} m, y3 = {k9['y3_m']:+.3f} m, variance 0.300^2 = 0.090")
    print(f"   K10 P = diag({P[0][0]:.6f}, {P[1][1]:.6f}, {P[2][2]:.3f}, {P[3][3]:.3f})")


UPDATE_HEADER = ["k", "pass", "place", "tag", "z_rad", "h_rad", "e_rad", "S_rad2", "d2", "accepted",
                 "D_m", "s_m", "y2_m", "y3_m", "sigma_D_m", "sigma_s_m", "sigma_y2_m", "sigma_y3_m"]


def stage5(run_dir: Path, params, sigma_s_m: float, sigma_rel_rad=None) -> dict:
    """Stages 2-5 for one run.  The readings go in passes, as in the brief's worked example:
    start Tag 2, start Tag 3, halfway Tag 2, halfway Tag 3 from picture k, then picture k + 1.
    Writes stage2.json, updates.csv (K24 record of every reading), estimate.json and map.png."""
    import numpy as np
    from .estimator import plot_map, run_filter, stage5 as finish
    from .trial_log import read_csv, write_csv
    init2 = stage2(run_dir, params, sigma_s_m, sigma_rel_rad)
    start, half = read_csv(run_dir / "start.csv"), read_csv(run_dir / "halfway.csv")
    passes = min(len(start), len(half))
    readings, labels = [], []
    for k in range(passes):
        for z, tag, place in ((start[k]["z1_rad"], 2, "start"), (start[k]["z2_rad"], 3, "start"),
                              (half[k]["z3_rad"], 2, "halfway"), (half[k]["z4_rad"], 3, "halfway")):
            readings.append((z, tag, place))
            labels.append(k + 1)
    x0 = np.array([init2["x"][k] for k in ("D", "s", "y2", "y3")])
    P0 = np.array(init2["K10"]["P"])
    x, P, records = run_filter(x0, P0, init2["K6"]["R_rad2"], readings)
    write_csv(run_dir / "updates.csv", UPDATE_HEADER, [
        (i + 1, labels[i], r["place"], r["tag"], r["z"], r["h"], r["e"], r["S"], r["d2"], int(r["accepted"]),
         *r["x"], *r["sigma"]) for i, r in enumerate(records)])
    out = finish(x, P, init2["K7"]["D_m"], init2["K8"]["s_m"], records)
    out.update(run=run_dir.name, passes=passes, R_rad2=init2["K6"]["R_rad2"],
               start={"D": init2["K7"]["D_m"], "s": init2["K8"]["s_m"], "y2": init2["K9"]["y2_m"],
                      "y3": init2["K9"]["y3_m"]})
    write_json(run_dir / "estimate.json", out)
    plot_map(out, run_dir / "map.png", title=f"{run_dir.name}: tag positions with 95 % ellipses")
    return out


def print_stage5(o: dict):
    x, sg, d, k27, k28 = o["x"], o["sigma"], o["K25_K26"], o["K27"], o["K28"]
    print(f"\n=== {o['run']}: Stages 3-5 ({o['passes']} passes, {k28['readings']} readings) ===")
    print(f"   D  = {x['D']:.3f} ± {sg['D']:.3f} m     s  = {x['s']:.3f} ± {sg['s']:.3f} m")
    print(f"   y2 = {x['y2']:+.3f} ± {sg['y2']:.3f} m    y3 = {x['y3']:+.3f} ± {sg['y3']:.3f} m")
    print(f"   K25/K26  d12 = {d['d12']:.3f} ± {d['sigma12']:.3f} m   d13 = {d['d13']:.3f} ± {d['sigma13']:.3f} m"
          f"   d23 = {d['d23']:.3f} ± {d['sigma23']:.3f} m")
    print(f"   K27      D - D_r = {k27['D_minus_D_r']:+.3f} m   s - s_o = {k27['s_minus_s_o']:+.3f} m")
    md2 = k28["mean_d2_accepted"]
    print(f"   K28      mean d^2 = {md2:.3f} over {k28['accepted']} accepted; {k28['rejected']} rejected"
          if md2 is not None else f"   K28      all {k28['rejected']} readings rejected")
    chk = o["K24_checks"]
    if chk["P_grew"] or chk["P_not_symmetric"]:
        print(f"   K24      WARNING: {chk}")
    print("   K29      map.png")


SCORE_HEADER = ["trial", "r_m", "s_o_m", "D_m", "s_m", "y2_m", "y3_m",
                "d12_est_m", "d12_sigma_m", "d12_tape_m", "d12_error_m",
                "d13_est_m", "d13_sigma_m", "d13_tape_m", "d13_error_m",
                "d23_est_m", "d23_sigma_m", "d23_tape_m", "d23_error_m"]


def score(results_dir: Path, tape: dict) -> dict:
    """Experimental evaluation (after K30): estimated minus tape-measured pairwise distances for
    every finished trial; per pair the mean absolute error, the range and the signed mean error.
    The tape distances are used here only, never by the estimator."""
    from .trial_log import write_csv
    rows = []
    for d in trial_runs(results_dir):
        e, s = read_json(d / "estimate.json"), read_json(d / "summary.json")
        if not e or s.get("status") != "OK":
            continue
        row = {"trial": d.name, "r_m": s["stage1"]["K2"]["r_m"], "s_o_m": s["step2_at_s"]["s_o_m"],
               "D_m": e["x"]["D"], "s_m": e["x"]["s"], "y2_m": e["x"]["y2"], "y3_m": e["x"]["y3"]}
        for k in ("d12", "d13", "d23"):
            est = e["K25_K26"][k]
            row.update({f"{k}_est_m": est, f"{k}_sigma_m": e["K25_K26"]["sigma" + k[1:]],
                        f"{k}_tape_m": tape[k], f"{k}_error_m": est - tape[k]})
        rows.append(row)
    pairs = {}
    for k in ("d12", "d13", "d23"):
        errors = [r[f"{k}_error_m"] for r in rows]
        if errors:
            pairs[k] = {"tape_m": tape[k], "mean_abs_error_m": sum(abs(x) for x in errors) / len(errors),
                        "min_error_m": min(errors), "max_error_m": max(errors),
                        "mean_error_m": sum(errors) / len(errors),
                        "same_sign": all(x > 0 for x in errors) or all(x < 0 for x in errors)}
    out = {"tape_m": tape, "trials": rows, "pairs": pairs}
    write_json(Path(results_dir).expanduser() / "score.json", out)
    write_csv(Path(results_dir).expanduser() / "score.csv", SCORE_HEADER, [[r[h] for h in SCORE_HEADER] for r in rows])
    return out


def print_score(o: dict):
    print("\ntrial  r      s_o    D      s      y2      y3      d12 est-tape   d13 est-tape   d23 est-tape")
    for r in o["trials"]:
        print(f"{r['trial']:<5}  {r['r_m']:.3f}  {r['s_o_m']:.3f}  {r['D_m']:.3f}  {r['s_m']:.3f}  "
              f"{r['y2_m']:+.3f}  {r['y3_m']:+.3f}  {r['d12_est_m']:.3f} {r['d12_error_m']:+.3f}    "
              f"{r['d13_est_m']:.3f} {r['d13_error_m']:+.3f}    {r['d23_est_m']:.3f} {r['d23_error_m']:+.3f}")
    print("\npair  tape    mean |error|   range of errors      mean error (signed)")
    for k, p in o["pairs"].items():
        print(f"{k}   {p['tape_m']:.3f}   {p['mean_abs_error_m']:.3f}          {p['min_error_m']:+.3f} to "
              f"{p['max_error_m']:+.3f}     {p['mean_error_m']:+.3f}"
              + ("   all the same sign: a scale error, not noise" if p["same_sign"] else ""))
