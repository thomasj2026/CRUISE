import argparse
import csv
import os
from collections import defaultdict

import numpy as np


def load(path):
    if not os.path.exists(path):
        return {}
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows:
        return {}
    cols = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            cols[k] = np.array([float(v) if v not in ("", "None") else np.nan for v in vals])
        except ValueError:
            cols[k] = np.array(vals, dtype=object)
    return cols


def smooth(x, n):
    if n <= 1 or len(x) < n:
        return x
    return np.convolve(x, np.ones(n) / n, mode="same")


RANGE_LIMIT = 25.0
LOST_ERROR = 5.0
BINS = [0, 10, 15, 20, 25, 30, 60]


def loss_breakdown(p):
    """Share of ticks per reason (see the module docstring), or {} for older logs."""
    if "lead_range" not in p:
        return {}
    n = len(p["t"])
    alive = p["lead_alive"] == 1
    tracked = (p["target_is_lead"] == 1) & (p["kf_time_since_update"] <= 0.5)
    tid = p["target_id"]
    has_target = ~np.isnan(tid) if tid.dtype != object else np.array([str(v) not in ("", "nan") for v in tid])
    wrong = ~tracked & has_target & (p["target_is_lead"] != 1)
    far = ~tracked & ~wrong & alive & ((p["lead_range"] > RANGE_LIMIT) | (p["lead_in_fov"] == 0))
    occl = ~tracked & ~wrong & ~far & alive & ((np.nan_to_num(p["lead_occluder"]) != 0) | (p["lead_points"] < 5))
    missed = ~tracked & ~wrong & ~far & ~occl & alive
    return {"loss_tracked": tracked.sum() / n, "loss_wrong": wrong.sum() / n, "loss_range": far.sum() / n,
            "loss_occluded": occl.sum() / n, "loss_missed": missed.sum() / n,
            "lead_range_mean": float(np.nanmean(p["lead_range"][alive])) if alive.any() else np.nan}


def metrics(run_dir):
    p, s = load(os.path.join(run_dir, "perception.csv")), load(os.path.join(run_dir, "safety.csv"))
    out = {}
    if p:
        n = len(p["t"])
        lead = p["target_is_lead"] == 1
        fresh = lead & (p["kf_time_since_update"] <= 0.5)
        out["availability"] = fresh.sum() / max(n, 1)
        ok = lead & ~np.isnan(p["kf_err_x"])
        e2 = p["kf_err_x"][ok] ** 2 + p["kf_err_y"][ok] ** 2
        v2 = p["kf_err_vx"][ok] ** 2 + p["kf_err_vy"][ok] ** 2
        out["rmse_pos"] = float(np.sqrt(np.mean(e2))) if ok.any() else np.nan
        out["rmse_vel"] = float(np.sqrt(np.nanmean(v2))) if ok.any() else np.nan
        tr = p["kf_trace_pos"][ok]
        out["trace_mean"] = float(np.mean(tr)) if ok.any() else np.nan
        out["trace_med"] = float(np.median(tr)) if ok.any() else np.nan
        out["trace_p90"] = float(np.percentile(tr, 90)) if ok.any() else np.nan
        out["nees_pos"] = float(np.nanmean(p["kf_nees_pos"][ok])) if ok.any() else np.nan
        out["range"] = float(np.nanmean(p["gt_range"][ok])) if ok.any() else np.nan
        out["_lead_ticks"] = int(ok.sum())
        out.update(loss_breakdown(p))
        if "lead_range" in p:
            alive = p["lead_alive"] == 1
            err = np.full(n, LOST_ERROR)
            err[ok] = np.minimum(np.sqrt(e2), LOST_ERROR)
            tracked = ok & fresh
            out["acc_1m"] = float(np.sum(tracked & alive & (err <= 1.0)) / max(alive.sum(), 1))
            out["rmse_all"] = float(np.sqrt(np.mean(err[alive] ** 2))) if alive.any() else np.nan
            out["_bins"] = (p["lead_range"][ok], e2, tr)
    if s:
        t, v = s["t"], s["ego_speed"]
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
        out["duration"] = len(t) * dt
        out["collisions"] = int(np.nansum(s["collisions"]))
        out["red_runs"] = int(np.nansum(s.get("ego_ran_red", np.zeros(1))))
        em = s["emergency"] == 1
        out["emergencies"] = int(np.sum(em[1:] & ~em[:-1]) + em[0]) if len(em) else 0
        ttc = s["gt_lead_ttc"]
        out["min_ttc"] = float(np.nanmin(ttc)) if np.any(~np.isnan(ttc)) else np.nan
        out["ttc_lt2"] = int(np.sum(ttc < 2.0))
        out["distance"] = float(np.nansum(v) * dt)
        out["mean_speed_kmh"] = float(np.nanmean(v) * 3.6)
        k = max(1, int(round(0.25 / dt)))
        a = np.gradient(smooth(v, k), dt)
        j = np.gradient(smooth(a, k), dt)
        out["rms_accel"] = float(np.sqrt(np.nanmean(a ** 2)))
        out["rms_jerk"] = float(np.sqrt(np.nanmean(j ** 2)))
        if "ctrl_mode" in s and s["ctrl_mode"].dtype == object:
            out["ctrl_active_share"] = float(np.mean(s["ctrl_mode"] == "active"))
    return out


ROWS = [("availability", "availability", "{:.1%}"), ("rmse_pos", "RMSE pos (m)", "{:.3f}"),
        ("rmse_vel", "RMSE vel (m/s)", "{:.3f}"), ("trace_mean", "trace(P) mean (m2)", "{:.3f}"),
        ("trace_med", "trace(P) median (m2)", "{:.3f}"), ("trace_p90", "trace(P) p90 (m2)", "{:.3f}"), ("nees_pos", "NEES pos (ideal 2)", "{:.2f}"),
        ("range", "range to lead (m)", "{:.1f}"), ("collisions", "collisions", "{:.0f}"),
        ("red_runs", "red lights run", "{:.0f}"), ("emergencies", "emergency brakes", "{:.0f}"),
        ("min_ttc", "min TTC (s)", "{:.2f}"), ("ttc_lt2", "ticks TTC < 2 s", "{:.0f}"),
        ("distance", "distance (m)", "{:.0f}"), ("mean_speed_kmh", "mean speed (km/h)", "{:.1f}"),
        ("rms_accel", "RMS accel (m/s2)", "{:.2f}"), ("rms_jerk", "RMS jerk (m/s3)", "{:.2f}"),
        ("ctrl_active_share", "controller active", "{:.1%}"),
        ("acc_1m", "acc < 1 m (all ticks)", "{:.1%}"), ("rmse_all", "RMSE all ticks (m)", "{:.2f}"),
        ("lead_range_mean", "true range to lead (m)", "{:.1f}"),
        ("loss_tracked", "  lead tracked", "{:.1%}"), ("loss_wrong", "  wrong target", "{:.1%}"),
        ("loss_range", "  lost: out of range", "{:.1%}"), ("loss_occluded", "  lost: occluded", "{:.1%}"),
        ("loss_missed", "  lost: missed", "{:.1%}")]
SUMS = {"collisions", "red_runs", "emergencies", "ttc_lt2", "distance"}
MINS = {"min_ttc"}


def pool(ms):
    out = {}
    for key, _, _ in ROWS:
        vals = np.array([m[key] for m in ms if key in m], dtype=float)
        if not len(vals):
            continue
        out[key] = (np.nansum(vals) if key in SUMS else np.nanmin(vals) if key in MINS
                    else np.nanmean(vals))
    return out


def main():
    global RANGE_LIMIT, LOST_ERROR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="LABEL=RUN_DIR")
    ap.add_argument("--per-run", action="store_true")
    ap.add_argument("--range-limit", type=float, default=RANGE_LIMIT,
                    help="m, lead beyond this counts as 'out of range' (default %(default)s)")
    ap.add_argument("--lost-error", type=float, default=LOST_ERROR,
                    help="m, error charged for a tick without a lead track (default %(default)s)")
    ap.add_argument("--bins", action="store_true", help="accuracy per true-range bin")
    ap.add_argument("--stats", action="store_true", help="per-seed median [IQR], wins and sign test")
    args = ap.parse_args()
    RANGE_LIMIT, LOST_ERROR = args.range_limit, args.lost_error
    groups = defaultdict(list)
    for spec in args.runs:
        label, _, d = spec.partition("=") if "=" in spec else (os.path.basename(spec.rstrip("/")), "", spec)
        m = metrics(d)
        groups[label].append(m)
        if args.per_run:
            print(f"{label:>10} {d}: " + "  ".join(f"{k}={fmt.format(m[k])}" for k, _, fmt in ROWS if k in m))
    labels = list(groups)
    pooled = {lb: pool(groups[lb]) for lb in labels}
    print(f"\n{'':22}" + "".join(f"{lb + f' (n={len(groups[lb])})':>20}" for lb in labels))
    for key, name, fmt in ROWS:
        if not any(key in pooled[lb] for lb in labels):
            continue
        cells = [fmt.format(pooled[lb][key]) if key in pooled[lb] else "-" for lb in labels]
        print(f"{name:22}" + "".join(f"{c:>20}" for c in cells))
    print("\n(sums over runs: collisions, red lights, emergencies, TTC ticks, distance; min TTC: min; others: mean of runs)")
    if args.bins:
        print_bins(groups, labels)
    if args.stats:
        print_stats(groups, labels)


def print_bins(groups, labels):
    print(f"\naccuracy by true range (tracked lead ticks, pooled; medians, robust to the few diverged"
          f" episodes):\n  median error m / 90th pct error m / median trace(P) m^2 / ticks")
    print(f"{'range':>10}" + "".join(f"{lb:>34}" for lb in labels))
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        cells = []
        for lb in labels:
            r = np.concatenate([m["_bins"][0] for m in groups[lb] if "_bins" in m] or [np.zeros(0)])
            e2 = np.concatenate([m["_bins"][1] for m in groups[lb] if "_bins" in m] or [np.zeros(0)])
            tr = np.concatenate([m["_bins"][2] for m in groups[lb] if "_bins" in m] or [np.zeros(0)])
            k = (r >= lo) & (r < hi)
            e = np.sqrt(e2[k])
            cells.append(f"{np.median(e):.2f} / {np.percentile(e, 90):.2f} / {np.median(tr[k]):.3f} / {k.sum()}"
                         if k.sum() >= 20 else "-")
        print(f"{f'{lo}-{hi} m':>10}" + "".join(f"{c:>34}" for c in cells))


def sign_test(wins, n):
    from math import comb
    k = max(wins, n - wins)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else float("nan")


HIGHER_BETTER = {"availability", "loss_tracked", "acc_1m", "distance", "mean_speed_kmh", "min_ttc"}
STAT_KEYS = ["availability", "loss_range", "acc_1m", "rmse_all", "rmse_pos", "rmse_vel", "trace_mean",
             "nees_pos", "lead_range_mean", "ttc_lt2", "distance", "rms_jerk"]


def print_stats(groups, labels):
    ref = labels[0]
    names = {k: n.strip() for k, n, _ in ROWS}
    print(f"\nper-run median [IQR]; 'better' = seed pairs better than {ref} (paired in the order given)")
    print(f"{'':24}" + "".join(f"{lb:>26}" for lb in labels) + "".join(f"{'better / p':>16}" for lb in labels[1:]))
    for k in STAT_KEYS:
        vals = {lb: np.array([m.get(k, np.nan) for m in groups[lb]], dtype=float) for lb in labels}
        if all(np.all(np.isnan(v)) for v in vals.values()):
            continue
        cells = [f"{np.nanmedian(v):.3g} [{np.nanpercentile(v, 25):.3g}-{np.nanpercentile(v, 75):.3g}]"
                 for v in vals.values()]
        tests = []
        for lb in labels[1:]:
            a, b = vals[lb], vals[ref]
            n = min(len(a), len(b))
            ok = ~np.isnan(a[:n]) & ~np.isnan(b[:n])
            w = int(np.sum(((a[:n] > b[:n]) if k in HIGHER_BETTER else (a[:n] < b[:n])) & ok))
            tests.append(f"{w}/{int(ok.sum())} p={sign_test(w, int(ok.sum())):.3f}")
        print(f"{names.get(k, k):24}" + "".join(f"{c:>26}" for c in cells) + "".join(f"{t:>16}" for t in tests))


if __name__ == "__main__":
    main()
