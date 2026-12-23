"""Raw valley baseline of Section S11: band heights, ratios, and the six-band PLS-DA model.

Chord ends are the valleys of the pooled median raw spectrum (cohort labels not used). Run s10_normalization.py first.
Usage: raw_valley_baseline.py text | t6 | t11
"""
# ruff: noqa: E402, F403, F405

import sys

from common import *
from scipy.signal import argrelmin, savgol_filter

w = W["1300"]
HALF = 1  # each chord end is a three-channel mean


def raw_participants():
    """Participant medians of the raw spectra on the common axis: no smoothing, baseline step, or normalization."""
    parsed = ROOT / "data/parsed"
    raw = np.load(parsed / "raw_spectra_1300.npy", mmap_mode="r")
    axes = np.load(parsed / "native_wavenumbers_1300.npy", mmap_mode="r")
    m = pd.read_parquet(parsed / "measurements.parquet").set_index("measurement_id")
    q = rows("1300")
    out = np.empty((len(q), len(w)))
    for mid, g in q.groupby("mid"):
        axis = np.asarray(axes[int(m.loc[mid, "native_axis_row"])])
        axis = axis[np.isfinite(axis)]
        spectra = np.asarray(raw[int(m.loc[mid, "raw_start"]) + g.pixel_index.to_numpy()])[:, : len(axis)]
        order = np.argsort(axis)
        out[g.index] = np.array([np.interp(w, axis[order], x[order]) for x in spectra])
    a, s, _ = areas(out, q)
    return subj(a, s), out, q


def valleys(R):
    pooled = np.median(R / np.median(R, axis=1, keepdims=True), axis=0)
    return w[argrelmin(savgol_filter(pooled, 11, 3), order=6)[0]]


def chord(v, center):
    return int(v[v < center].max()), int(v[v > center].min())


def height(R, ends, window):
    lo, hi = ends
    a, b = (R[:, (w >= e - HALF) & (w <= e + HALF)].mean(1) for e in ends)
    k = (w >= window[0]) & (w <= window[1])
    return (R[:, k] - (a[:, None] + (b - a)[:, None] * (w[k] - lo) / (hi - lo))).mean(1)


SIX = (1156, 1301, 1440, 1525, 1657, 1744)

if __name__ == "__main__":
    mode = sys.argv[1]
    R, pixels, q = raw_participants()
    v = valleys(R)
    ends = {b: chord(v, b) for b in BANDS if 800 < b < 1788 and b not in (1555, 1721)}
    H = {b: height(R, e, BANDS[b]) for b, e in ends.items()}
    if mode == "text":
        print("chords", ends)
        print("non-positive heights", {b: int((h <= 0).sum()) for b, h in H.items()})
        rho = lambda a, b: round(stats.spearmanr(a, b)[0], 3)  # noqa: E731
        print("rho with 851:", {b: rho(H[851], H[b]) for b in (1060, 925, 1465, 1156, 1301, 1525, 1744)})
        h989 = height(R, chord(v, 989), (985, 995))
        print(
            "989 ratio", np.median(h989[y == 1]) / np.median(h989[y == 0]), "r,p", rb(h989), "n<=0", (h989 <= 0).sum()
        )
        print("989/851 r,p", rb(h989 / H[851]), "rho 989 vs 1440+1657", rho(h989, H[1440] + H[1657]))
        k = (w >= 955) & (w <= 1002)
        a, b = chord(v, 980)
        line = R[:, [int(np.flatnonzero(w == a)[0])]] + (
            R[:, [int(np.flatnonzero(w == b)[0])]] - R[:, [int(np.flatnonzero(w == a)[0])]]
        ) * (w[k] - a) / (b - a)
        top = w[k][(R[:, k] - line).argmax(1)]
        print("955-1002 maximum, control/stroke median", np.median(top[y == 0]), np.median(top[y == 1]), rb(top))
        cl = clinical()
        age = pd.to_numeric(cl.age_years, errors="coerce").to_numpy(float)
        fem = (np.array(cl.sex.astype(str).tolist()) == "female").astype(float)
        from analyze_glycerol_r1 import partial_spearman

        for n in (1156, 1525, 1744):
            ok = H[1440] > 0
            z = H[n] / np.where(ok, H[1440], np.nan)
            f = ok & (ssex == "female")
            print(
                f"{n}/1440 n={ok.sum()}",
                rb(z[ok], y[ok]),
                "female",
                rb(z[f], y[f]),
                "age+sex",
                partial_spearman(z, y, [age, fem], np.isfinite(age) & ok),
            )
        # narrow spikes on raw pixels: 3-channel maximum above a +/-8 channel chord, over the noise of first differences
        noise = np.median(np.abs(np.diff(pixels, axis=1)), axis=1) / 0.6745 / np.sqrt(2)
        for c0 in (915, 990, 1078):
            i = int(np.flatnonzero(w == c0)[0])
            peak = (
                pixels[:, i - 2 : i + 3].max(1)
                - (pixels[:, i - 9 : i - 6].mean(1) + pixels[:, i + 7 : i + 10].mean(1)) / 2
            )
            print(
                "spikes at",
                c0,
                "% of pixels SNR>10:",
                100 * (peak / noise > 10).mean(),
                ">5:",
                100 * (peak / noise > 5).mean(),
            )
    else:
        from t11_subsets import age_sex_strata, subsets

        from src.analysis import control_vs_disease_ml as ml

        six = np.column_stack([H[b] for b in SIX])
        six = six / np.abs(six).sum(1, keepdims=True)
        cfg = dict(ml._ml_cfg(ml._cfg()))
        if mode == "t6":
            jobs = [("full", np.ones(147, bool), ssex, ssex, True)]
        else:
            age, csex, sets = subsets()
            jobs = [(n, K, csex, age_sex_strata(age, csex, K), n in ("144", "115")) for n, K in sets.items()]

        def cv(X, yy, sx):
            plan = ml._locked_joint_stratified_split_plan(yy, sx, n_outer_splits=5, n_outer_repeats=10, random_state=42)
            m = ml._aggregate_repeat_metrics(
                ml._run_repeated_nested_cv("pls_da", X, yy, ml_cfg=cfg, n_jobs=6, outer_split_plan=plan)
            )
            return plan, round(m["balanced_accuracy_mean"], 3), round(m["roc_auc_mean"], 3)

        for n, K, sx, strata, oob in jobs:
            X, yy = six[K], y[K]
            plan, ba, auc = cv(X, yy, sx[K])
            locked = ml._fixed_plan_balanced_accuracy("pls_da", X, yy, ml_cfg=cfg, outer_cv=plan[0])
            p, draws = ml.run_permutation_test(
                "pls_da",
                X,
                yy,
                observed_balanced_accuracy=locked,
                strata=strata[K],
                ml_cfg=cfg,
                n_jobs=6,
                random_state=42,
                outer_split_plan=plan[:1],
            )
            text = f"six-band {n}: BA {ba} AUC {auc} locked {locked:.3f} p {p:.4f} B {len(draws)}"
            if mode == "t6":
                f = sx == "female"
                # As in the other Table S6 rows, women are refitted with the default class-stratified splitter.
                m = ml._aggregate_repeat_metrics(
                    ml._run_repeated_nested_cv("pls_da", X[f], yy[f], ml_cfg=cfg, n_jobs=6)
                )
                text += f" female {m['balanced_accuracy_mean']:.3f} {m['roc_auc_mean']:.3f}"
            if oob:
                ci = ml.run_bootstrap_ci(
                    "pls_da", X, yy, ml_cfg={**cfg, "n_bootstrap": 1000}, n_jobs=6, random_state=42
                )
                text += " OOB " + " ".join(
                    f"{ci[a + '_ci_low']:.3f}-{ci[a + '_ci_high']:.3f}" for a in ("balanced_accuracy", "roc_auc")
                )
            print(text, flush=True)
