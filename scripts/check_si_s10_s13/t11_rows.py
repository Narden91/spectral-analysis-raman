"""Recompute the matched and n = 110 rows of Table S11, robust fits, the nine-ratio family, and the MFA shares."""
# ruff: noqa: E402, F403, F405

from common import *
from sklearn.linear_model import HuberRegressor, LogisticRegression
from t11_subsets import subsets

from src.analysis import control_vs_disease_ml as ml

if __name__ == "__main__":
    w = W["1300"]
    cfg = dict(ml._ml_cfg(ml._cfg()))
    z = np.load(OUT / "part.npz")
    q1 = rows("1300")
    a, s, _ = areas(snv(load("1300", "pre_normalization")[:, w >= 1140]), q1)
    full, high = np.hstack([z["F1"], z["C1"]]), np.hstack([subj(a, s), z["C1"]])
    age, sex, sets = subsets()

    def plan(K):
        return ml._locked_joint_stratified_split_plan(
            y[K], sex[K], n_outer_splits=5, n_outer_repeats=10, random_state=42
        )

    def pls(X, yy, pl):
        oof = ml._run_repeated_nested_cv("pls_da", X, yy, ml_cfg=cfg, n_jobs=4, outer_split_plan=pl)
        m = ml._aggregate_repeat_metrics(oof)
        return round(m["balanced_accuracy_mean"], 3), round(m["roc_auc_mean"], 3), oof

    def logistic(X, yy, pl):
        out = []
        for folds in pl:
            score, pred = np.zeros(len(yy)), np.zeros(len(yy), int)
            for tr, te in folds:
                mu, sd = X[tr].mean(0), X[tr].std(0)
                sd = np.where(sd > 0, sd, 1)
                m = LogisticRegression(class_weight="balanced", max_iter=1000).fit((X[tr] - mu) / sd, yy[tr])
                score[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
                pred[te] = score[te] >= ml._tune_threshold(
                    yy[tr], m.predict_proba((X[tr] - mu) / sd)[:, 1], "balanced_accuracy"
                )
            r = ml._classification_metrics(yy, pred, score)
            out.append((r["balanced_accuracy"], r["roc_auc"]))
        return np.mean(out, 0).round(3)

    for n in ("110", "match"):
        K, pl = sets[n], plan(sets[n])
        A, X = age[K][:, None], (sex[K] == "male")[:, None] * 1.0
        g = y[K] == 1
        print(
            n,
            "S/C",
            g.sum(),
            (~g).sum(),
            "median age",
            np.median(A[g]),
            np.median(A[~g]),
            "female S/C",
            (X[g] == 0).sum(),
            (X[~g] == 0).sum(),
        )
        print(
            "  sex, age, age+sex",
            *[logistic(f, y[K], pl) for f in (X, A, np.hstack([A, X]))],
            "whole",
            pls(full[K], y[K], pl)[:2],
            "high+C-H",
            pls(high[K], y[K], pl)[:2],
            flush=True,
        )
    k = np.ones(len(w), bool)
    for lo, hi in ((965, 995), (1044, 1078), (1082, 1098)):
        k &= ~((w >= lo) & (w <= hi))
    b, s, _ = areas(snv(load("1300", "pre_normalization")[:, k]), q1)
    J = ml._locked_joint_stratified_split_plan(y, ssex, n_outer_splits=5, n_outer_repeats=10, random_state=42)
    oofs = [pls(X, y, J)[2] for X in (full, np.hstack([subj(b, s), z["C1"]]))]
    sc = [o.groupby("subject_index")["y_score"].mean().to_numpy() for o in oofs]
    print("score r canonical vs 3-window mask", np.corrcoef(*sc)[0, 1], "SI 0.986")
    V = allwin(z["F0"], z["C0"])
    bio = V[1440] + V[1657]
    for t in (1301, 1440, 1657, 1744, 2853, 821, 851, 925, 980, 1060, 1089, 1112, 1258, 1465, 2890, 2937):
        v = V[t]
        xs, vs = bio.std(), v.std()
        h = HuberRegressor(max_iter=1000).fit((bio / xs)[:, None], v / vs)
        print(
            "intercept % of median",
            t,
            "Huber",
            round(100 * h.intercept_ * vs / np.median(v), 1),
            "Theil-Sen",
            round(100 * stats.theilslopes(v, bio)[1] / np.median(v), 1),
        )
    nine = [
        (1301, 1657),
        (1440, 1657),
        (1301, 1440),
        (1156, 1440),
        (1525, 1440),
        (1744, 1440),
        (1156, 1657),
        (1525, 1657),
        (1744, 1657),
    ]
    p = [rb((V[a] / V[b])[V[b] > 0], y[V[b] > 0])[1] for a, b in nine]
    print("nine-ratio q", {f"{a}/{b}": round(float(q), 5) for (a, b), q in zip(nine, bh(p))})
