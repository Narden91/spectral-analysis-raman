"""Refit the PLS-DA models of Tables S6, S9, and S11. Usage: plsda_models.py s6|s9|s11. The six-band model is not included."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *
from t11_subsets import subsets
import time
import sys as _s
from src.analysis import control_vs_disease_ml as ml
from sklearn.linear_model import LogisticRegression

if __name__ == "__main__":
    part_ = _s.argv[1]
    cfg = dict(ml._ml_cfg(ml._cfg()))
    w = W["1300"]
    q1, q2 = rows("1300"), rows("2850")
    B1 = load("1300", "pre_normalization")
    CNa, s2, sm2 = areas(load("2850", "normalized"), q2)

    def fit(X, yy, sx, c=None):
        # Tables S6 and S9 refit women with the default class-stratified splitter; Table S11 uses the locked plan.
        cf = {**cfg, **({"pls_components_grid": c} if c else {})}
        pl = ml._locked_joint_stratified_split_plan(yy, sx, n_outer_splits=5, n_outer_repeats=10, random_state=42)
        m = ml._aggregate_repeat_metrics(
            ml._run_repeated_nested_cv(
                "pls_da",
                X,
                yy,
                ml_cfg=cf,
                n_jobs=4,
                outer_split_plan=None if part_ != "s11" and len(set(sx)) == 1 else pl,
            )
        )
        L = ml._fixed_plan_balanced_accuracy("pls_da", X, yy, ml_cfg=cf, outer_cv=pl[0]) if pl else np.nan
        return m["balanced_accuracy_mean"], m["roc_auc_mean"], L

    def show(sec, n, X, p, yy=y, sx=ssex, fem=True, c=None):
        r = list(fit(X, yy, sx, c))
        f = sx == "female"
        if fem:
            r += list(fit(X[f], yy[f], sx[f], c)[:2])
        for l, a, b in zip(("BA", "AUC", "locked", "fBA", "fAUC"), r, p.split()):
            if b != "-":
                chk(sec, f"{n} {l}", a, b)
        print(n, np.round(r, 4), "SI", p, flush=True)

    def ex(*b):
        k = np.ones(len(w), bool)
        [k.__iand__(~((w >= lo) & (w <= hi))) for lo, hi in b]
        return k

    three = ex((965, 995), (1044, 1078), (1082, 1098))
    five = ex((836, 874), (900, 938), (965, 995), (1044, 1078), (1082, 1098))
    gap3 = ex((965, 995), (1044, 1098))
    gap5 = ex((836, 874), (900, 938), (965, 995), (1044, 1098))
    high = w >= 1140
    rest = ((w >= 1140) & (w <= 1214)) | ((w >= 1286) & (w <= 1448)) | (w >= 1500)
    AR = lambda k: areas(snv(B1[:, k]), q1)
    C = subj(CNa, s2)
    z = np.load(OUT / "part.npz")
    F = z["F1"]
    P = lambda k: (lambda t: subj(t[0], t[1]))(AR(k))
    if part_ == "s6":
        J = lambda a: np.hstack([a, C])
        show("T6", "canonical", J(F), "0.655 0.711 0.656 0.645 0.712")
        show("T6", "3win", J(P(three)), "0.663 0.724 0.656 0.645 0.720")
        show("T6", "5win", J(P(five)), "0.651 0.724 0.681 0.666 0.720")
        show("T6", "CH", C, "0.661 0.699 0.721 0.713 0.788")
        H = P(high)
        show("T6", "high", H, "0.659 0.706 0.707 0.653 0.718")
        show("T6", "high+CH", J(H), "0.664 0.722 0.696 0.667 0.734")
        show("T6", "restricted", P(rest), "0.652 0.718 0.648 0.679 0.769")
        for n, X, p in (
            ("gap3", J(P(gap3)), "0.662 0.725"),
            ("gap5", J(P(gap5)), "0.652 0.724"),
            ("3win FP", P(three), "0.623 0.678"),
            ("5win FP", P(five), "0.643 0.688"),
            ("canon FP", F, "0.632 0.678"),
            ("slice 3win", J(F[:, three]), "0.662 0.719"),
            ("slice high", F[:, high], "0.618 0.674"),
            ("slice high+CH", J(F[:, high]), "0.650 0.712"),
        ):
            show("T6", n, X, p, fem=False)
    if part_ == "s9":
        import re

        no = lambda x: int(re.search(r"(\d+)$", x).group(1))
        FA, s1, sm1 = areas(load("1300", "normalized"), q1)
        HA, _, _ = AR(high)
        S1 = {p: sorted(set(sm1[s1 == p]), key=no) for p in ids}
        n = np.array([len(S1[p]) for p in ids])
        one = lambda A, sm, k: np.array([np.median(A[sm == S1[p][j]], 0) for p, j in zip(ids, np.minimum(k, n - 1))])
        z0 = np.zeros(147, int)
        D = [{b: one(A, m, z0 + k) for b, A, m in (("F", FA, sm1), ("H", HA, sm1), ("C", CNa, sm2))} for k in (0, 1)]
        for k, (a, b) in enumerate(
            (
                ("0.626 0.688 0.630 0.659 0.707", "0.632 0.684 0.645 0.676 0.743"),
                ("0.649 0.694 0.632 0.708 0.753", "0.645 0.697 0.615 0.712 0.769"),
            )
        ):
            show("T9", "AB"[k] + " whole", np.hstack([D[k]["F"], D[k]["C"]]), a)
            show("T9", "AB"[k] + " high", np.hstack([D[k]["H"], D[k]["C"]]), b)
        X0, X1 = [np.hstack([d["F"], d["C"]]) for d in D]
        rng = np.random.default_rng(42)
        R = []
        for _ in range(20):
            ch = np.where(n == 2, rng.integers(0, 2, 147), 0)[:, None]
            X = np.where(ch == 0, X0, X1)
            f = ssex == "female"
            R.append([*fit(X, y, ssex)[:2], *fit(X[f], y[f], ssex[f])[:2]])
        R = np.array(R)
        print(
            "20 draws mean",
            R.mean(0).round(3),
            "sd",
            R.std(0, ddof=1).round(3),
            "min",
            R.min(0).round(3),
            "max",
            R.max(0).round(3),
            "SI .631±.020 .592-.670 | .685±.017 .647-.718 | f .672 .642-.701 | .724 .692-.761",
        )
    if part_ == "s11":
        cl = clinical()
        age = pd.to_numeric(cl.age_years, errors="coerce").to_numpy(float)
        csex = np.array(cl.sex.astype(str).tolist())
        has = np.isfinite(age)
        con = has & (csex == ssex)
        ov = has & (age >= 42) & (age <= 76)
        f = csex == "female"
        full = np.hstack([F, C])
        hi = np.hstack([P(high), C])
        mt = subsets()[2]["match"]
        print(
            "matched n",
            mt.sum(),
            "S/C",
            (mt & (y == 1)).sum(),
            (mt & (y == 0)).sum(),
            "female pairs",
            (mt & f & (y == 1)).sum(),
            "median age S/C",
            np.median(age[mt & (y == 1)]),
            np.median(age[mt & (y == 0)]),
            "SI 74, 27F/10M, 64.0 62.0",
        )

        def base(X, yy, plan):
            M = []
            for r, fo in enumerate(plan):
                a = np.zeros(len(yy))
                b = np.zeros(len(yy), int)
                for tr, te in fo:
                    mu, sd = X[tr].mean(0), X[tr].std(0)
                    T = lambda i: (X[i] - mu) / np.where(sd > 0, sd, 1)
                    m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(T(tr), yy[tr])
                    a[te] = m.predict_proba(T(te))[:, 1]
                    b[te] = a[te] >= ml._tune_threshold(yy[tr], m.predict_proba(T(tr))[:, 1], "balanced_accuracy")
                q = ml._classification_metrics(yy, b, a)
                M.append((q["balanced_accuracy"], q["roc_auc"]))
            return np.mean(M, 0)

        from sklearn.model_selection import StratifiedKFold

        rowsT = (
            ("age144", has, "0.646/0.634 0.648/0.680 0.669/0.747", "0.675 0.705", "0.672 0.707"),
            ("conc139", con, "0.654/0.649 0.637/0.693 0.668/0.764", "0.671 0.698", "0.662 0.701"),
            ("ov115", ov, "0.673/0.681 0.603/0.607 0.650/0.723", "0.633 0.655", "0.662 0.677"),
            ("ov110", ov & con, "0.687/0.685 0.621/0.624 0.649/0.748", "0.647 0.658", "0.637 0.675"),
            ("fem85", has & f, "- 0.642/0.676 -", "0.630 0.687", "0.629 0.675"),
            ("fem67", ov & f, "- 0.687/0.613 -", "0.591 0.616", "0.609 0.631"),
            ("match74", mt, "0.473/0.474 0.573/0.558 0.569/0.557", "0.684 0.715", "0.695 0.717"),
        )
        for n, K, b, a, h in rowsT:
            yy, sx = y[K], csex[K]
            pl = ml._locked_joint_stratified_split_plan(yy, sx, n_outer_splits=5, n_outer_repeats=10, random_state=42)
            A = age[K][:, None]
            Sx = (sx == "male")[:, None] * 1.0
            r = [base(X, yy, pl) if p != "-" else None for X, p in zip((Sx, A, np.hstack([A, Sx])), b.split())]
            print(
                n,
                "S/C",
                yy.sum(),
                (1 - yy).sum(),
                "baselines",
                [None if t is None else t.round(3) for t in r],
                "SI",
                b,
                flush=True,
            )
            for l, t, p in zip(("sex", "age", "age+sex"), r, b.split()):
                if t is not None:
                    [chk("T11", f"{n} {l} {m}", v, pp) for m, v, pp in zip(("BA", "AUC"), t, p.split("/"))]
            show("T11", n + " whole", full[K], a, yy, sx, False)
            show("T11", n + " high", hi[K], h, yy, sx, False)
    report("models_" + part_)
