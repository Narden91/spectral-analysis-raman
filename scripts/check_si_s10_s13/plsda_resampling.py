"""Recompute permutation p-values and out-of-bag intervals. Usage: plsda_resampling.py <part> <number of parts>."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *
import sys as _s
import re
import analyze_glycerol_r1 as G
from src.analysis import control_vs_disease_ml as ml

if __name__ == "__main__":
    cfg = dict(ml._ml_cfg(ml._cfg()))
    w = W["1300"]
    q1, q2 = rows("1300"), rows("2850")
    B1 = load("1300", "pre_normalization")
    CA, s2, sm2 = areas(load("2850", "normalized"), q2)
    FA, s1, sm1 = areas(load("1300", "normalized"), q1)

    def ex(*b):
        k = np.ones(len(w), bool)
        [k.__iand__(~((w >= lo) & (w <= hi))) for lo, hi in b]
        return k

    AR = lambda k: areas(snv(B1[:, k]), q1)[0]
    P = lambda k: subj(AR(k), s1)
    C, F = subj(CA, s2), subj(FA, s1)
    J = lambda a: np.hstack([a, C])
    three = ex((965, 995), (1044, 1078), (1082, 1098))
    five = ex((836, 874), (900, 938), (965, 995), (1044, 1078), (1082, 1098))
    high = w >= 1140
    rest = ((w >= 1140) & (w <= 1214)) | ((w >= 1286) & (w <= 1448)) | (w >= 1500)
    H = P(high)
    HA = AR(high)
    no = lambda x: int(re.search(r"(\d+)$", x).group(1))
    S1 = {p: sorted(set(sm1[s1 == p]), key=no) for p in ids}
    one = lambda A, sm, k: np.array([np.median(A[sm == S1[p][min(k, len(S1[p]) - 1)]], 0) for p in ids])
    cl = clinical()
    age = pd.to_numeric(cl.age_years, errors="coerce").to_numpy(float)
    cs = np.array(cl.sex.astype(str).tolist())
    has = np.isfinite(age)
    con = has & (cs == ssex)
    ov = has & (age >= 42) & (age <= 76)
    f = cs == "female"
    mt = np.zeros(147, bool)
    ca = np.flatnonzero(con & (y == 1))
    co = np.flatnonzero(con & (y == 0))
    for i in co[np.argsort(age[co], kind="stable")]:
        c = [j for j in ca if not mt[j] and cs[j] == cs[i] and abs(age[j] - age[i]) <= 5]
        if c:
            mt[min(c, key=lambda j: (abs(age[j] - age[i]), j))] = mt[i] = True
    Tk = []
    al = np.ones(147, bool)
    add = lambda n, X, K, p, o=None: Tk.append((n, X, K, p, o))
    add("T6 canonical", J(F), al, ".005", ".538-.771 .550-.823")
    for n, X, o in (
        ("3win", J(P(three)), ".530-.764 .544-.819"),
        ("5win", J(P(five)), ".525-.765 .547-.823"),
        ("CH", C, ".526-.749 .559-.819"),
        ("high", H, ".529-.764 .548-.828"),
        ("high+CH", J(H), ".526-.763 .543-.825"),
        ("restricted", P(rest), ".521-.757 .563-.834"),
    ):
        add("T6 " + n, X, al, ".005", o)
    for n, X, p in (
        ("gap3", J(P(ex((965, 995), (1044, 1098)))), ".010"),
        ("gap5", J(P(ex((836, 874), (900, 938), (965, 995), (1044, 1098)))), ".005"),
        ("3win FP", P(three), ".005"),
        ("5win FP", P(five), ".015"),
        ("slice 3win", J(F[:, three]), ".005"),
        ("slice high", F[:, high], ".005"),
        ("slice high+CH", J(F[:, high]), ".005"),
    ):
        add("T6 " + n, X, al, p)
    for k, (o, p) in enumerate(((".505-.736 .514-.810", ".010"), (".526-.740 .533-.808", ".020"))):
        c = one(CA, sm2, k)
        add("T9 " + "AB"[k] + " whole", np.hstack([one(FA, sm1, k), c]), al, ".005", o)
        add("T9 " + "AB"[k] + " high", np.hstack([one(HA, sm1, k), c]), al, p)
    for n, K, a, b, oa, ob in (
        ("144", has, ".005", ".005", ".503-.767 .505-.808", ".510-.768 .521-.807"),
        ("139", con, ".005", ".015", None, None),
        ("115", ov, ".005", ".010", ".490-.745 .487-.810", ".486-.750 .487-.805"),
        ("110", ov & con, ".017", ".010", None, None),
        ("fem85", has & f, ".010", ".010", None, None),
        ("fem67", ov & f, ".010", ".040", None, None),
        ("match37", mt, ".010", ".010", None, None),
    ):
        add("T11 " + n + " whole", J(F), K, a, oa)
        add("T11 " + n + " high", J(H), K, b, ob)
    i, m = int(_s.argv[1]), int(_s.argv[2])
    for n, X, K, p, o in Tk[i::m]:
        Xk, yk, sx = X[K], y[K], (cs if n[:3] == "T11" else ssex)[K]
        pl = ml._locked_joint_stratified_split_plan(yk, sx, n_outer_splits=5, n_outer_repeats=1, random_state=42)
        st = sx
        if n[:3] == "T11":
            hi = np.zeros(K.sum(), int)
            for g in set(sx):
                hi[sx == g] = age[K][sx == g] > np.median(age[K][sx == g])
            st = np.char.add(sx, hi.astype(str))
        L = ml._fixed_plan_balanced_accuracy("pls_da", Xk, yk, ml_cfg=cfg, outer_cv=pl[0])
        pv, dr = ml.run_permutation_test(
            "pls_da",
            Xk,
            yk,
            observed_balanced_accuracy=L,
            strata=st,
            ml_cfg=cfg,
            n_jobs=5,
            random_state=42,
            outer_split_plan=pl,
        )
        out = f"{n} | locked {L:.3f} p {pv:.4f} B {len(dr)} (SI p {p})"
        if o:
            c_ = ml.run_bootstrap_ci("pls_da", Xk, yk, ml_cfg={**cfg, "n_bootstrap": 1000}, n_jobs=5, random_state=42)
            out += (
                " | OOB "
                + " ".join(
                    f"{c_[a + '_ci_low']:.3f}-{c_[a + '_ci_high']:.3f}" for a in ("balanced_accuracy", "roc_auc")
                )
                + f" (SI {o})"
            )
        print(out, flush=True)
    print("DONE")
