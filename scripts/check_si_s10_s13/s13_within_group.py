"""Recompute the within-group age, sex, and clinical associations of Section S13."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *

z = np.load(OUT / "part.npz")
R = allwin(z["F0"], z["C0"])
cl = clinical()
num = lambda n: pd.to_numeric(cl[n], errors="coerce").to_numpy(float)


def pc(X):
    X = X - X.mean(0)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    t = u[:, 0]
    return (t if rb(t)[0] < 0 else -t), s[0], X


f, a, XF = pc(z["F1"])
c, b, XC = pc(z["C1"])
j = pc(np.hstack([XF / a, XC / b]))[0]
V = dict(FP=f, CH=c, MFA=j, **{f"{k}/1440": R[k] / R[1440] for k in (1156, 1525, 1744)})
age = num("age_years")
cs = np.array(cl.sex.astype(str).tolist())
C = dict(age=age, female=np.where(np.isin(cs, ["female", "male"]), cs == "female", np.nan) * 1.0)
for n in (
    "hypertension",
    "diabetes",
    "atrial_fibrillation",
    "coronary_artery_disease",
    "antiplatelet",
    "anticoagulant",
    "statin",
    "hyperlipidemia_or_lipid_lowering_drug",
    "other_medication",
):
    C[n] = num(n)
for lab, K in (
    ("controls", (y == 0) & np.isfinite(age)),
    ("stroke97", (y == 1)),
    ("stroke92", (y == 1) & (cs == ssex)),
):
    out = []
    for cn, x in C.items():
        k = K & np.isfinite(x)
        if cn != "age" and min((x[k] == 1).sum(), (x[k] == 0).sum()) < 3:
            print(lab, "skip", cn, (x[k] == 1).sum(), (x[k] == 0).sum())
            continue
        for vn, v in V.items():
            r = stats.spearmanr(v[k], x[k]) if cn == "age" else rb(v[k], x[k].astype(int))
            out.append((cn, vn, r[0], r[1]))
    q = bh([o[3] for o in out])
    print(
        lab,
        "tests",
        len(out),
        "q<.05",
        (q < 0.05).sum(),
        "| SI 36/54: controls 0 (min q .473), stroke97 0, stroke92 .077",
    )
    [
        print("   ", o[0][:20], o[1], round(o[2], 3), round(o[3], 4), "q", round(t, 3))
        for o, t in sorted(zip(out, q), key=lambda t: t[1])[:7]
    ]
