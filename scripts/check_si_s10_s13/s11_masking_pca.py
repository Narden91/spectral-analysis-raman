"""Recompute the PCA/MFA masking results of Section S11."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

c = lambda n, g, p: chk("S11", n, g, p)
q1, q2 = rows("1300"), rows("2850")
w = W["1300"]
B1 = load("1300", "pre_normalization")
Z = load("1300", "normalized")
s1 = None


def part(X, q):
    A, s, _ = areas(X, q)
    return subj(A, s)


CN = part(load("2850", "normalized"), q2)
FN = part(Z, q1)
F0 = part(B1, q1)
r65 = win(F0, w, 1440) / win(F0, w, 1465)


def ex(*b):
    k = np.ones(len(w), bool)
    [k.__iand__(~((w >= lo) & (w <= hi))) for lo, hi in b]
    return k


three = ex((965, 995), (1044, 1078), (1082, 1098))
gap = ex((965, 995), (1044, 1098))
five = ex((836, 874), (900, 938), (965, 995), (1044, 1078), (1082, 1098))
high = w >= 1140
rest = ((w >= 1140) & (w <= 1214)) | ((w >= 1286) & (w <= 1448)) | (w >= 1500)


def svd(X):
    X = X - X.mean(0)
    return np.linalg.svd(X, full_matrices=False)


cu = svd(FN)
cj = svd(np.hstack([(FN - FN.mean(0)) / cu[1][0], (CN - CN.mean(0)) / svd(CN)[1][0]]))


def orient(t):
    return t if rb(t)[0] < 0 else -t


def cvauc(blocks):
    out = []
    for rep in range(10):
        sc = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(
            y, np.char.add(y.astype(str), ssex)
        ):
            Tr, Te = [], []
            for X in blocks:
                m = X[tr].mean(0)
                a, b = X[tr] - m, X[te] - m
                if len(blocks) > 1:
                    l = np.linalg.norm(a, 2)
                    a, b = a / l, b / l
                Tr.append(a)
                Te.append(b)
            a, b = np.hstack(Tr), np.hstack(Te)
            v = np.linalg.svd(a, full_matrices=False)[2][:2].T
            a, b = a @ v, b @ v
            sd = a.std(0)
            sc[te] = (
                LogisticRegression(class_weight="balanced", max_iter=1000)
                .fit(a / sd, y[tr])
                .predict_proba(b / sd)[:, 1]
            )
        out.append(roc_auc_score(y, sc))
    return np.mean(out)


def run(n, k, ren=True):
    X = part(snv(B1[:, k]), q1) if ren else FN[:, k]
    u, s, v = svd(X)
    v1 = 100 * s**2 / (s**2).sum()
    t = orient(u[:, 0])
    cos = abs(v[0] @ cu[2][0][k]) / np.linalg.norm(cu[2][0][k])
    r = rb(t)
    J = np.hstack([(X - X.mean(0)) / s[0], (CN - CN.mean(0)) / svd(CN)[1][0]])
    uj, sj, vj = svd(J)
    vv = 100 * sj**2 / (sj**2).sum()
    tj = orient(uj[:, 0])
    kk = np.r_[k, np.ones(747, bool)]
    cj1 = cj[2][0][kk]
    cosj = abs(vj[0] @ cj1) / np.linalg.norm(cj1)
    rj = rb(tj)
    return dict(
        n=k.sum(),
        v=v1[0],
        v3=v1[:3].sum(),
        cos=cos,
        r=r[0],
        p=r[1],
        mv=vv[0],
        mcos=cosj,
        mr=rj[0],
        mp=rj[1],
        auc=cvauc([X]),
        mauc=cvauc([X, CN]),
        rho=abs(stats.spearmanr(t, r65)[0]),
    )


def cmp(n, d, e):
    [c(f"{n} {k}", d[k], p) for k, p in e.items()]


al = np.ones(len(w), bool)
cmp(
    "canonical",
    run("c", al, False),
    dict(v="75.8", r="-0.439", p="1.4e-5", mv="62.5", mr="-0.454", mp="6.9e-6", auc="0.705", mauc="0.716", rho="0.965"),
)
cmp(
    "3win",
    run("3", three),
    dict(
        n="972",
        v="75.4",
        cos="0.988",
        r="-0.432",
        p="1.9e-5",
        mv="62.7",
        mcos="0.995",
        mr="-0.453",
        mp="7.2e-6",
        auc="0.703",
        mauc="0.715",
        rho="0.964",
    ),
)
cmp("3win slice", run("3", three, False), dict(v="76.2", r="-0.432"))
cmp("gap", run("g", gap), dict(n="969", v="75.5", r="-0.432", mv="62.7", mr="-0.452"))
cmp(
    "5win",
    run("5", five),
    dict(
        n="894",
        v="74.4",
        cos="0.952",
        r="-0.436",
        p="1.6e-5",
        mv="62.6",
        mr="-0.454",
        mp="6.8e-6",
        auc="0.704",
        mauc="0.715",
    ),
)
cmp(
    "high",
    run("h", high),
    dict(n="649", v="72.0", r="-0.453", p="7.1e-6", mv="63.0", mr="-0.459", mp="5.5e-6", auc="0.709", mauc="0.716"),
)
cmp(
    "rest",
    run("r", rest),
    dict(
        n="527",
        v="59.8",
        v3="86.9",
        r="-0.400",
        p="7.5e-5",
        mv="59.0",
        mr="-0.418",
        mp="3.4e-5",
        auc="0.674",
        mauc="0.703",
    ),
)
cmp("rest slice", run("r", rest, False), dict(v="79.9"))
for b, p in (((965, 995), "-0.433"), ((1044, 1078), "-0.438"), ((1082, 1098), "-0.438")):
    X = part(snv(B1[:, ex(b)]), q1)
    c(f"drop {b} r", rb(orient(svd(X)[0][:, 0]))[0], p)
report("s11pca")
