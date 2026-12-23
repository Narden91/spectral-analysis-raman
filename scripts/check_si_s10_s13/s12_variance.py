"""Recompute sample accounting, variance shares, and reliability (Tables S7 and S8)."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *

c = lambda n, g, p: chk("S12", n, g, p)
D = {}
for code in ("1300", "2850"):
    q = rows(code)
    X = load(code, "normalized")
    D[code] = (q, X)
sidy = dict(zip(ids, y))
# accounting
acq = qc.copy()
acq["sid"] = acq.subject_id.astype(str)
for code, vals in (
    (
        "1300",
        (
            "572",
            "149",
            "14020",
            "3705",
            "97.4",
            "98.8",
            "97.7",
            (150, 148, 150, 73),
            (75, 75, 75, 50),
            (148, 75, 150, 50),
            3,
            2,
        ),
    ),
    (
        "2850",
        (
            "567",
            "150",
            "13524",
            "3677",
            "93.9",
            "98.1",
            "94.8",
            (150, 144, 150, 22),
            (75, 75, 75, 57),
            (143, 75, 150, 22),
            3,
            3,
        ),
    ),
):
    q = D[code][0]
    g = q.sid.map(sidy)
    a = q.drop_duplicates("mid")
    ga = a.sid.map(sidy)
    c(code + " areas S", (ga == 1).sum(), vals[0])
    c(code + " areas C", (ga == 0).sum(), vals[1])
    c(code + " px S", (g == 1).sum(), vals[2])
    c(code + " px C", (g == 0).sum(), vals[3])
    A = acq[acq.spectral_range.astype(str) == code]
    gA = A.sid.map(sidy)
    c(code + " acq S", (gA == 1).sum(), "14400")
    c(code + " acq C", (gA == 0).sum(), "3750")
    c(code + " % S", 100 * (g == 1).sum() / (gA == 1).sum(), vals[4])
    c(code + " % C", 100 * (g == 0).sum() / (gA == 0).sum(), vals[5])
    c(code + " %", 100 * len(q) / len(A), vals[6])
    n = q.groupby("sid").size()
    gn = n.index.map(sidy)
    for nm, s, v in (("S", n[gn == 1], vals[7]), ("C", n[gn == 0], vals[8]), ("T", n, vals[9])):
        for lab, x, p in zip(("med", "q1", "q3", "min"), (s.median(), s.quantile(0.25), s.quantile(0.75), s.min()), v):
            c(f"{code} spectra/part {nm} {lab}", x, p)
    na = a.groupby("sid").size()
    gna = na.index.map(sidy)
    c(code + " min areas S", na[gna == 1].min(), vals[10])
    c(code + " min areas C", na[gna == 0].min(), vals[11])
    pa = q.groupby("mid").size()
    c(code + " px/area med", pa.median(), "25")
    c(code + " px/area q1", pa.quantile(0.25), "25")
ns = D["1300"][0].drop_duplicates("sample").groupby("sid").size()
c("paired", (ns == 2).sum(), "95")
paired = set(ns[ns == 2].index)


def fac(*ks):
    return [pd.factorize(k)[0] for k in ks]


def mom(X, codes):
    """codes: coarse to fine group codes (nested), pixels are the residual. Returns shares summed over channels."""
    X = X.reshape(len(X), -1)
    N = len(X)
    X = X - X.mean(0)
    lev = [np.zeros(N, int), *codes, np.arange(N)]
    cnt = [np.bincount(l) for l in lev]
    T = []
    for l, n in zip(lev, cnt):
        if len(n) == N:
            T.append((X**2).sum(0))
            continue
        o = np.argsort(l, kind="stable")
        s = np.add.reduceat(X[o], np.r_[0, np.cumsum(n)[:-1]], axis=0)
        T.append((s**2 / n[:, None]).sum(0))
    L = len(lev)
    K = np.zeros((L, L - 1))
    for i in range(L):
        for j in range(1, L):
            if j <= i:
                K[i, j - 1] = N
            else:
                par = np.zeros(len(cnt[j]), int)
                par[lev[j]] = lev[i]
                K[i, j - 1] = (np.bincount(par, cnt[j].astype(float) ** 2) / cnt[i]).sum()
    A = np.diff(K, axis=0)
    df = np.array([len(n) for n in cnt])
    R = np.diff(np.array(T), axis=0)
    # E[T_i-T_{i-1}] = sum_j (K_i-K_{i-1})_j var_j
    return np.linalg.solve(A, R)


def share(X, codes):
    s = mom(X, codes)
    t = s.sum(1)
    return 100 * t / t.sum()


part = np.load(OUT / "part.npz") if (OUT / "part.npz").exists() else None


def participant(X, q):
    A, s, _ = areas(X, q)
    return subj(A, s)


Fp, Cp = participant(D["1300"][1], D["1300"][0]), participant(D["2850"][1], D["2850"][0])


def pca(X):
    m = X.mean(0)
    u, s, v = np.linalg.svd(X - m, full_matrices=False)
    return m, s, v


mF, sF, vF = pca(Fp)
mC, sC, vC = pca(Cp)
J = np.hstack([(Fp - mF) / sF[0], (Cp - mC) / sC[0]])
_, sJ, vJ = pca(J)
q1, X1 = D["1300"]
q2, X2 = D["2850"]
w1, w2 = W["1300"], W["2850"]
B1 = load("1300", "pre_normalization")
B2 = load("2850", "pre_normalization")
feat = {}
feat["trace FP"] = (X1, q1)
feat["trace CH"] = (X2, q2)
h = w1 >= 1140
feat["trace HighFP"] = (snv(B1[:, h]), q1)
r = ((w1 >= 1140) & (w1 <= 1214)) | ((w1 >= 1286) & (w1 <= 1448)) | (w1 >= 1500)
print("restricted n", r.sum())
feat["trace RestrFP"] = (snv(B1[:, r]), q1)
feat["FP PC1"] = ((X1 - mF) @ vF[0], q1)
feat["FP PC2"] = ((X1 - mF) @ vF[1], q1)
feat["CH PC1"] = ((X2 - mC) @ vC[0], q2)
feat["CH PC2"] = ((X2 - mC) @ vC[1], q2)
key = lambda q: (
    q.sid
    + "|"
    + q["sample"]
    + "|"
    + meas.loc[q.mid, "measurement_number"].astype(str).to_numpy()
    + "|"
    + meas.loc[q.mid, "acquisition_mode"].astype(str).to_numpy()
    + "|"
    + q.pixel_index.astype(str)
)
k1, k2 = pd.Index(key(q1)), pd.Index(key(q2))
cm = k1.intersection(k2)
i1, i2 = k1.get_indexer(cm), k2.get_indexer(cm)
feat["MFA PC1"] = (
    np.hstack([(X1[i1] - mF) / sF[0], (X2[i2] - mC) / sC[0]]) @ vJ[0],
    q1.iloc[i1].reset_index(drop=True),
)
for b in (980, 1060, 1465, 2937, 1156, 1301, 1440, 1525, 1657, 1744, 2853):
    X, q, w = (X1, q1, w1) if b < 2000 else (X2, q2, w2)
    feat[b] = (win(X, w, b), q)
paper = {
    "trace FP": ("27.4/13.3/7.0/52.3", "56.3/7.6/36.1"),
    "trace CH": ("7.8/4.0/4.3/83.9", "13.9/3.8/82.2"),
    "trace HighFP": ("26.9/12.7/5.1/55.2", "53.5/5.7/40.7"),
    "trace RestrFP": ("20.3/7.8/2.8/69.2", "35.7/4.1/60.2"),
    "FP PC1": ("51.9/30.0/8.5/9.6", "86.9/7.1/6.1", "0.579/0.734"),
    "FP PC2": ("54.8/10.4/17.8/17.0", "52.1/28.9/18.9", "0.704/0.826"),
    "CH PC1": ("41.0/24.2/14.5/20.3", "61.4/14.3/24.3", "0.649/0.787"),
    "CH PC2": ("36.4/13.1/20.6/29.9", "59.3/16.9/23.8", "0.626/0.770"),
    "MFA PC1": ("52.4/32.8/6.3/8.5", "87.6/5.8/6.6", "0.616/0.762"),
    980: ("48.6/20.1/9.2/22.2", "77.5/7.7/14.8", "0.641/0.781"),
    1060: ("30.1/16.9/15.7/37.3", "66.8/15.3/18.0", "0.475/0.645"),
    1465: ("47.4/13.8/8.9/29.9", "73.1/8.4/18.4", "0.719/0.836"),
    2937: ("21.6/8.0/18.5/51.9", "14.2/23.5/62.3", "0.631/0.774"),
    1156: ("20.0/15.0/9.5/55.5", "65.9/8.6/25.5", "0.483/0.651"),
    1301: ("42.0/28.8/11.9/17.3", "81.4/8.4/10.2", "0.521/0.685"),
    1440: ("55.2/29.3/6.8/8.6", "87.1/6.8/6.1", "0.602/0.752"),
    1525: ("32.1/23.4/11.3/33.1", "78.9/8.6/12.5", "0.519/0.684"),
    1657: ("57.0/22.9/8.0/12.1", "85.9/6.3/7.8", "0.650/0.788"),
    1744: ("24.6/8.8/11.1/55.5", "50.1/15.9/34.0", "0.556/0.715"),
    2853: ("50.8/29.6/5.6/14.1", "77.8/4.8/17.4", "0.640/0.781"),
}


def anova2(M):  # n x 2
    n, k = M.shape
    g = M.mean()
    msr = k * ((M.mean(1) - g) ** 2).sum() / (n - 1)
    msc = n * ((M.mean(0) - g) ** 2).sum() / (k - 1)
    sse = ((M - M.mean(1, keepdims=True) - M.mean(0) + g) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    a1 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    a2 = (msr - mse) / (msr + (msc - mse) / n)
    return a1, a2


import re

sno = lambda s: int(re.search(r"(\d+)$", s).group(1))


def sample_pairs(A, s, sm):  # sample medians of area medians, ordered by sample number
    out = []
    for p in ids:
        if p in paired:
            u = sorted(set(sm[s == p]), key=sno)
            out.append([np.median(A[sm == x], axis=0) for x in u])
    return np.array(out)


AF, sfF, smF = areas(X1, q1)
AC, sfC, smC = areas(X2, q2)
PF, PC = sample_pairs(AF, sfF, smF), sample_pairs(AC, sfC, smC)
val = {
    "FP PC1": (PF - mF) @ vF[0],
    "FP PC2": (PF - mF) @ vF[1],
    "CH PC1": (PC - mC) @ vC[0],
    "CH PC2": (PC - mC) @ vC[1],
}
val["MFA PC1"] = np.concatenate([(PF - mF) / sF[0], (PC - mC) / sC[0]], axis=2) @ vJ[0]
for b in (980, 1060, 1465, 2937, 1156, 1301, 1440, 1525, 1657, 1744, 2853):
    val[b] = win(PF if b < 2000 else PC, w1 if b < 2000 else w2, b)
for n, (X, q) in feat.items():
    m = q.sid.isin(paired).to_numpy()
    s = share(X[m], fac(q.sid[m], q["sample"][m], q.mid[m]))
    m0 = (q.sid.map(sidy) == 0).to_numpy()
    s0 = share(X[m0], fac(q.sid[m0], q.mid[m0]))
    for l, g, p in zip("PSAE", s, paper[n][0].split("/")):
        c(f"{n} stroke {l}", g, p)
    for l, g, p in zip(("P+S", "A", "E"), s0, paper[n][1].split("/")):
        c(f"{n} control {l}", g, p)
    if n in val:
        a = anova2(val[n])
        for l, g, p in zip(("ICC(A,1)", "ICC(A,2)"), a, paper[n][2].split("/")):
            c(f"{n} {l}", g, p)
# area-median three-level traces
for n, A, s, sm, p in (("FP", AF, sfF, smF, "52.8/26.1/21.0"), ("CH", AC, sfC, smC, "51.1/21.3/27.6")):
    m = np.isin(s, list(paired))
    z = share(A[m], fac(s[m], sm[m]))
    for l, g, pp in zip("PSA", z, p.split("/")):
        c(f"area trace {n} {l}", g, pp)


def icc1(v, g):
    g = pd.factorize(g)[0]
    n = np.bincount(g)
    a = len(n)
    N = len(v)
    mu = np.bincount(g, v) / n
    msb = (n * (mu - v.mean()) ** 2).sum() / (a - 1)
    msw = ((v - mu[g]) ** 2).sum() / (N - a)
    k0 = (N - (n**2).sum() / N) / (a - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw), (msb - msw) / msb, k0, a


yF = np.array([sidy[s] for s in sfF])
yC = np.array([sidy[s] for s in sfC])
for n, v, g, yy, p in (
    ("FP PC1 S", (AF - mF) @ vF[0], smF, yF == 1, ("0.893", "0.961", "2.98", "192")),
    ("FP PC1 C", (AF - mF) @ vF[0], smF, yF == 0, ("0.917", "0.971", "2.98", "50")),
    ("CH PC1 S", (AC - mC) @ vC[0], smC, yC == 1, ("0.812", "0.927", "2.95", "192")),
    ("CH PC1 C", (AC - mC) @ vC[0], smC, yC == 0, ("0.784", "0.916", "3.00", "50")),
):
    for l, g_, pp in zip(("ICC(1,1)", "ICC(1,k)", "k0", "n"), icc1(v[yy], g[yy]), p):
        c(f"{n} {l}", g_, pp)
# order offset
for n, Pp, p in (("FP", PF, "0.97"), ("CH", PC, "1.26")):
    d = Pp[:, 1] - Pp[:, 0]
    c(f"offset % {n}", 100 * (d.mean(0) ** 2).sum() / (d**2).sum(1).mean(), p)
dz = {}
pw = {}
for n, v in val.items():
    d = v[:, 1] - v[:, 0]
    dz[n] = d.mean() / d.std(ddof=1)
    pw[n] = stats.wilcoxon(d).pvalue
pcs = [n for n in val if isinstance(n, str)]
bs = [n for n in val if not isinstance(n, str)]
c("dz PCs min", min(abs(dz[n]) for n in pcs), "0.019")
c("dz PCs max", max(abs(dz[n]) for n in pcs), "0.122")
c("p PCs min", min(pw[n] for n in pcs), "0.59")
c("dz win max", max(abs(dz[n]) for n in bs), "0.229")
c("p win min", min(pw[n] for n in bs), "0.074")
# pre-norm ratios
ABf, sb, smb = areas(B1, q1)
PB = sample_pairs(ABf, sb, smb)
den = win(ABf, w1, 1440)
m = np.isin(sb, list(paired)) & (den > 1)
ok = (win(PB, w1, 1440) > 1).all(1)
for a, b, p, ic in (
    (1156, 1440, "28.8/36.3/34.9", "0.601/0.751"),
    (1525, 1440, "60.4/18.0/21.5", "0.670/0.802"),
    (1744, 1440, "22.6/21.6/55.8", "0.390/0.562"),
):
    z = win(ABf, w1, a) / win(ABf, w1, b)
    s = share(z[m], fac(sb[m], smb[m]))
    for l, g, pp in zip("PSA", s, p.split("/")):
        c(f"{a}/{b} {l}", g, pp)
    r = (win(PB, w1, a) / win(PB, w1, b))[ok]
    for l, g, pp in zip(("A1", "A2"), anova2(r), ic.split("/")):
        c(f"{a}/{b} ICC {l}", g, pp)
    if a == 1744:
        d = r[:, 1] - r[:, 0]
        c("1744/1440 dz", d.mean() / d.std(ddof=1), "0.258")
        c("1744/1440 p", stats.wilcoxon(d).pvalue, "0.031")
        c("1744/1440 %", 100 * d.mean() ** 2 / (d**2).mean(), "6.3")
# RMSD
rm = lambda d: np.sqrt((d**2).mean(-1))
for n, X, q, A, s, sm, Pp, Pall, p in (
    ("FP", X1, q1, AF, sfF, smF, PF, Fp, (0.2392, 0.1373, 0.1240, 0.2002)),
    ("CH", X2, q2, AC, sfC, smC, PC, Cp, (3.872e-4, 2.632e-4, 2.414e-4, 4.042e-4)),
):
    px = []
    ar = []
    sa = []
    smq = q["sample"].to_numpy().astype(str)
    plist = [i for i in ids if i in paired]
    for j, pid in enumerate(plist):
        u = sorted(set(sm[s == pid]), key=sno)
        e1 = []
        e2 = []
        for a, b in ((0, 1), (1, 0)):
            e1.append(rm(X[smq == u[a]] - Pp[j, b]))
            e2.append(rm(A[sm == u[a]] - Pp[j, b]))
        px.append(np.concatenate(e1))
        ar.append(np.concatenate(e2))
        sa.append(rm(Pp[j, 0] - Pp[j, 1]))
    f = [
        ("median of participant means", lambda L: np.median([np.mean(x) for x in L])),
        ("median of medians", lambda L: np.median([np.median(x) for x in L])),
        ("mean of means", lambda L: np.mean([np.mean(x) for x in L])),
        ("median of rms", lambda L: np.median([np.sqrt(np.mean(np.square(x))) for x in L])),
    ]
    from scipy.spatial.distance import pdist

    for nm, fn in f:
        print("RMSD", n, nm, [float(f"{fn(z):.4g}") for z in (px, ar, sa)], "SI", p[:3])
    print(
        "between participants median",
        np.median(pdist(Pall)) / np.sqrt(Pall.shape[1]),
        "stroke paired only",
        np.median(pdist(Pall[np.isin(ids, plist)])) / np.sqrt(Pall.shape[1]),
        "SI",
        p[3],
    )
report("s12")
