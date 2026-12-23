"""Recompute Table S5, the S10 text, and the S11 ratios, positions, and regressions. Run this first: it caches participant medians."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *

q1, q2 = rows("1300"), rows("2850")
w1, w2 = W["1300"], W["2850"]
B1, B2 = load("1300", "pre_normalization"), load("2850", "pre_normalization")


def part(X, q):
    A, s, _ = areas(X, q)
    return subj(A, s)


F0, C0 = part(B1, q1), part(B2, q2)
F1, C1 = part(load("1300", "normalized"), q1), part(load("2850", "normalized"), q2)
F2, C2 = l1(F0, w1), snv(C0)

np.savez(OUT / "part.npz", F0=F0, C0=C0, F1=F1, C1=C1)
c = lambda n, g, p: chk("S10", n, g, p)
med = lambda v, g: np.median(v[y == g])
fm = F0.mean(1)
fs = F0.std(1)
ca = np.trapezoid(np.abs(C0), w2, axis=1)
for n, v, a, b, r, p in (
    ("FP mean", fm, "47.95", "59.30", "0.809", "0.045"),
    ("FP SD", fs, "80.70", "89.44", "0.902", "0.136"),
    ("CH area", ca, "18308", "23323", "0.785", "0.026"),
):
    c(n + " stroke", med(v, 1), a)
    c(n + " ctrl", med(v, 0), b)
    c(n + " ratio", med(v, 1) / med(v, 0), r)
    c(n + " p", rb(v)[1], p)
c("FP mean r", rb(fm)[0], "-0.203")
c("CH area r", rb(ca)[0], "-0.225")
tex = open(ROOT / "spectra_manuscript/SI.tex", encoding="utf-8").read()
t = tex[tex.index("label{tab:norm_closure}") :]
t = t[t.index("midrule") : t.index("bottomrule")]
import re

num = lambda s: (lambda s: re.sub(r"\\times10\^\{(-?\d+)\}", r"e\1", s))(
    s.replace("$", "").replace(" ", "").replace("+", "")
)
T = {
    int(l.split("&")[0]): [num(x) for x in l.replace("\\\\", "").split("&")[1:]]
    for l in t.split("\n")
    if re.match(r"\d+ *&", l)
}
V = [allwin(F0, C0), allwin(F1, C1), allwin(F2, C2)]
R = []
for v in V:
    r = np.array([rb(v[b]) for b in BANDS])
    R.append((r[:, 0], r[:, 1], bh(r[:, 1])))
for i, b in enumerate(BANDS):
    x = T[b]
    m1, m0 = med(V[0][b], 1), med(V[0][b], 0)
    omit = min(m1, m0) <= 0
    if x[0] == "---":
        c(f"{b} ratio omitted", float(omit), "1")
    else:
        c(f"{b} ratio", m1 / m0, x[0])
    for k in range(3):
        c(f"{b} r{k}", R[k][0][i], x[1 + 2 * k])
        c(f"{b} q{k}", R[k][2][i], x[2 + 2 * k])
    c(f"{b} flip", float(R[0][0][i] * R[1][0][i] < 0), "1" if "Yes" in x[7] else "0")
c("n pre q<.05", (R[0][2] < 0.05).sum(), "10")
lo = [i for i, b in enumerate(BANDS) if 821 <= b <= 1112]
c("low7 min p", R[0][1][lo].min(), "0.113")
c("low7 min q", R[0][2][lo].min(), "0.158")


def neg(M):
    k = np.triu_indices(M.shape[1], 1)
    z = np.corrcoef(M.T)[k]
    s = stats.spearmanr(M)[0][k]
    return (z.mean(), 100 * (z < 0).mean()), (s.mean(), 100 * (s < 0).mean())


M0, M1 = [np.column_stack([v[b] for b in BANDS]) for v in V[:2]]
for nm, A, p in (
    ("all pre", M0, ("0.411", "23.3")),
    ("all norm", M1, ("-0.033", "51.9")),
    ("FP pre", M0[:, :18], (None, "26.1")),
    ("FP norm", M1[:, :18], (None, "54.2")),
    ("stroke FP pre", M0[y == 1, :18], (None, "19.6")),
    ("stroke FP norm", M1[y == 1, :18], (None, "54.2")),
    ("ctrl FP pre", M0[y == 0, :18], (None, "26.8")),
    ("ctrl FP norm", M1[y == 0, :18], (None, "52.3")),
):
    pe, sp = neg(A)
    print(nm, "pearson", np.round(pe, 3), "spearman", np.round(sp, 3), "SI", p)
for nm, CC in (("pearson", np.corrcoef(M1.T)), ("spearman", stats.spearmanr(M1)[0])):
    e = np.sort(np.linalg.eigvalsh(CC))[::-1]
    print(
        nm, "top3", round(100 * e[:3].sum() / e.sum(), 2), "PR", round(e.sum() ** 2 / (e**2).sum(), 3), "SI 86.8 / 2.47"
    )
v = V[0]
for a, b, r, p in (
    (2853, 2937, "-0.460", "5.2e-6"),
    (1440, 1465, "-0.461", "5.0e-6"),
    (1440, 1060, "-0.454", "6.8e-6"),
    (1301, 1060, "-0.425", "2.5e-5"),
    (1657, 1060, "-0.428", "2.3e-5"),
    (980, 1060, "0.398", "8.0e-5"),
):
    z = rb(v[a] / v[b])
    c(f"{a}/{b} r", z[0], r)
    c(f"{a}/{b} p", z[1], p)
c("1089 pre p", R[0][1][list(BANDS).index(1089)], "0.285")
g = "S11"
ps = []
for a, b, r, p in ((1301, 1657, "0.079", "0.442"), (1440, 1657, "-0.127", "0.213"), (1301, 1440, "0.126", "0.212")):
    z = rb((v[a] / v[b])[v[b] > 0], y[v[b] > 0])
    chk(g, f"{a}/{b} r", z[0], r)
    chk(g, f"{a}/{b} p", z[1], p)
allr = [
    (2853, 2937),
    (1440, 1465),
    (1440, 1060),
    (1301, 1060),
    (1657, 1060),
    (980, 1060),
    (1301, 1657),
    (1440, 1657),
    (1301, 1440),
]
six = [
    (1156, 1440, "-0.412", "0.0004"),
    (1525, 1440, "-0.385", "0.0005"),
    (1744, 1440, "-0.336", "0.0018"),
    (1156, 1657, "-0.408", "0.0004"),
    (1525, 1657, "-0.390", "0.0005"),
    (1744, 1657, "-0.372", "0.0008"),
]
fe = ssex == "female"
qs = bh([rb(v[a] / v[b])[1] for a, b in allr] + [rb((v[a] / v[b])[v[b] > 0], y[v[b] > 0])[1] for a, b, _, _ in six])[9:]
for (a, b, r, qq), q_ in zip(six, qs):
    z = rb((v[a] / v[b])[v[b] > 0], y[v[b] > 0])
    chk(g, f"{a}/{b} r", z[0], r)
    print(a, b, "p", z[1], "q over the 15 named ratios", round(q_, 5), "SI q", qq)
for a, b, r, p in (
    (1156, 1440, "-0.599", "2.1e-6"),
    (1525, 1440, "-0.553", "1.2e-5"),
    (1744, 1440, "-0.483", "1.3e-4"),
):
    z = rb((v[a] / v[b])[fe], y[fe])
    chk(g, f"{a}/{b} female r", z[0], r)
    chk(g, f"{a}/{b} female p", z[1], p)


# screening
def amax(lo, hi):
    k = (w1 >= lo) & (w1 <= hi)
    return w1[k][F0[:, k].argmax(1)]


m = amax(900, 938)
chk(g, "925 max med", np.median(m), "925.0")
chk(g, "% 912-918", 100 * ((m >= 912) & (m <= 918)).mean(), "0.0")
chk(g, "% 920-932", 100 * ((m >= 920) & (m <= 932)).mean(), "100.0")
for rng in ((965, 995), (955, 1002)):
    m = amax(*rng)
    print(
        "980 region",
        rng,
        "med",
        np.median(m),
        "% 986-994",
        100 * ((m >= 986) & (m <= 994)).mean(),
        "% 972-983",
        100 * ((m >= 972) & (m <= 983)).mean(),
        "SI 981.0 0.7 91.8",
        "ctrl/stroke med",
        np.median(m[y == 0]),
        np.median(m[y == 1]),
        rb(m),
        "SI(raw) 978 981 .401 6.4e-5",
    )
for rng in ((1044, 1078), (1040, 1100)):
    m = amax(*rng)
    print("1060", rng, np.median(m), 100 * ((m >= 1050) & (m <= 1065)).mean(), "SI 1060 99.3")
k = (w1 >= 945) & (w1 <= 953)
val = F0[:, k].mean(1)
vm = np.median(F0[:, k], axis=1)
print("valley mean", med(val, 1), med(val, 0), "median", med(vm, 1), med(vm, 0), "SI -19.4 -20.2")


def at(x):
    return F0[:, w1 == x][:, 0]


ex = F0[:, (w1 >= 1079) & (w1 <= 1081)].mean(1) - np.array(
    [np.interp([1079, 1080, 1081], [1074, 1085], [a, b]).mean() for a, b in zip(at(1074), at(1085))]
)
print("gap excess", med(ex, 1), med(ex, 0), rb(ex)[1], "SI -4.27 -4.26 .417")
import statsmodels.api as sm

bio = v[1440] + v[1657]
b2733 = win(C0, w2, (2720, 2745))
for b in [1301, 1440, 1657, 1744, 2853, 821, 851, 925, 980, 1060, 1089, 1112, 1258, 1465, 2730, 2890, 2937]:
    z = v[b] if b != 2730 else b2733
    f = sm.OLS(z, sm.add_constant(bio)).fit(cov_type="HC3")
    print(
        "intercept",
        b,
        "%med",
        round(100 * f.params[0] / np.median(z), 1),
        "p",
        f"{f.pvalues[0]:.2g}",
        "R2",
        round(f.rsquared, 3),
    )
print(
    "SI: bio R2 .931-.998; low7 77-104%, p<=1.7e-36, R2 .006-.349; 1258 48, 1465 65, 2730 52, 2890 57, 2937 58, p<=4.6e-14"
)
# pixel uniformity
for b in (851, 1060, 1089, 1112, 1465, 2890, 2937, 1301, 1440, 1657):
    X, q, w = (B1, q1, w1) if b < 2000 else (B2, q2, w2)
    z = pd.Series(win(X, w, b))
    gr = z.groupby(q.mid.to_numpy())
    cv = gr.std() / gr.mean().abs()
    r = z / gr.transform("median")
    print(
        "CV",
        b,
        round(cv.median(), 3),
        "ddof0",
        round((gr.std(ddof=0) / gr.mean()).median(), 3),
        ">3x %",
        round(100 * (r > 3).mean(), 3),
    )
print("SI .138-.163, <=.32 ; bio .249-.367")
report("s10")
