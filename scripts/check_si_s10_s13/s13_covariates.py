"""Recompute the covariate-adjusted associations (Table S10) and the S13 text."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *
import statsmodels.api as sm
import warnings

warnings.filterwarnings("ignore")
c = lambda n, g, p: chk("S13", n, g, p)


def part(code, b):
    q = rows(code)
    A, s, _ = areas(load(code, b), q)
    return subj(A, s)


F0, C0, F1, C1 = (
    part("1300", "pre_normalization"),
    part("2850", "pre_normalization"),
    part("1300", "normalized"),
    part("2850", "normalized"),
)
V = allwin(F1, C1)
R = allwin(F0, C0)


def pc(X):
    X = X - X.mean(0)
    u, s, v = np.linalg.svd(X, full_matrices=False)
    z = u[:, 0] * s[0]
    return z, s


f, sf = pc(F1)
ch, sc = pc(C1)
j, _ = pc(np.hstack([(F1 - F1.mean(0)) / sf[0], (C1 - C1.mean(0)) / sc[0]]))
ori = lambda z: z if rb(z)[0] < 0 else -z
f, ch, j = map(ori, (f, ch, j))
cl = clinical()
num = lambda n: pd.to_numeric(cl[n], errors="coerce").to_numpy(float)
age = num("age_years")
csex = np.array(cl.sex.astype(str).tolist())
fem = (csex == "female").astype(float)
has = np.isfinite(age)
conc = has & (csex == ssex)
c("n age", has.sum(), "144")
c("stroke age", (has & (y == 1)).sum(), "97")
c("n conc", conc.sum(), "139")
c("conc stroke", (conc & (y == 1)).sum(), "92")
rec = (cl.has_clinical_record == 1).to_numpy()
c("ctrl records", (rec & (y == 0)).sum(), "48")
c("ctrl clin female", ((csex == "female") & rec & (y == 0)).sum(), "38")
c("ctrl spec female", ((ssex == "female") & (y == 0)).sum(), "40")
c("stroke clin F", ((csex == "female") & (y == 1)).sum(), "48")
c("stroke spec F", ((ssex == "female") & (y == 1)).sum(), "45")
c("discordant stroke", ((csex != ssex) & (y == 1)).sum(), "5")
c("ctrl agree", ((csex == ssex) & rec & (y == 0)).sum(), "48")
cov = {
    n: num(n)
    for n in (
        "hypertension",
        "diabetes",
        "atrial_fibrillation",
        "coronary_artery_disease",
        "antiplatelet",
        "anticoagulant",
        "statin",
    )
}
hl = num("hyperlipidemia_or_lipid_lowering_drug")
om = num("other_medication")
k = has & (y == 0)
z = lambda v: np.nan_to_num(v)[k]
smk = np.array(cl.smoking_status.astype(str).tolist())
rf = (
    z(cov["hypertension"])
    + z(cov["diabetes"])
    + z(cov["atrial_fibrillation"])
    + z(cov["coronary_artery_disease"])
    + z(hl)
) > 0
c("ctrl >=1 risk", rf.sum(), "37")
md = rf | ((z(cov["statin"]) + z(cov["antiplatelet"]) + z(cov["anticoagulant"])) > 0)
c("ctrl risk or med", md.sum(), "38")
c("ctrl neither", (~md).sum(), "9")
c("neither excl other", (~md & (z(om) == 0)).sum(), "7")
c("anticoag ctrl", z(cov["anticoagulant"]).sum(), "0")
c("anticoag stroke conc", np.nansum(cov["anticoagulant"][conc & (y == 1)]), "13")


def ps(v, g, C, K):
    C = [a[K] for a in C]
    D = np.column_stack([np.ones(K.sum()), *[stats.rankdata(a) for a in C]])
    res = lambda x: (lambda r: r - D @ np.linalg.lstsq(D, r, rcond=None)[0])(stats.rankdata(x[K]))
    r = np.corrcoef(res(v), res(g))[0, 1]
    d = K.sum() - 2 - len(C)
    return r, 2 * stats.t.sf(abs(r) * np.sqrt(d / (1 - r * r)), d)


def ols(v, C, K, t="HC3"):
    x = v[K]
    x = (x - x.mean()) / x.std(ddof=1)
    return sm.OLS(x, np.column_stack([np.ones(K.sum()), y[K], *[a[K] for a in C]])).fit(cov_type=t).pvalues[1]


def lrt(v, C, K):
    x = v[K]
    x = (x - x.mean()) / x.std(ddof=1)
    base = np.column_stack([np.ones(K.sum()), *[(a[K] - a[K].mean()) / (a[K].std() or 1) for a in C]])
    keep = base.std(0) > 0
    keep[0] = True
    base = base[:, keep]
    full = np.column_stack([base, x])
    fit = lambda D: sm.Logit(y[K], D).fit(disp=0, maxiter=200, method="newton")
    try:
        a, b = fit(full), fit(base)
        return stats.chi2.sf(2 * (a.llf - b.llf), 1), np.exp(a.params[-1])
    except Exception:
        g = lambda D: sm.GLM(y[K], D, family=sm.families.Binomial()).fit()
        a, b = g(full), g(base)
        return stats.chi2.sf(2 * (a.llf - b.llf), 1), np.exp(a.params[-1])


six = [(1156, 1440), (1525, 1440), (1744, 1440), (1156, 1657), (1525, 1657), (1744, 1657)]
ov = has & (age >= 42) & (age <= 76)
A, H, D_, St = age, cov["hypertension"], cov["diabetes"], cov["statin"]
nine = [A, fem, *cov.values()]
sets = {
    "age+sex": ([A, fem], has, "144", "20/19/19", ("-0.327", "7.0e-5", "-0.311", "1.7e-4", "-0.348", "2.1e-5")),
    "conc": ([A, fem], conc, "139", "20/19/19", ("-0.360", "1.5e-5", "-0.326", "1.0e-4", "-0.379", "5.1e-6")),
    "42-76": ([A, fem], ov, "115", "20/18/18", ("-0.333", "3.1e-4", "-0.300", "1.2e-3", "-0.337", "2.7e-4")),
    "htn": ([A, fem, H, D_, St], has, "144", "19/19/19", ("-0.324", "1.0e-4", "-0.318", "1.4e-4", "-0.353", "2.0e-5")),
    "nine": (nine, conc, "139", "19/18/19", ("-0.332", "1.1e-4", "-0.328", "1.4e-4", "-0.372", "1.3e-5")),
}
for n, (C, K, nn, w, pcs) in sets.items():
    K = K & np.all([np.isfinite(a) for a in C], 0)
    c(n + " n", K.sum(), nn)
    t = [ps(V[b], y, C, K) for b in BANDS]
    q = bh([a[1] for a in t])
    c(n + " rp count", (q < 0.05).sum(), w.split("/")[0])
    for h in ("HC3", "HC1"):
        qq = (bh([ols(V[b], C, K, h) for b in BANDS]) < 0.05).sum()
        print(n, h, qq, "SI", w)
        if h == "HC3":
            c(n + " OLS count (HC3)", qq, w.split("/")[1])
    c(n + " LRT count", (bh([lrt(V[b], C, K)[0] for b in BANDS]) < 0.05).sum(), w.split("/")[2])
    sx = [ps(R[a] / np.where(R[b] > 0, R[b], np.nan), y, C, K & (R[b] > 0)) for a, b in six]
    qs = bh([a[1] for a in sx])
    c(n + " six", (qs < 0.05).sum(), "6")
    for i, (l, v) in enumerate((("FP", f), ("CH", ch), ("MFA", j))):
        r = ps(v, y, C, K)
        c(f"{n} {l} PC1 r", r[0], pcs[2 * i])
        c(f"{n} {l} PC1 p", r[1], pcs[2 * i + 1])
    if n == "age+sex":
        for (a, b), r, qv, pr, pq in zip(
            six,
            sx,
            qs,
            ("-0.301", "-0.265", "-0.260", "-0.290", "-0.261", "-0.282"),
            ("0.0017", "0.0021", "0.0021", "0.0017", "0.0021", "0.0017"),
        ):
            c(f"{a}/{b} rp", r[0], pr)
            c(f"{a}/{b} q(6)", qv, pq)
        p, o = lrt(j, C, K)
        c("MFA LRT p", p, "3.7e-7")
        print("MFA OR per SD", o, 1 / o, "SI 0.34")
        c("2937 q", q[list(BANDS).index(2937)], "0.184")
# within group
rt = {f"{a}/{b}": R[a] / R[b] for a, b in six[:3]}
var = {"FP": f, "CH": ch, "MFA": j, **rt}
for nm, p in (
    ("FP", ("-0.023", "0.88")),
    ("CH", ("-0.011", "0.94")),
    ("MFA", ("-0.009", "0.95")),
    ("1156/1440", ("-0.185", "0.21")),
    ("1744/1440", ("-0.090", "0.55")),
    ("1525/1440", ("-0.289", "0.048")),
):
    r = stats.spearmanr(var[nm][k], age[k])
    c(f"ctrl age {nm} r", r[0], p[0])
    c(f"ctrl age {nm} p", r[1], p[1])
s = has & (y == 1)
r = [stats.spearmanr(var[n][s], age[s]) for n in ("FP", "CH", "MFA")]
print("stroke age PC1", [(round(a[0], 3), round(a[1], 3)) for a in r], "SI -.105..-.132, p>=.199")
h = hl == 1
r = rb(rt["1156/1440"][k], h[k].astype(int))
c("HL 1156/1440 r", r[0], "0.399")
c("HL p", r[1], "0.020")
sc_ = conc & (y == 1)
for nm, p in (("FP", "-0.319"), ("CH", "-0.330"), ("MFA", "-0.348"), ("1156/1440", "-0.353"), ("1525/1440", "-0.326")):
    r = rb(var[nm][sc_], (fem[sc_] == 1).astype(int))
    c(f"stroke sex {nm}", r[0], p)
    print("  p", r[1])
r = rb(var["1744/1440"][sc_], (D_[sc_] == 1).astype(int))
c("stroke DM 1744/1440", r[0], "0.416")
print("  p", r[1])
report("s13")
