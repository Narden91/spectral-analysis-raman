"""Recompute the single-sample window counts of Section S12."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *

c = lambda n, g, p: chk("S12", n, g, p)
q1, q2 = rows("1300"), rows("2850")
A, s, sm = areas(load("1300", "normalized"), q1)
C, t, tm = areas(load("2850", "normalized"), q2)
import re

no = lambda x: int(re.search(r"(\d+)$", x).group(1))
S1 = {p: sorted(set(sm[s == p]), key=no) for p in ids}


def one(ch):
    return np.array([np.median(A[sm == S1[p][k]], 0) for p, k in zip(ids, ch)]), np.array(
        [np.median(C[tm == S1[p][k]], 0) for p, k in zip(ids, ch)]
    )


n = np.array([len(S1[p]) for p in ids])
SF = [one(np.minimum(k, n - 1)) for k in (0, 1)]
Vs = [allwin(*z) for z in SF]


def cnt(V):
    r = np.array([rb(V[b]) for b in BANDS])
    return bh(r[:, 1]) < 0.05, r[:, 0]


c("A", cnt(Vs[0])[0].sum(), "19")
c("B", cnt(Vs[1])[0].sum(), "20")
from joblib import Parallel, delayed


def draw(rs):
    ch = np.where(n == 2, rs, 0)
    V = {b: np.where(ch == 0, Vs[0][b], Vs[1][b]) for b in BANDS}
    return cnt(V)


rng = np.random.default_rng(42)
D = Parallel(4)(delayed(draw)(rng.integers(0, 2, 147)) for _ in range(200))
sig = np.array([d[0] for d in D])
r = np.array([d[1] for d in D])
N = sig.sum(1)
print("draws median", np.median(N), "range", N.min(), N.max(), "mean", N.mean(), "SI 19, 18-20, 19.3")
for b, p in ((1721, "98.5%"), (2853, "100 / -.453"), (2890, "9.5 / -.161"), (2937, "18.0 / +.172")):
    i = list(BANDS).index(b)
    print(b, "% sig", 100 * sig[:, i].mean(), "mean r", r[:, i].mean().round(3), "SI", p)
print("fp always significant", [b for i, b in enumerate(BANDS) if b < 2000 and sig[:, i].mean() < 1])
report("single")
