"""Search baseline definitions for the raw local-baseline values of Section S11. No definition tested reproduces them."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

from common import *

w = W["1300"]
par = ROOT / "data/parsed"
raw = np.load(par / "raw_spectra_1300.npy", mmap_mode="r")
ax = np.load(par / "native_wavenumbers_1300.npy", mmap_mode="r")
M = pd.read_parquet(par / "measurements.parquet").set_index("measurement_id")
q = rows("1300")
G = np.empty((len(q), len(w)))
for mid, g in q.groupby("mid"):
    a = np.asarray(ax[int(M.loc[mid, "native_axis_row"])])
    n = int(np.isfinite(a).sum())
    a = a[:n]
    X = np.asarray(raw[int(M.loc[mid, "raw_start"]) + g.pixel_index.to_numpy()])[:, :n]
    o = np.argsort(a)
    a = a[o]
    X = X[:, o]
    i = np.clip(np.searchsorted(a, w), 1, n - 1)
    t = (w - a[i - 1]) / (a[i] - a[i - 1])
    G[g.index] = X[:, i - 1] * (1 - t) + X[:, i] * t
Ar, s, _ = areas(G, q)
R = subj(Ar, s)
cs = np.hstack([np.zeros((len(G), 1)), np.cumsum(G, 1)])
ix = lambda v: int(v - w[0])
csA, csR = [np.hstack([np.zeros((len(Z), 1)), np.cumsum(Z, 1)]) for Z in (Ar, R)]
mean = lambda c, a, b: (c[:, ix(b) + 1] - c[:, ix(a)]) / (b - a + 1)


def height(c, b, off, hw):
    lo, hi = b
    l, r = lo - off, hi + off
    L, H = mean(c, max(l - hw, w[0]), l + hw), mean(c, r - hw, min(r + hw, w[-1]))
    f = ((lo + hi) / 2 - l) / (r - l)
    return mean(c, lo, hi) - (L + (H - L) * f)


agg = lambda v, lev: (
    v
    if lev == "part"
    else (lambda a: np.array([np.median(a[s == i]) for i in ids]))(
        v if lev == "area" else (lambda d: d.groupby(q.mid.to_numpy()).median().to_numpy())(pd.Series(v))
    )
)
rho = lambda a, b: stats.spearmanr(a, b)[0]
B = {**BANDS, 989: (985, 995)}
T = np.array([-0.461, -0.349, -0.241, 0.279, 0.482, 0.997, 0.966, 0.946])
keep = []
n = 0


def stat(v):
    Q = v[989]
    return np.array(
        [
            *[rb(v[a] / v[1440])[0] for a in (1156, 1525, 1744)],
            rb(Q)[0],
            rb(Q / v[851])[0],
            rho(v[851], v[1060]),
            rho(v[851], v[925]),
            rho(v[851], v[1465]),
        ]
    )


for lev, c in (("pixel", cs), ("area", csA), ("part", csR)):
    for off in (0, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30):
        for hw in (0, 1, 2, 3, 5):
            n += 1
            v = {b: agg(height(c, B[b], off, hw), lev) for b in (1440,)}
            if (v[1440] <= 0).any():
                continue
            v.update({b: agg(height(c, B[b], off, hw), lev) for b in (1156, 1525, 1744, 989, 851, 1060, 925, 1465)})
            g = stat(v)
            keep.append((np.abs(g - T).sum(), lev, off, hw, g.round(3)))
print("definitions", n, "with 1440>0 in all 147:", len(keep))
keep.sort(key=lambda k: k[0])
print("target", T)
[print(*k) for k in keep[:5]]
g = np.array([k[4] for k in keep])
print("among valid: r ranges", g.min(0), g.max(0)) if len(keep) else None
import analyze_glycerol_r1 as K

for nm, Z, ss in (("participant", R, None), ("area", Ar, s)):
    d = {b: K.local_height(Z, w, sp) for b, sp in K.DETECTION.items()}
    for ch in ((1400, 1490), (1420, 1480), (1410, 1480)):
        d[1440] = K.local_height(Z, w, (ch[0], ch[1], 1430, 1445))
        e = d if ss is None else {b: np.array([np.median(x[ss == i]) for i in ids]) for b, x in d.items()}
        print(
            "detection chords",
            nm,
            "1440 chord",
            ch,
            "n 1440<=0",
            (e[1440] <= 0).sum(),
            [np.round(rb((e[a] / e[1440])[e[1440] > 0], y[e[1440] > 0]), 4).tolist() for a in (1156, 1525, 1744)],
        )
