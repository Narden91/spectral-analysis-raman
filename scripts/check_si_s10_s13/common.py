"""Shared loaders, window definitions, and the printed-precision comparison for the SI S10-S13 checks."""
# ruff: noqa: E402, E731, E741, F401, F403, F405, F841, I001

import sys
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.chdir(ROOT)
OUT = ROOT / "data" / "si_check"
OUT.mkdir(exist_ok=True)
import numpy as np
import pandas as pd
from scipy import stats

P = ROOT / "data/preprocessed"
W = {"1300": np.load(P / "wavenumbers_1300.npy"), "2850": np.load(P / "wavenumbers_2850.npy")}
BANDS = {
    786: (773, 796),
    821: (812, 832),
    851: (836, 874),
    925: (900, 938),
    980: (965, 995),
    1060: (1044, 1078),
    1089: (1082, 1098),
    1112: (1105, 1120),
    1156: (1145, 1165),
    1258: (1240, 1280),
    1301: (1290, 1325),
    1440: (1430, 1445),
    1465: (1450, 1475),
    1525: (1510, 1535),
    1555: (1550, 1560),
    1657: (1640, 1675),
    1721: (1710, 1730),
    1744: (1735, 1755),
    2853: (2845, 2860),
    2890: (2870, 2910),
    2937: (2925, 2945),
}
sub = pd.read_parquet(P / "subjects.parquet")
ids = sub.subject_id.astype(str).to_numpy()
y = (~sub.is_control.to_numpy(bool)).astype(int)
ssex = np.array(sub.gender.astype(str).tolist())
qc = pd.read_parquet(
    P / "qc.parquet",
    columns=[
        "retained",
        "measurement_id",
        "subject_id",
        "area_id",
        "spectral_range",
        "pixel_index",
        "normalized_row",
        "pre_normalization_row",
    ],
)
meas = pd.read_parquet(P / "measurements.parquet").set_index("measurement_id")


def rows(code):
    q = qc[(qc.spectral_range.astype(str) == code) & qc.retained].reset_index(drop=True)
    q["sid"] = q.subject_id.astype(str).to_numpy()
    q["mid"] = q.measurement_id.astype(str).to_numpy()
    q["sample"] = q.sid + "|" + meas.loc[q.mid, "sample_id"].astype(str).to_numpy()
    return q


def load(code, basis):  # retained pixel rows, aligned with rows(code)
    q = rows(code)
    col = "normalized_row" if basis == "normalized" else "pre_normalization_row"
    return np.load(P / f"{basis}_{code}.npy")[q[col].to_numpy()]


def med_by(X, keys):
    keys = np.asarray(keys).astype(str)
    u, inv = np.unique(keys, return_inverse=True)
    o = np.argsort(inv, kind="stable")
    b = np.r_[0, np.cumsum(np.bincount(inv))]
    return u, np.array([np.median(X[o[b[i] : b[i + 1]]], axis=0) for i in range(len(u))])


def areas(X, q):
    u, A = med_by(X, q.mid)
    f = q.drop_duplicates("mid").set_index("mid").loc[u]
    return A, f.sid.to_numpy().astype(str), f["sample"].to_numpy().astype(str)


def subj(A, sid):
    return np.array([np.median(A[sid == s], axis=0) for s in ids])


def win(X, w, b):
    lo, hi = BANDS[b] if not isinstance(b, tuple) else b
    return X[..., (w >= lo) & (w <= hi)].mean(-1)


def allwin(F, C):
    return {b: win(F if b < 2000 else C, W["1300"] if b < 2000 else W["2850"], b) for b in BANDS}


def snv(X):
    return (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)


def l1(X, w):
    return X / np.trapezoid(np.abs(X), w, axis=1)[:, None]


def rb(v, g=y):
    a, b = v[g == 1], v[g == 0]
    r = stats.mannwhitneyu(a, b)
    return 2 * r.statistic / (len(a) * len(b)) - 1, r.pvalue


bh = stats.false_discovery_control
LOG = []


def chk(sec, name, got, paper):
    """paper is a string as printed, so its last digit sets the tolerance."""
    p = str(paper)
    m = p.lower().split("e")
    d = len(m[0].split(".")[1]) if "." in m[0] else 0
    unit = 10.0 ** (-d) * (10.0 ** int(m[1]) if len(m) > 1 else 1)
    diff = abs(float(got) - float(p))
    s = "OK" if diff <= 0.5001 * unit else ("last-digit" if diff <= 1.5 * unit else "DIFF")
    LOG.append((sec, name, p, float(got), s))


def report(name, show=("DIFF", "last-digit")):
    from collections import Counter

    print("==", name, dict(Counter(l[4] for l in LOG)))
    for l in LOG:
        if l[4] in show:
            print(f"  {l[4]:10} {l[0]} {l[1]}: SI {l[2]} | recomputed {l[3]:.6g}")
    json.dump(LOG, open(OUT / f"{name}.json", "w"))


def clinical():
    m = pd.read_csv(ROOT / "data/clinical_master.csv", dtype={"spectral_subject_id": str})
    return m[m.has_spectra == 1].set_index("spectral_subject_id").reindex(ids)
