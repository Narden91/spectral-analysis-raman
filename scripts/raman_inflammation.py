"""Exploratory stroke Raman analysis. Run from the repository root with python -m scripts.raman_inflammation."""

import argparse
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from src.metadata.clinical_master import IDENTITY_CONFLICT_FLAGS

SEED = 20261212
REGIONS = ("1300", "2850")
CRP = "crp_mg_l"
WBC = "wbc_10e9_l"
FIB = "fibrinogen_g_l"
BASE = ["age_years", "sex", "nihss_admission"]
LIPIDS = ["hdl_mmol_l", "ldl_mmol_l", "triglycerides_mmol_l"]


def clinical():
    fields = ["cohort", "spectral_subject_id", "spectral_link_status", "has_spectra", "qc_flags"]
    c = pd.read_csv("data/clinical_master.csv", dtype=str, usecols=fields + BASE + LIPIDS + [CRP, WBC, FIB])
    c = (
        c.loc[
            (c.cohort == "stroke")
            & (c.spectral_link_status == "matched")
            & (c.has_spectra == "1")
            & ~c.qc_flags.str.contains("|".join(IDENTITY_CONFLICT_FLAGS))
        ]
        .set_index("spectral_subject_id")
        .sort_index()
    )
    c["sex"] = c.sex.map({"male": 1, "female": 0})
    c["flag"] = c.qc_flags.str.contains("FIBRINOGEN_LOW_UNIT_UNCONFIRMED")
    labs = c[BASE + LIPIDS + [CRP, WBC, FIB, "flag"]].apply(pd.to_numeric, errors="coerce")
    assert len(c) == 92 and c.index.is_unique and labs.drop(columns=FIB).notna().all().all()
    assert labs[CRP].min() > 0 and labs[FIB].count() == 88
    # Compare against the registry's participant key, never its row number.
    verified = 0
    for f in Path("data/old").glob("*.xlsx"):
        book = openpyxl.load_workbook(f, read_only=True, data_only=True)
        for w in book:
            it = w.values
            h = [" ".join(str(v).split()) for v in next(it)]
            if "CRP" not in h:
                continue
            t = pd.DataFrame(list(it), columns=h)
            t.index = pd.to_numeric(t["Number in the primary large data base"], errors="coerce")
            t = t[t.index.isin(c.index.astype(int))].loc[c.index.astype(int)]
            for field, col in zip(["CRP", "WBC", "Fibrynogen"], [CRP, WBC, FIB], strict=True):
                assert not t[field].astype(str).str.contains("[<>]").any()
                assert np.allclose(pd.to_numeric(t[field], errors="coerce"), labs[col], equal_nan=True)
            verified += 1
        book.close()
    assert verified == 1
    print("Registry match, minimum ties and flagged fibrinogen", sum(labs[CRP] == labs[CRP].min()), sum(labs.flag))
    return labs


def read(name, cols):
    return pd.read_parquet("data/preprocessed/" + name + ".parquet", columns=cols.split())


def maps(ids, draws):
    m = read("measurements", "measurement_id subject_id_raw slide_number is_control spectral_range")
    m = m[~m.is_control.astype(bool)].copy()
    m["pid"] = m.subject_id_raw.astype(str).str.strip()
    m["sid"] = m.slide_number.astype(str).str.strip()
    m = m[m.pid.isin(ids)]
    assert m.pid.nunique() == len(ids)
    a = read("areas", "measurement_id valid_area n_retained_pixels")
    p = pd.read_parquet("data/parsed/pixels.parquet", columns=["measurement_id", "pixel_index", "x", "y"])
    # Assign grid positions before masking to avoid connecting pixels across gaps.
    for col in ["x", "y"]:
        p[col] = p.groupby("measurement_id")[col].rank(method="dense")
    q = read("qc", "measurement_id pixel_index retained normalized_row")
    j = p.merge(q, validate="1:1").merge(a[a.valid_area], validate="m:1").merge(m, validate="m:1")
    j = j[j.retained].copy()
    j["spectral_range"] = j.spectral_range.astype(str)
    rng = np.random.default_rng(SEED)
    data = {r: np.load("data/preprocessed/normalized_" + r + ".npy", mmap_mode="r") for r in REGIONS}
    rows = []
    for _, g in j.groupby("measurement_id", sort=True):
        r = g.spectral_range.iloc[0]
        x = data[r][g.normalized_row.to_numpy(int)].astype(float)
        n = len(x)
        assert n == g.n_retained_pixels.iloc[0] and np.isfinite(x).all()
        u, v = np.where(np.triu(squareform(pdist(g[["x", "y"]], metric="cityblock")) == 1, 1))
        d = squareform(pdist(x, "sqeuclidean")) / (2 * x.shape[1])
        var = x.var(axis=0, ddof=1).mean()
        assert var > 0 and np.isclose(var, d.sum() / (n * (n - 1)), atol=1e-16)
        if len(u):
            perm = rng.permuted(np.broadcast_to(np.arange(n), (draws, n)), axis=1)
            semi = np.r_[d[u, v].mean(), d[perm[:, u], perm[:, v]].mean(1)]
            assert np.isclose(semi[0], ((x[u] - x[v]) ** 2).mean() / 2, atol=1e-16)
        else:
            semi = np.full(draws + 1, np.nan)
        rows.append((g.pid.iloc[0], g.sid.iloc[0], r, n, len(u), x.mean(0), var, semi, 1 - semi / var))
    return pd.DataFrame(rows, columns="pid sid r n edges x D H S".split())


def aggregate(frame):
    counts = frame.groupby(["pid", "sid", "r"]).size().unstack(fill_value=0)
    ok = counts.index[counts.min(axis=1) >= 2]
    frame = frame[frame.set_index(["pid", "sid"]).index.isin(ok)]
    people = ok.get_level_values(0).unique()
    groups = frame.groupby(["pid", "sid", "r"])
    out = {}
    for r in REGIONS:
        cells = [groups.get_group((pid, sid, r)) for pid, sid in ok]
        for col in ["x", "D", "H", "S"]:
            arr = np.vstack([np.mean(np.stack(g[col]), axis=0) for g in cells])
            out[r + col] = arr
        out[r + "q"] = np.array([[len(g), g.n.mean(), g.edges.mean()] for g in cells])
    rows = ok.get_level_values(0).to_numpy()
    idx = np.searchsorted(rows, people)
    last = np.searchsorted(rows, people, side="right") - 1
    assert np.all((last - idx <= 1) & (last >= idx))
    print("Participants, pairs, samples, maps", len(people), sum(last != idx), len(ok), len(frame))
    return (
        people,
        (idx != last),
        {k: (v[idx] + v[last]) / 2 for k, v in out.items()},
        {k: v[idx] for k, v in out.items()},
        {k: v[last] for k, v in out.items()},
    )


def gram(x):
    # Fixed origin only. Each fit centers the Gram matrix again using training rows.
    return x @ x.T


def kernel(block, tr, te):
    if block.shape[1] != len(block):
        sd = block[tr].std(0)
        z = (block - block[tr].mean(0)) / np.where(sd > 0, sd, 1)
        return z[te] @ z[tr].T / z.shape[1]
    g = block[np.ix_(tr, tr)]
    mu = g.mean(0)
    k = block[np.ix_(te, tr)]
    return (k - k.mean(1, keepdims=True) - mu + mu.mean()) / (np.trace(g) / len(tr) - mu.mean())


def candidate_predictions(clin, blocks, y, tr, te, space=None, optional=False):
    """Tune clinical and Raman penalties separately. Update spatial terms for all layouts together."""
    both = np.r_[tr, te]
    n = len(tr)
    c = kernel(clin, tr, both)
    z = sum(kernel(b, tr, both) for b in blocks) / max(1, len(blocks))
    target = y[tr] - y[tr].mean()
    if space is not None:
        a = space[both]
        sd = a[:n].std(0)
        a = (a - a[:n].mean(0)) / np.where(sd > 0, sd, 1) / np.sqrt(a.shape[-1])
        a = a.transpose(1, 0, 2)
    result = []
    terms = []
    for wc in [0.1, 1.0, 10.0]:
        for wz in [0.0, 0.1, 1.0, 10.0] if blocks else [0.0]:
            k = wc * c + wz * z
            inv = np.linalg.inv(k[:n] + np.eye(n))
            alpha = inv @ target
            pred = k[n:] @ alpha + y[tr].mean()
            terms.append(wz * z[n:] @ alpha if blocks else np.zeros(len(te)))
            if space is None:
                result.append(pred[None, :])
            else:
                # The two extra columns are the spatial scores in the two regions.
                at = a[:, :n]
                ai = at.transpose(0, 2, 1) @ inv
                coef = np.linalg.solve(ai @ at + np.eye(2), (ai @ target)[..., None])
                delta = (a[:, n:] - k[n:] @ ai.transpose(0, 2, 1)) @ coef
                result.append(pred + delta[:, :, 0])
    if space is not None:
        # Spatial fits change the coefficients of the other blocks too.
        if optional:
            baseline, _ = candidate_predictions(clin, blocks, y, tr, te)
            return np.concatenate([np.broadcast_to(baseline, np.shape(result)), np.stack(result)]), None
        return np.stack(result), None
    return np.stack(result), np.stack(terms)


def folds(rows, n, seed):
    # Bootstrap copies must stay with their original participant.
    unique = np.unique(rows)
    for a, b in KFold(n, shuffle=True, random_state=seed).split(unique):
        train = rows[np.isin(rows, unique[a])]
        test = rows[np.isin(rows, unique[b])]
        assert not np.intersect1d(train, test).size
        yield train, test


def nested(c, blocks, y, seed=SEED, space=None, rows=None, pair=None, optional=False):
    rows = np.arange(len(y)) if rows is None else rows
    nlayouts = 1 if space is None else space.shape[1]
    pred = np.full((nlayouts, len(y)), np.nan)
    terms = np.zeros(len(y))
    outer = np.zeros(len(y), int)
    picks = []
    repeat = []
    for fold, (tr, te) in enumerate(folds(rows, 5, seed)):
        loss = 0
        for a, b in folds(tr, 4, seed + fold + 1):
            yh, _ = candidate_predictions(c, blocks, y, a, b, space, optional)
            loss = loss + ((yh - y[b]) ** 2).sum(-1)
        ix = loss.argmin(0)
        yh, s = candidate_predictions(c, blocks, y, tr, te, space, optional)
        pred[:, te] = yh[ix, np.arange(nlayouts)]
        if s is not None:
            terms[te] = s[ix[0]]
        outer[te] = fold
        picks.append(ix[0])
        if pair is not None:
            mask, ab = pair
            test = te[mask[te]]
            k = kernel(c, tr, tr)
            z = sum(kernel(b, tr, tr) for b in blocks) / len(blocks)
            wc = [0.1, 1, 10][ix[0] // 4]
            wz = [0, 0.1, 1, 10][ix[0] % 4]
            alpha = np.linalg.solve(np.eye(len(tr)) + wc * k + wz * z, y[tr] - y[tr].mean())
            scores = []
            for sample in ab:
                total = 0.0
                for g, x in zip(blocks, sample, strict=True):
                    gt = g[np.ix_(tr, tr)]
                    cross = x[np.ix_(test, tr)]
                    total += (
                        wz
                        * (cross - cross.mean(1, keepdims=True) - gt.mean(0) + gt.mean())
                        @ alpha
                        / (np.trace(gt) / len(tr) - gt.mean())
                    )
                scores.append(total / len(blocks))
            assert np.allclose(np.mean(scores, axis=0), terms[test])
            left, right = scores
            repeat.append([np.mean(left - right), np.sqrt(np.mean((left - right) ** 2)), terms[test].std()])
    assert np.isfinite(pred[:, rows]).all()
    return pred[:, rows], terms if space is None else None, outer, np.array(picks), np.array(repeat)


def report(name, y, pred, ref):
    err = y - pred
    gain = (y - ref) ** 2 - err**2
    print(
        name,
        len(y),
        "MSE MAE gain median positive leave-one range",
        np.round(
            [
                np.mean(err**2),
                np.mean(abs(err)),
                gain.mean(),
                np.median(gain),
                np.mean(gain > 0),
                (gain.sum() - gain.max()) / (len(y) - 1),
                (gain.sum() - gain.min()) / (len(y) - 1),
            ],
            6,
        ),
    )
    return gain.mean()


def pls(c, xs, y):
    # PLS components are fitted on training participants only.
    def fit(tr, te):
        def norm(x):
            z = x - x[tr].mean(0)
            return z / np.linalg.norm(z[tr])

        x = np.column_stack(
            [norm((c - c[tr].mean(0)) / np.where(c[tr].std(0) > 0, c[tr].std(0), 1))] + [norm(b) for b in xs]
        )
        return np.vstack(
            [PLSRegression(n_components=k, scale=False).fit(x[tr], y[tr]).predict(x[te]).ravel() for k in [1, 2, 3, 5]]
        )

    pred = np.zeros_like(y)
    for fold, (tr, te) in enumerate(folds(np.arange(len(y)), 5, SEED)):
        loss = sum(((fit(a, b) - y[b]) ** 2).sum(1) for a, b in folds(tr, 4, SEED + fold + 1))
        pred[te] = fit(tr, te)[loss.argmin()]
    return pred


def compare(name, c, blocks, y, seed=SEED, pair=None, full=False):
    ref = nested(c, [], y, seed)[0][0]
    pred, s, fold, picks, repeat = nested(c, blocks, y, seed, pair=pair)
    if full:
        report("reference", y, ref, ref)
        print("selection", picks)
        if repeat.size:
            print("paired mean difference RMS difference SD", repeat.round(5))
    report(name, y, pred[0], ref)
    return ref, pred[0], s, fold


def secondary(labs, c, s, fold, ref, pred, y):
    for field in [WBC, FIB]:
        values = labs[field].to_numpy(float)
        valid = np.isfinite(values)
        if field == FIB:
            valid &= ~labs.flag.to_numpy()
        report(field + " subset CRP", y[valid], pred[valid], ref[valid])
        cors = []
        for f in range(5):
            ix = valid & (fold == f)
            a = np.column_stack([np.ones(ix.sum()), c[ix]])
            b = np.column_stack([s[ix], values[ix]])
            residual = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
            if np.all(residual.std(0) > 1e-12):
                cors.append((f, round(float(np.corrcoef(residual.T)[0, 1]), 4)))
        print(field, "estimable fold correlations", cors)


def primary(labs, dataset, boots):
    ids, mask, features, left, right = dataset
    labs = labs.loc[ids]
    c = labs[BASE].to_numpy(float)
    y = np.log(labs[CRP].to_numpy(float))
    xs = [features[r + "x"] for r in REGIONS]
    blocks = [gram(x) for x in xs]
    pair = (mask, [[sample[r + "x"] @ x.T for r, x in zip(REGIONS, xs, strict=True)] for sample in [left, right]])
    ref, pred, s, fold = compare("primary", c, blocks, y, pair=pair, full=True)
    secondary(labs, c, s, fold, ref, pred, y)
    report("PLS", y, pls(c, xs, y), ref)
    for seed in [101, 202, 303]:
        compare("seed " + str(seed), c, blocks, y, seed)
    for extra in [LIPIDS, [WBC]]:
        compare("adjust " + extra[0], labs[BASE + extra].to_numpy(float), blocks, y)
    for r, b in zip(REGIONS, blocks, strict=True):
        compare(r, c, [b], y)
    compare("one sample", c, [gram(left[r + "x"]) for r in REGIONS], y)
    compare("QC only added", c, [np.column_stack([features[r + "q"] for r in REGIONS])], y)
    for name, keep in [("above minimum", y > y.min()), ("pairs only", mask)]:
        compare(name, c[keep], [gram(x[keep]) for x in xs], y[keep])
    if boots:
        rng = np.random.default_rng(SEED + 2)
        gains = []
        for _ in range(boots):
            rows = rng.integers(len(y), size=len(y))
            losses = []
            for bs in [[], blocks]:
                p = nested(c, bs, y, rows=rows)[0][0]
                losses.append(np.mean((p - y[rows]) ** 2))
            gains.append(losses[0] - losses[1])
        print("descriptive bootstrap", boots, np.quantile(gains, [0.025, 0.5, 0.975]).round(6))


def spatial(labs, dataset):
    ids, _, features, _, _ = dataset
    labs = labs.loc[ids]
    c = labs[BASE].to_numpy(float)
    y = np.log(labs[CRP].to_numpy(float))
    blocks = [gram(features[r + "x"]) for r in REGIONS]
    ref, pred, _, _ = compare("matched mean", c, blocks, y, full=True)
    blocks.append(np.column_stack([features[r + "D"] for r in REGIONS]))
    dispersion = nested(c, blocks, y)[0][0]
    report("dispersion vs mean", y, dispersion, pred)
    for col in ["H", "S"]:
        space = np.stack([features[r + col] for r in REGIONS], axis=-1)
        layouts = nested(c, blocks, y, space=space)[0]
        gain = report(col + " vs dispersion", y, layouts[0], dispersion)
        report(col + " vs reference", y, layouts[0], ref)
        optional, _, _, picks, _ = nested(c, blocks, y, space=space[:, :1], optional=True)
        report(col + " optional vs dispersion", y, optional[0], dispersion)
        print("Folds retaining spatial features", sum(picks >= 12))
        shuffled = np.mean((dispersion - y) ** 2 - (layouts[1:] - y) ** 2, axis=1)
        print(
            "shuffle",
            col,
            len(shuffled),
            np.quantile(shuffled, [0.025, 0.5, 0.975]).round(6),
            "at least observed",
            sum(shuffled >= gain),
        )


def verify():
    # Direct primal ridge fit checks the dual and two-column update.
    rng = np.random.default_rng(SEED)
    c, x, h = [rng.normal(size=(30, k)) for k in [3, 45, 2]]
    y = rng.normal(size=30)
    tr, te = np.arange(20), np.arange(20, 30)
    p, _ = candidate_predictions(c, [gram(x)], y, tr, te, h[:, None, :])
    for i, w in enumerate([0, 0.1, 1, 10]):
        z = x - x[tr].mean(0)
        z = z * np.sqrt(w * len(tr)) / np.linalg.norm(z[tr])
        design = np.column_stack(
            [(c - c[tr].mean(0)) / c[tr].std(0) / np.sqrt(3), z, (h - h[tr].mean(0)) / h[tr].std(0) / np.sqrt(2)]
        )
        fit = np.linalg.lstsq(
            np.vstack([design[tr], np.eye(design.shape[1])]),
            np.r_[y[tr] - y[tr].mean(), np.zeros(design.shape[1])],
            rcond=None,
        )[0]
        np.testing.assert_allclose(p[4 + i, 0], design[te] @ fit + y[tr].mean(), atol=1e-10)
    print("Primal checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=999)
    parser.add_argument("--boots", type=int, default=200)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.draws < 1 or args.boots < 0:
        parser.error("Use positive draws and nonnegative boots.")
    verify()
    if args.verify_only:
        return
    labs = clinical()
    frame = maps(labs.index, args.draws)
    primary(labs, aggregate(frame), args.boots)
    for subset in [frame.edges > 0, frame.n == 25]:
        spatial(labs, aggregate(frame[subset]))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
