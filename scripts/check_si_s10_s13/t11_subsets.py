"""Participant subsets, 1:1 matching, and permutation strata of Table S11."""
# ruff: noqa: F403, F405

from common import *


def subsets():
    cl = clinical()
    age = pd.to_numeric(cl.age_years, errors="coerce").to_numpy(float)
    sex = np.array(cl.sex.astype(str).tolist())
    has = np.isfinite(age)
    concordant = has & (sex == ssex)
    overlap = has & (age >= 42) & (age <= 76)
    matched = np.zeros(len(y), bool)
    cases, controls = np.flatnonzero(concordant & (y == 1)), np.flatnonzero(concordant & (y == 0))
    # Controls in ascending age each take the unmatched same-sex stroke participant nearest in age (at most 5 years).
    for i in controls[np.argsort(age[controls], kind="stable")]:
        free = [j for j in cases if not matched[j] and sex[j] == sex[i] and abs(age[j] - age[i]) <= 5]
        if free:
            matched[min(free, key=lambda j: (abs(age[j] - age[i]), j))] = matched[i] = True
    f = sex == "female"
    return (
        age,
        sex,
        {
            "144": has,
            "139": concordant,
            "115": overlap,
            "110": overlap & concordant,
            "fem85": has & f,
            "fem67": overlap & f,
            "match": matched,
        },
    )


def age_sex_strata(age, sex, keep):
    """Sex crossed with a split at the median age of that sex within the subset."""
    out = np.full(len(age), "", dtype=object)
    for g in set(sex[keep]):
        k = keep & (sex == g)
        out[k] = [f"{g}{int(a > np.median(age[k]))}" for a in age[k]]
    return out.astype(str)
