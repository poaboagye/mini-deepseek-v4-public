"""Torch-free statistics for the analysis scripts (they run with the system python3).

paired_ci implements the Run 3 learning test as written before the run (lab notebook, 2026-11-23 15:37): the mean of
per-problem differences with a 95% bootstrap percentile interval over problems (10,000 resamples, seed 0), and a
t-interval alongside.
"""
from __future__ import annotations

import math
import random

Z_975 = 1.959963984540054


def t_quantile_975(df: int) -> float:
    """97.5% quantile of Student's t (Cornish-Fisher expansion; error < 1e-3 for df >= 10, < 1e-5 for df >= 100)."""
    z, v = Z_975, float(df)
    return (z + (z**3 + z) / (4 * v) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * v**3))


def paired_ci(diffs: list[float], resamples: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Mean of paired differences with a bootstrap percentile 95% interval and a t 95% interval."""
    n = len(diffs)
    if n == 0:
        raise ValueError("no differences")
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    half = t_quantile_975(n - 1) * sd / math.sqrt(n) if n > 1 else 0.0
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return {"n": n, "mean": mean, "sd": sd, "boot_lo": boots[int(0.025 * resamples)],
            "boot_hi": boots[int(0.975 * resamples) - 1], "t_lo": mean - half, "t_hi": mean + half}


def cluster_paired_ci(diffs: list[float], clusters: list, resamples: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Mean of paired differences with a 95% percentile interval from resampling whole clusters.

    Items in one cluster (e.g. conversations that share a first prompt) are not independent, so resampling them one by
    one understates the uncertainty (independent review, 2026-11-24: 2,000 held-out conversations had 1,109 distinct
    first prompts). Each resample draws as many clusters as there are, with replacement, and averages every item in
    them. With one item per cluster, in item order, this gives exactly paired_ci's interval (same random draws).
    """
    if len(diffs) != len(clusters) or not diffs:
        raise ValueError("need one cluster label per difference, and at least one difference")
    groups: dict = {}
    for d, c in zip(diffs, clusters):
        groups.setdefault(c, []).append(d)
    sums = [sum(v) for v in groups.values()]
    counts = [len(v) for v in groups.values()]
    k = len(sums)
    rng = random.Random(seed)
    boots = []
    for _ in range(resamples):
        total = count = 0
        for _ in range(k):
            j = rng.randrange(k)
            total += sums[j]
            count += counts[j]
        boots.append(total / count)
    boots.sort()
    return {"n": len(diffs), "clusters": k, "mean": sum(diffs) / len(diffs),
            "boot_lo": boots[int(0.025 * resamples)], "boot_hi": boots[int(0.975 * resamples) - 1]}


def wilson_interval(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k / n. Unlike the plain normal interval it stays inside [0, 1] and
    is usable at k = 0 or k = n, which small audit samples hit often."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    p, z2 = k / n, Z_975 ** 2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z_975 / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    # At k = 0 and k = n the bounds are exactly 0 and 1; floating point would give 1e-17 or 0.9999999999999999.
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def rolling_mean(values: list[float | None], window: int) -> list[float | None]:
    """Mean of the non-missing values among the last `window` entries at each position (None if all missing)."""
    out = []
    for i in range(len(values)):
        present = [v for v in values[max(0, i - window + 1):i + 1] if v is not None]
        out.append(sum(present) / len(present) if present else None)
    return out


def sign_flip_p(diffs: list[float], flips: int = 20_000, seed: int = 0) -> float:
    """Two-sided permutation p for paired differences. Under no effect each difference's sign is a coin flip, so p is
    the share of random sign flips, counting the observed signs as one, whose |sum| reaches the observed |sum|. Zero
    differences cannot change a sum and are left out (the p does not depend on them). The smallest p is
    1 / (flips + 1)."""
    nonzero = [d for d in diffs if d]
    observed = abs(sum(nonzero))
    rng = random.Random(seed)
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in nonzero)) >= observed - 1e-12 for _ in range(flips))
    return (hits + 1) / (flips + 1)


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar's exact two-sided p for paired yes/no outcomes: b and c count the pairs that changed one way and the
    other. Under no effect each change goes either way with chance 1/2, so min(b, c) is binomial(b + c, 1/2)."""
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def welch_t(a: list[float], b: list[float]) -> dict[str, float]:
    """Welch's t for mean(b) - mean(a) without assuming equal variances, with the Welch-Satterthwaite degrees of
    freedom."""
    if len(a) < 2 or len(b) < 2:
        raise ValueError("need at least two values in each group")
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa = sum((x - ma) ** 2 for x in a) / (len(a) - 1) / len(a)  # squared standard errors of the two means
    sb = sum((x - mb) ** 2 for x in b) / (len(b) - 1) / len(b)
    se = math.sqrt(sa + sb)
    if not se:
        return {"diff": mb - ma, "se": 0.0, "t": math.copysign(math.inf, mb - ma) if mb != ma else 0.0, "df": math.inf}
    df = (sa + sb) ** 2 / (sa ** 2 / (len(a) - 1) + sb ** 2 / (len(b) - 1))
    return {"diff": mb - ma, "se": se, "t": (mb - ma) / se, "df": df}


def ols_slope(xs: list[float], ys: list[float]) -> dict[str, float]:
    """The least-squares slope of ys on xs, with its standard error (residual variance on n - 2 degrees of freedom)
    and t."""
    n = len(xs)
    if n != len(ys) or n < 3:
        raise ValueError("need as many ys as xs, and at least three points")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if not sxx:
        raise ValueError("the xs are all equal")
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    residual = sum((y - my - slope * (x - mx)) ** 2 for x, y in zip(xs, ys))
    se = math.sqrt(residual / (n - 2) / sxx)
    t = slope / se if se else (math.copysign(math.inf, slope) if slope else 0.0)
    return {"slope": slope, "se": se, "t": t, "n": n}
