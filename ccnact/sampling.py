"""sampling methods for particle size distributions"""

import numpy as np


def quantile_sample(*, dist, n_per_mode, norm):
    """deterministic sampling of muti-mode lognormal size distribution on `n_sd` size sections
    with a uniform-in-multiplicity-per-mode layout, in which each mode is
    represented with `n_sd // len(dist)` super-particles"""
    q = (np.arange(n_per_mode) + 0.5) / n_per_mode
    return (
        np.concatenate(tuple(d.ppf(q) for d in dist)),
        np.concatenate(
            tuple(np.full(n_per_mode, n / n_per_mode, dtype=np.int64) for n in norm)
        ),
    )


def log_linear_sample(*, dist, n_per_mode, norm):
    """deterministic sampling with logarithmic bin layout"""
    n_modes = len(dist)

    q_min = 0.5 / n_per_mode
    q_max = 1.0 - q_min

    quantiles = tuple(
        q
        for d in dist
        for q in (d.ppf(q_min), d.ppf(q_max))
    )

    r_per_mode = np.logspace(
        start=np.log10(min(quantiles)),
        stop=np.log10(max(quantiles)),
        num=n_per_mode + 1,
        base=10,
    )
    ksi_all_modes = np.concatenate(
        tuple(
            [
                norm[m] * (dist[m].cdf(b) - dist[m].cdf(a))
                for a, b in zip(r_per_mode[:-1], r_per_mode[1:])
            ]
            for m in range(n_modes)
        )
    )
    return (
        np.tile(np.sqrt(r_per_mode[:-1] * r_per_mode[1:]), n_modes),
        ksi_all_modes,
    )
