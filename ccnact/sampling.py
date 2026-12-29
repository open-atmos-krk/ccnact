"""sampling methods for particle size distributions"""

import numpy as np


def quantile_sample(*, dist, n_per_mode, norm):
    """samples muti-mode lognormal size distribution on `n_sd` size sections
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

    medians = tuple(d.ppf(0.5) for d in dist)

    for d in dist:
        assert d.dist.name == "lognorm"
    sigmas = tuple(np.exp(d.args[0]) for d in dist)

    r_per_mode = np.logspace(
        start=np.log10(min(medians) / (10 * min(sigmas))),
        stop=np.log10(max(medians) * 10 * max(sigmas)),
        num=n_per_mode + 1,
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
    assert 0.98 * sum(norm) < sum(ksi_all_modes) < 1.02 * sum(norm)
    return (
        np.tile(np.sqrt(r_per_mode[:-1] * r_per_mode[1:]), n_modes),
        ksi_all_modes,
    )
