"""tests for the particle size spectrum samplig logic"""

import math

import numpy as np
import pytest
import scipy

from ccnact.parcel import cfg_ccn
from ccnact.physics import constants, equations
from ccnact.sampling import log_linear_sample


@pytest.mark.parametrize(
    "n_sd",
    (
        pytest.param(1, marks=pytest.mark.xfail(strict=True, raises=ValueError)),
        2,
        pytest.param(3, marks=pytest.mark.xfail(strict=True, raises=ValueError)),
        100,
    ),
)
def test_quantile_sample_multiple_kappas(n_sd, basic_2modes_args):
    """
    checks how multiple kappas are handled
    """
    # arrange
    kappas_in = (0.1, 0.6)

    # act
    cfg, _, __ = cfg_ccn(
        *constants(),
        eqs=equations(work_var="dry pressure", energy_var="temperature"),
        **{**basic_2modes_args, "kappa": kappas_in},
        n_sd=n_sd,
    )
    kappas_out = cfg["κ"]

    # assert
    assert len(kappas_out) == n_sd
    assert all(
        kappas_out
        == np.concatenate(
            tuple(
                np.full(n_sd // len(kappas_in), kappas_in[m])
                for m in range(len(kappas_in))
            )
        )
    )


@pytest.mark.parametrize("n_per_mode", (2, 22, 44))
@pytest.mark.parametrize(
    "meanr, gstdv, n_stp",
    (((1e-6, 1e-5), (1.5, 1.6), (1000, 100)), ((1e-6,), (1.4,), (666,))),
)
def test_log_linear_sampling(n_per_mode, meanr, gstdv, n_stp):
    """checks for output array lengths, log-linearity of x
    and for match against input parameters"""
    # arrange
    n_sd = n_per_mode * len(n_stp)
    v_m3_stp = 1
    dist = tuple(
        scipy.stats.lognorm(  # dry CCN spectrum
            s := math.log(gstdv[m]),
            scale=(meanr[m]) / math.exp((s**2) / 2),
        )
        for m in range(len(n_stp))
    )
    norm = tuple(n_stp[m] * v_m3_stp for m in range(len(n_stp)))

    # act
    x, y = log_linear_sample(dist=dist, n_per_mode=n_per_mode, norm=norm)

    # assert
    assert len(x) == len(y) == n_sd

    for m in range(len(dist)):
        np.testing.assert_array_almost_equal(
            actual=(
                delta_log_x := np.diff(np.log(x[m * n_per_mode : (m + 1) * n_per_mode]))
            ),
            desired=delta_log_x[0],
        )

    np.testing.assert_approx_equal(
        actual=sum(y),
        desired=sum(norm),
        significant=3,
    )

    meanr_actual = np.average(x, weights=y)
    gstdv_actual = np.exp(
        np.sqrt(
            np.average(np.log(x) ** 2, weights=y)
            - np.average(np.log(x), weights=y) ** 2
        )
    )
    if len(dist) == 1:
        np.testing.assert_approx_equal(
            desired=meanr[0],
            actual=meanr_actual,
            significant=np.log(n_sd),
        )
        np.testing.assert_approx_equal(
            desired=gstdv[0],
            actual=gstdv_actual,
            significant=np.log(n_sd) / 2,
        )
    else:
        assert meanr == tuple(sorted(meanr))
        assert meanr[0] < np.average(x, weights=y) < meanr[-1]
        assert max(gstdv) < gstdv_actual < 2 * max(gstdv)
