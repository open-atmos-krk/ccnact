"""tests involving calls to the parcel() facade function"""

import math

import numpy as np
import pytest
import scipy

from ccnact.parcel import parcel
from ccnact.physics import SI


@pytest.mark.parametrize("stop_at_s_max", (True, False))
def test_parcel(stop_at_s_max, basic_arguments, basic_2modes_args, n_stp_2modes):
    """runs the parcel() function with arbitrary parameters asserting on the
    returned values"""
    output = parcel(
        output_RH=True,
        output_n_act_stp=True,
        **basic_arguments,
        **basic_2modes_args,
        **n_stp_2modes,
        RH=0.99,
        T=300 * SI.K,
        MAC=1,
        sigma=0.072,
        dt=2,
        nt=100,
        R_v=461.5,
        l_v=2500712,
        g=9.80665,
        c_pd=1004.6,
        ρ_l=1000,
        D_v=2.5e-05,
        stop_at_s_max=stop_at_s_max,
    )
    np.testing.assert_approx_equal(actual=max(output.RH), desired=1.00203)
    np.testing.assert_approx_equal(actual=output.n_act_stp, desired=220e6)


def test_stp_vs_vol_conv(basic_arguments, basic_1mode_args, helper_args):
    """
    Checks if n_stp and n_vol alternative ways of specifying concentration
    return the same values
    """
    # arrange
    args = {**helper_args, "R_d": 287.0 * SI.J / SI.K / SI.kg}
    pressure_stp = 1013.25 * SI.hPa
    temperature_stp = (273.15 + 15) * SI.K
    ρ_stp = pressure_stp / temperature_stp / args["R_d"]

    ρ = basic_arguments["p"] / args["R_d"] / helper_args["T"]

    n_vol = 100 / SI.cm**3
    n_stp = n_vol * ρ_stp / ρ

    # act
    vol1 = parcel(
        **basic_arguments,
        **basic_1mode_args,
        **args,
        n_vol=(n_vol,),
        output_n_aer_stp=True,
    ).n_aer_stp
    vol2 = parcel(
        **basic_arguments,
        **basic_1mode_args,
        **args,
        n_stp=(n_stp,),
        output_n_aer_stp=True,
    ).n_aer_stp

    # assert
    np.testing.assert_approx_equal(vol1, vol2, significant=7)
    np.testing.assert_approx_equal(vol1, n_stp, significant=7)


def test_dry_radii_output_and_quantile_sampling_logic(
    basic_arguments, basic_1mode_args, helper_args, n_stp_1mode
):
    """Testing dry radii output"""

    # arrange
    dist = tuple(
        scipy.stats.lognorm(
            s := math.log(basic_1mode_args["gstdv"][m]),
            scale=(basic_1mode_args["meanr"][m]) / math.exp((s**2) / 2),
        )
        for m in range(len(n_stp_1mode["n_stp"]))
    )
    n_modes = len(dist)
    n_per_mode = basic_arguments["n_bins"] // n_modes
    q = (np.arange(n_per_mode) + 0.5) / n_per_mode
    r_d_init = np.concatenate(tuple(dist[m].ppf(q) for m in range(n_modes)))

    # act
    output = parcel(
        output_dry_radii=True,
        **basic_arguments,
        **basic_1mode_args,
        **n_stp_1mode,
        **helper_args,
    )

    # assert
    assert len(output.dry_radii) == len(r_d_init) == basic_arguments["n_bins"]
    np.testing.assert_array_equal(output.dry_radii, r_d_init)


def test_temperature(basic_arguments, basic_1mode_args, helper_args, n_stp_1mode):
    """
    Checks if temperature array returned by simulation, after zero time steps,
    contains two values (initial and final) equal to initially passed temperature
    """

    # Arrange
    initial_temperature = 273.15 * SI.K

    args = {
        **n_stp_1mode,
        "RH": helper_args["RH"],
        "nt": helper_args["nt"],
    }

    # Act
    output = parcel(
        output_temperature=True,
        **basic_arguments,
        **basic_1mode_args,
        **args,
        T=initial_temperature,
    )

    # assert
    assert len(output.T) == 2
    assert output.T[0] == output.T[1] == initial_temperature
