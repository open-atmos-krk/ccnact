"""Tests for use with pytest"""

import inspect
import math
import os
import platform
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import scipy
from open_atmos_jupyter_utils import notebook_vars

from ccnact import (
    SI,
    DimensionalAnalysis,
    cfg_ccn,
    constants,
    equations,
    initial_condition,
    log_linear_sample,
    ode_rhs,
    parcel,
    solve,
    stop_cond,
)


@pytest.mark.parametrize(
    "ctx",
    (
        pytest.param(nullcontext(), id="fake units"),
        pytest.param(DimensionalAnalysis(), id="real units"),
    ),
)
def test_constants(ctx):
    """calls the constants() function with and without the unit handling"""
    with ctx:
        _ = constants()


@pytest.mark.parametrize("hydrostatics", ("dry", "moist"))
def test_ode_rhs(hydrostatics):
    """checks unit correctness in the ODE definition"""
    with DimensionalAnalysis():
        # Arrange
        c, si = constants()
        eqp = equations(hydrostatics=hydrostatics)
        _, ix, s = cfg_ccn(c, si, eqp)
        y = [np.nan] * ix.size
        y[ix.T] *= si.K
        y[ix.px] *= si.Pa

        # Act
        rhs = ode_rhs(None, y, [np.nan] * ix.size, eqp, c, s, ix)

        # Assert
        assert rhs[ix.T].check("[temperature] / [time]")
        assert rhs[ix.px].check("[pressure] / [time]")
        assert all(x.check("1 / [time]") for x in rhs[ix.x])


@pytest.mark.parametrize("hydrostatics", ("dry", "moist"))
def test_stop_cond(hydrostatics):
    """checks unit correctness in the stopping condition definition"""
    with DimensionalAnalysis():
        # Arrange
        c, si = constants()
        eqp = equations(hydrostatics=hydrostatics)
        _, ix, s = cfg_ccn(c, si, eqp)
        y = [np.nan] * ix.size
        y[ix.T] *= si.K
        y[ix.px] *= si.Pa

        # Act
        drh_dt = stop_cond(None, y, [np.nan] * ix.size, eqp, c, s, ix)

        # Assert
        assert drh_dt.check("1 / [time]")


def test_dimensional_analysis():
    """checks if the dimensional analysis logic throws an error on bogus addition"""
    with pytest.raises(Exception) as excinfo:
        with DimensionalAnalysis():
            c, _ = constants()
            __ = c.T_0C + c.g
    assert "Cannot convert from 'kelvin' ([temperature]) to" in str(excinfo.value)


@pytest.mark.parametrize("hydrostatics", ("dry", "moist"))
def test_case_from_the_paper(hydrostatics):
    """reproduces simulation from the GMD paper draft asserting on the final values"""
    c, si = constants()
    eqp = equations(hydrostatics=hydrostatics)
    _, ix, s = cfg_ccn(c, si, eqp)
    sol = solve(
        c=c,
        s=s,
        ix=ix,
        y0=initial_condition(eqp, c, s, ix),
        stop_at_s_max=False,
        method="LSODA",
        rtol=1e-5,
        eqp=eqp,
    )

    with DimensionalAnalysis():
        c, si = constants()
        _, ix, s = cfg_ccn(c, si, eqp)

        temp = sol.y[ix.T] * si.K
        r_w = eqp.r_w(c, x=sol.y[ix.x])
        q_v = s.q_t - eqp.q_l(c, s, r_w=r_w)
        rh = eqp.RH(
            q_v=q_v,
            ρ_vs=eqp.ρ_v(c, p_v=eqp.p_vs(c, T=temp), T=temp),
            ρ_d=eqp.ρ_d(c, px=sol.y[ix.px] * si.Pa, T=temp, q_v=q_v),
        )
        r_c = eqp.r_c(c, s, r_d=s.r_d[:, None], T=temp[None, :], κ=s.κ[:, None])

        n_a = (r_w[:, -1] > r_c[:, -1]) @ s.ξ / s.m_d * c.ρ_stp
        err = np.amax(s.ξ) / s.m_d * c.ρ_stp

    # assert
    assert (
        f"{min(rh):.2g~}"
        == f"{inspect.signature(cfg_ccn).parameters["RH"].default:.2g}"
    )
    assert f"{max(rh - 1):.2g~}" == "0.0016" if hydrostatics == "dry" else "0.0017"
    assert f"{n_a.to(u := si.cm**-3):.4g~}" == "1091 / cm ** 3"
    assert f"{err.to(u):.3g~}" == "182 / cm ** 3"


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
        rho_l=1,
        D_v=2.26e-05,
        stop_at_s_max=stop_at_s_max,
    )
    np.testing.assert_approx_equal(actual=max(output.RH), desired=1.00203)
    np.testing.assert_approx_equal(actual=output.n_act_stp, desired=220e6)
    np.testing.assert_approx_equal(max(output.RH), 1.002026)
    np.testing.assert_approx_equal(output.n_act_stp, 220e6)


def test_stp_vs_vol_conv(basic_arguments, basic_1mode_args, helper_args):
    """
    Checks if n_stp and n_vol alternative ways of specifying concentration
    return the same values
    """
    # arrange
    args = {**helper_args, "R_d": 287.0 * SI.J / SI.K / SI.kg}
    pressure_stp = 1013.25 * SI.hPa
    temperature_stp = (273.15 + 15) * SI.K
    rho_stp = pressure_stp / temperature_stp / args["R_d"]

    rho = basic_arguments["p"] / args["R_d"] / helper_args["T"]

    n_vol = 100 / SI.cm**3
    n_stp = n_vol * rho_stp / rho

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
        *constants(), **{**basic_2modes_args, "kappa": kappas_in}, n_sd=n_sd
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
        significant=6,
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


class TestExampleBasics:
    """testing results of computation in the notebook (incl. time measurements)"""

    # pylint:disable=missing-function-docstring

    @pytest.fixture(scope="session", name="nb_vars_basics")
    @staticmethod
    def variables_fixture_basics():
        return notebook_vars(
            file=Path(__file__).parent / "examples" / "basics.ipynb", plot=False
        )

    @pytest.fixture(scope="session", name="nb_vars_raw_state")
    @staticmethod
    def variables_fixture_raw_state():
        return notebook_vars(
            file=Path(__file__).parent / "examples" / "raw_state.ipynb", plot=False
        )

    @staticmethod
    def test_raw_state_nb(nb_vars_raw_state):
        pass  # TODO

    @pytest.mark.parametrize("var", ("s_max", "n_act"))
    @staticmethod
    def test_monotonic_vars(nb_vars_basics, var):
        assert all(np.diff(nb_vars_basics[var])) > 0

    @pytest.mark.parametrize(
        "var, index, value",
        (
            ("s_max", 0, 1.00117),
            ("n_act", 0, 80e6),
            ("s_max", -1, 1.00421),
            ("n_act", -1, 79e7),
        ),
    )
    @staticmethod
    def test_check_values(nb_vars_basics, var, index, value):
        np.testing.assert_approx_equal(nb_vars_basics[var][index], value, significant=5)

    @pytest.mark.xfail(
        platform.system() == "Darwin" and platform.machine() == "x86_64",
        reason="GitHub workers performance seem to vary",
    )
    @pytest.mark.xfail("CI" not in os.environ, reason="Checking only on CI")
    @pytest.mark.skipif("coverage" in sys.modules, reason="Skip during coverage runs")
    @staticmethod
    def test_no_regression_in_walltime(nb_vars_basics):
        assert nb_vars_basics["wall_time"] < 15 * SI.s

    @staticmethod
    def test_concurrent(nb_vars_basics):
        assert (
            nb_vars_basics["cpu_time"]
            >= {
                "Linux": 2.5,
                "Darwin": 0.75,
                "Windows": 1,
            }[platform.system()]
            * nb_vars_basics["wall_time"]
        )
