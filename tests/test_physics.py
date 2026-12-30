"""Tests for use with pytest"""

import inspect
import math
from contextlib import nullcontext

import numpy as np
import pytest
import scipy

from ccnact.numerics import initial_condition, solve
from ccnact.parcel import cfg_ccn, parcel
from ccnact.physics import SI, DimensionalAnalysis, constants, equations, ode_rhs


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


@pytest.mark.parametrize("work_var", ("dry pressure", "total pressure"))
@pytest.mark.parametrize("energy_var", ("temperature",))
def test_ode_rhs(work_var, energy_var):
    """checks unit correctness in the ODE definition"""
    with DimensionalAnalysis():
        # Arrange
        c, si = constants()
        eqp = equations(work_var=work_var, energy_var=energy_var)
        _, ix, s = cfg_ccn(c, si, eqp)
        y = [np.nan] * ix.size
        y[ix.ex] *= si.K if energy_var == "temperature" else si.dimensionless
        y[ix.px] *= si.Pa

        # Act
        rhs = ode_rhs(None, y, [np.nan] * ix.size, eqp, c, s, ix)

        # Assert
        assert rhs[ix.ex].check(
            ("[temperature]" if energy_var == "temperature" else "1") + " / [time]"
        )
        assert rhs[ix.px].check("[pressure] / [time]")
        assert all(x.check("1 / [time]") for x in rhs[ix.x])


@pytest.mark.parametrize("work_var", ("dry pressure", "total pressure"))
@pytest.mark.parametrize("energy_var", ("temperature",))
def test_stop_cond(work_var, energy_var):
    """checks unit correctness in the stopping condition definition"""
    with DimensionalAnalysis():
        # Arrange
        c, si = constants()
        eqp = equations(work_var=work_var, energy_var=energy_var)
        _, ix, s = cfg_ccn(c, si, eqp)
        y = [np.nan] * ix.size
        y[ix.ex] *= si.K if energy_var == "temperature" else si.dimensionless
        y[ix.px] *= si.Pa

        # Act
        drh_dt = eqp.stop_cond(None, y, [np.nan] * ix.size, eqp, c, s, ix)

        # Assert
        assert drh_dt.check("1 / [time]")


def test_dimensional_analysis():
    """checks if the dimensional analysis logic throws an error on bogus addition"""
    with pytest.raises(Exception) as excinfo:
        with DimensionalAnalysis():
            c, _ = constants()
            __ = c.T_0C + c.g
    assert "Cannot convert from 'kelvin' ([temperature]) to" in str(excinfo.value)


@pytest.mark.parametrize("work_var", ("dry pressure", "total pressure"))
@pytest.mark.parametrize("energy_var", ("temperature",))
def test_case_from_the_paper(work_var, energy_var):
    """reproduces simulation from the GMD paper draft asserting on the final values"""
    c, si = constants()
    eqp = equations(work_var=work_var, energy_var=energy_var)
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

        T = eqp.T(sol.y[ix.ex]) * si.K
        r_w = eqp.r_w(c, x=sol.y[ix.x])
        q_v = s.q_t - eqp.q_l(c, s, r_w=r_w)
        rh = eqp.RH(
            q_v=q_v,
            ρ_vs=eqp.ρ_v(c, p_v=eqp.p_vs(c, T=T), T=T),
            ρ_d=eqp.ρ_d(c, px=sol.y[ix.px] * si.Pa, T=T, q_v=q_v),
        )
        r_c = eqp.r_c(c, s, r_d=s.r_d[:, None], T=T[None, :], κ=s.κ[:, None])

        n_a = (r_w[:, -1] > r_c[:, -1]) @ s.ξ / s.m_d * c.ρ_stp
        err = np.amax(s.ξ) / s.m_d * c.ρ_stp

    # assert
    assert (
        f"{min(rh):.2g~}"
        == f"{inspect.signature(cfg_ccn).parameters["RH"].default:.2g}"
    )
    assert f"{max(rh - 1):.2g~}" == "0.0016" if work_var == "dry pressure" else "0.0017"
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
        rho_l=1000,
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
