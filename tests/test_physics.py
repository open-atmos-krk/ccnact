"""Tests for use with pytest"""

import inspect
from contextlib import nullcontext

import numpy as np
import pytest
import scipy

from ccnact.numerics import initial_condition, solve
from ccnact.parcel import cfg_ccn
from ccnact.physics import DimensionalAnalysis, constants, equations, ode_rhs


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
@pytest.mark.parametrize("energy_var", ("temperature", "saturation"))
def test_ode_rhs(work_var, energy_var):
    """checks unit correctness in the ODE definition"""
    with DimensionalAnalysis():
        # Arrange
        c, si = constants()
        eqs = equations(work_var=work_var, energy_var=energy_var)
        _, ix, s = cfg_ccn(c, si, eqs)
        y = [np.nan] * ix.size
        y[ix.ex] *= si.K if energy_var == "temperature" else si.dimensionless
        y[ix.px] *= si.Pa

        # Act
        rhs = ode_rhs(None, y, [np.nan] * ix.size, eqs, c, s, ix)

        # Assert
        assert rhs[ix.ex].check(
            ("[temperature]" if energy_var == "temperature" else "1") + " / [time]"
        )
        assert rhs[ix.px].check("[pressure] / [time]")
        assert all(x.check("1 / [time]") for x in rhs[ix.x])


@pytest.mark.parametrize("work_var", ("dry pressure", "total pressure"))
@pytest.mark.parametrize("energy_var", ("temperature", "saturation"))
def test_stop_cond(work_var, energy_var):
    """checks unit correctness in the stopping condition definition"""
    with DimensionalAnalysis():
        # Arrange
        c, si = constants()
        eqs = equations(work_var=work_var, energy_var=energy_var)
        _, ix, s = cfg_ccn(c, si, eqs)
        y = [np.nan] * ix.size
        y[ix.ex] *= si.K if energy_var == "temperature" else si.dimensionless
        y[ix.px] *= si.Pa

        # Act
        drh_dt = eqs.stop_cond(None, y, [np.nan] * ix.size, eqs, c, s, ix)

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
@pytest.mark.parametrize("energy_var", ("temperature", "saturation"))
def test_case_from_the_paper(work_var, energy_var):
    """reproduces simulation from the GMD paper draft asserting on the final values"""
    # pylint: disable=too-many-locals,invalid-name
    c, si = constants()
    eqs = equations(work_var=work_var, energy_var=energy_var)
    _, ix, s = cfg_ccn(c, si, eqs)
    sol = solve(
        c=c,
        s=s,
        ix=ix,
        y0=initial_condition(eqs, c, s, ix),
        stop_at_s_max=False,
        method="LSODA",
        rtol=1e-8,
        eqs=eqs,
    )

    with DimensionalAnalysis():
        c, si = constants()
        _, ix, s = cfg_ccn(c, si, eqs)

        r_w = eqs.r_w(c, x=sol.y[ix.x])
        q_v = s.q_t - eqs.q_l(c, s, r_w=r_w)
        ex = (
            sol.y[ix.ex]
            * {"temperature": si.K, "saturation": si.dimensionless}[energy_var]
        )
        T = eqs.T(c, ex=ex, e=eqs.e(c, sol.y[ix.px] * si.Pa, q_v))
        rh = eqs.RH(
            q_v=q_v,
            ρ_vs=eqs.ρ_v(c, p_v=eqs.p_vs(c, T=T), T=T),
            ρ_d=eqs.ρ_d(c, px=sol.y[ix.px] * si.Pa, T=T, q_v=q_v),
            ex=ex,
        )
        r_c = eqs.r_c(c, s, r_d=s.r_d[:, None], T=T[None, :], κ=s.κ[:, None])

        n_a = (r_w[:, -1] > r_c[:, -1]) @ s.ξ / s.m_d * c.ρ_stp
        err = np.amax(s.ξ) / s.m_d * c.ρ_stp

    # assert
    assert (
        f"{min(rh):.2g~}"
        == f"{inspect.signature(cfg_ccn).parameters["RH"].default:.2g}"
    )
    assert f"{max(rh - 1):.2g~}" == (
        "0.0019"
        if energy_var == "saturation"
        else ("0.0016" if work_var == "dry pressure" else "0.0017")
    )
    assert f"{n_a.to(u := si.cm**-3):.4g~}" == (
        "1091 / cm ** 3" if energy_var == "temperature" else "1636 / cm ** 3"
    )
    assert f"{err.to(u):.3g~}" == "182 / cm ** 3"


@pytest.mark.parametrize("work_var", ("dry pressure", "total pressure"))
@pytest.mark.parametrize("energy_var", ("temperature", "saturation"))
def test_ex_trivia(work_var, energy_var):
    """checks if T(ex(T)) == T"""
    # pylint:disable=invalid-name
    # arrange
    with DimensionalAnalysis():
        eqs = equations(work_var=work_var, energy_var=energy_var)
        c, si = constants()
        e = np.linspace(0.001, 1, 5) * c.B80_G0
        T = (
            np.linspace(
                scipy.constants.zero_Celsius - 20, scipy.constants.zero_Celsius + 20, 5
            )
            * si.K
        )

    # act
    ex = eqs.ex(c, T, e)

    # assert
    assert all(T == eqs.T(c, ex, e))


@pytest.mark.parametrize("work_var", ("dry pressure", "total pressure"))
@pytest.mark.parametrize("energy_var", ("temperature", "saturation"))
@pytest.mark.parametrize("q_v", (0, 0.001))
def test_px_trivia(work_var, energy_var, q_v):
    """checks if e(px(e)) == e"""
    # arrange
    with DimensionalAnalysis():
        eqs = equations(work_var=work_var, energy_var=energy_var)
        c, si = constants()
        p = np.linspace(900, 1100, 5) * si.hPa
        e = p * q_v / (q_v + c.ε)

    # act
    px = eqs.px(p=p, e=e)

    # assert
    np.testing.assert_array_almost_equal(
        desired=e.magnitude, actual=eqs.e(c=c, px=px, q_v=q_v).magnitude
    )
