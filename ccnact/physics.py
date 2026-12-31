"""
constants, formulae and dimensional-analysis logic
"""

# pylint: disable=too-many-arguments,too-many-positional-arguments
from collections import namedtuple

import numpy as np
import pint
import pint_lite
import scipy

PINT_SI = pint.UnitRegistry()
PLTE_SI = pint_lite.distill(PINT_SI)
SI = PLTE_SI


class DimensionalAnalysis:
    """context manager enabling true Pint unit checks in tests"""

    def __enter__(*_):  # pylint: disable=no-method-argument,no-self-argument
        global SI  # pylint: disable=global-statement
        SI = PINT_SI

    def __exit__(*_):  # pylint: disable=no-method-argument,no-self-argument
        global SI  # pylint: disable=global-statement
        SI = PLTE_SI


def constants(*, R_d=None, R_v=None, l_v=None, g=None, c_pd=None, rho_l=None, D_v=None):
    """returns a constants catalogue instantiated as a `namedtuple` with default values
    optionally replaced with values from the arguments; if run under the
    `DimensionalAnalysis` context manager, all values are instantiated as Pint quantities
    """
    si = SI

    zero_c = scipy.constants.zero_Celsius * si.K
    p_stp = 101.325 * si.kPa  # ICAO

    R_d = R_d or 287.0 * si.J / si.K / si.kg
    R_v = R_v or 461.5 * si.J / si.K / si.kg
    l_v = l_v or 2.5e6 * si.J / si.kg
    g = g or scipy.constants.g * si.m / si.s**2
    c_pd = c_pd or 1 * si.kJ / si.kg / si.K
    rho_l = rho_l or 1 * si.kg / si.liter
    D_v = D_v or 0.25 * si.cm**2 / si.s

    c = namedtuple(
        "Consts",
        (
            tmp := {
                "R_d": R_d,
                "R_v": R_v,
                "eps": R_d / R_v,
                "T_0C": zero_c,
                "c_pd": c_pd,
                "l_v": l_v,
                "g": g,
                "ρ_w": rho_l,
                "D_v": D_v,
                "ρ_stp": p_stp / R_d / (15 * si.K + zero_c),  # ICAO
                "r_0": 1 * si.nm,  # for ln(r/r_0)
                # Bolton 1980 saturation vapor pressure coeffs
                # (https://doi.org/10.1175/1520-0493(1980)108%3C1046:TCOEPT%3E2.0.CO;2)
                "B80_G0": 6.112 * si.hPa,
                "B80_G1": 17.67,
                "B80_G2": 243.5 * si.K,
            }
        ),
    )(**tmp)
    return c, si


def __ode_helper(y, e, c, s, ix):
    """common calculations for ODE solution"""
    r_w = e.r_w(c, x=y[ix.x])
    q_v = s.q_t - e.q_l(c, s, r_w=r_w)
    T = e.T(y[ix.ex])
    ρ_d = e.ρ_d(c, px=y[ix.px], T=T, q_v=q_v)
    ρ_vs = e.ρ_v(c, p_v=e.p_vs(c, T=T), T=T)
    dr_w__dt = e.dr_w__dt(
        c,
        r_w=r_w,
        ρ_v=ρ_vs * e.RH(ρ_vs=ρ_vs, ρ_d=ρ_d, q_v=q_v),
        ρ_o=ρ_vs * e.RH_eq(c, s, r_w=r_w, r_d=s.r_d, T=T, κ=s.κ),
    )
    dq_v__dt = e.dq_v__dt(c, s, r_w=r_w, dr_w__dt=dr_w__dt)
    return e.ρx(ρ_d, q_v), ρ_vs, r_w, dr_w__dt, dq_v__dt, T


def equations(*, work_var, energy_var, approx="R&Y"):
    """equations catalogue with a choice of:
    - dry or total pressure as the ODE work variable,
    - temperature or saturation as the ODE energy variable.
    """

    eqp = {
        "RH_eq": lambda c, s, r_w, r_d, T, κ: (r_w**3 - r_d**3)
        / (r_w**3 - r_d**3 * (1 - κ))
        * np.exp(2 * s.σ_w / (c.R_v * T * c.ρ_w * r_w)),
        "dpx__dt": lambda c, p, ρx: -p.w * ρx * c.g,
        "dr_w__dt": lambda c, r_w, ρ_v, ρ_o: c.D_v / c.ρ_w * (ρ_v - ρ_o) / r_w,
        "x": lambda c, r_w: np.log(r_w / c.r_0),
        "r_w": lambda c, x: c.r_0 * np.exp(x),
        "dr_w__dx": lambda r_w: r_w,
        "ρ_v": lambda c, p_v, T: p_v / c.R_v / T,
        "p_vs": lambda c, T: c.B80_G0
        * np.exp((c.B80_G1 * (T - c.T_0C)) / ((T - c.T_0C) + c.B80_G2)),
        "RH": lambda q_v, ρ_vs, ρ_d: ρ_d * q_v / ρ_vs,
        "q_l": lambda c, s, r_w: 4 / 3 * np.pi * (c.ρ_w * s.ξ @ r_w**3) / s.m_d,
        "dq_v__dt": lambda c, s, r_w, dr_w__dt: -4
        * np.pi
        * (s.ξ * r_w**2 @ dr_w__dt)
        / s.m_d
        * c.ρ_w,
        "r_c": lambda c, s, r_d, T, κ: (
            3 * κ * r_d**3 / (2 * s.σ_w / (c.R_v * T * c.ρ_w))
        )
        ** 0.5,
        "ode_helper": __ode_helper,
    }

    if approx == "R&Y":
        eqp["q1"] = (
            lambda c, T: (c.eps * c.l_v * c.g / c.R_d / c.c_pd / T - c.g / c.R_d) / T
        )
        eqp["q2"] = lambda c, T, ρx, ρ_vs, px: ρx * (
            1 / ρ_vs + c.eps * c.l_v**2 / px / T / c.c_pd
        )
    if approx == "R&W":
        M_w = 18.0 * 0.001 * SI.kg / SI.mol
        M_a = 28.9 * 0.001 * SI.kg / SI.mol
        eqp["q1"] = lambda c, T: (c.l_v * c.g / c.R_v / c.c_pd / T - c.g / c.R_d) / T
        eqp["q2"] = lambda c, T, ρx, ρ_vs, p_v, px: (
            ((p_v + px) * M_a / px / M_w) + (c.l_v**2 / c.c_pd / c.R_w / T**2)
        )

    if approx == "no":
        R = 8.314 * SI.J / SI.K / SI.kg
        M_w = 18.0 * 0.001 * SI.kg / SI.mol
        eqp["q1"] = lambda c, S, T: ((S * c.l_v * c.g) / (c.c_pd * c.R_v * T**2)) + (
            S * c.g
        ) / (R * T)
        eqp["q2"] = lambda c, S, T, p_vs, ρx, ρ_vs: (
            ((1 - ρx / (ρ_vs * M_w)) / (p_vs - 2 * S))
            + ((S * c.l_v**2) / (c.c_pd * c.R_v * T**2))
        )

    if work_var == "dry pressure":
        eqp["ρ_d"] = lambda c, px, T, q_v: px / c.R_d / T
        eqp["ρx"] = lambda ρ_d, q_v: ρ_d
        eqp["px"] = lambda p, e: p - e
    else:

        def virtual_temperature(c, temperature, q_v):
            return temperature * (1 + q_v / c.eps) / (1 + q_v)

        eqp["ρ_d"] = lambda c, px, T, q_v: (
            px / c.R_d / virtual_temperature(c, T, q_v)
        ) / (1 + q_v)
        eqp["ρx"] = lambda ρ_d, q_v: ρ_d * (1 + q_v)
        eqp["px"] = lambda p, e: p

    if energy_var == "temperature":

        def stop_cond(_, y, __, e, c, s, ix):
            """returns the time derivative of RH, following eq. 7.22 in Rogers & Yau book
            (generalised with dry/full air density choice); the value is used to detect
            maximal saturation stopping point"""
            ρx, ρ_vs, __, ___, dq_v__dt, T = e.ode_helper(y, e, c, s, ix)
            return e.q1(c, T) * s.w + e.q2(c, T, ρx, ρ_vs, y[ix.px]) * dq_v__dt

        eqp["ex"] = lambda T: T
        eqp["T"] = lambda ex: ex
        eqp["dex__dt"] = (
            lambda c, dpx__dt, dq_v__dt, ρx: (dpx__dt / ρx - dq_v__dt * c.l_v) / c.c_pd
        )
        eqp["stop_cond"] = stop_cond
    else:
        # eqp["ex"] = lambda T:
        # eqp["T"] = lambda ex:
        # eqp["dex__dt"] = lambda c, dpx__dt, dq_v__dt, ρx: (
        #    eqp.q1(c, T) * s.w + eqp.q2(T, ρx, ρ_vs, y[ix.px]) * dq_v__dt
        # )
        # eqp["stop_cond"] = drh_dt
        assert False

    eqp["stop_cond"].terminal = True

    return namedtuple(typename="Eqs", field_names=eqp.keys())(**eqp)


def ode_rhs(_, y, dy__dt, e, c, s, ix):
    """ODE system right-hand-side with:
    - work variable (`px`) corresponding to either dry or full air pressure,
    - energy variable (`ex`) corresponding to either temperature or saturation ratio, and
    - particle size variable (`x`) controled by an external variable transformation.

    If `px` is dry pressure, and `ex` is temperature, the system matches eq. (13)
    from Arabas & Shima 2017 (https://doi.org/10.5194/npg-24-535-2017)
    """
    ρx, _, r_w, dr_w__dt, dq_v__dt, __ = e.ode_helper(y, e, c, s, ix)
    dy__dt[ix.px] = e.dpx__dt(c, s, ρx=ρx)
    dy__dt[ix.x] = dr_w__dt / e.dr_w__dx(r_w=r_w)
    dy__dt[ix.ex] = e.dex__dt(c, dpx__dt=dy__dt[ix.px], dq_v__dt=dq_v__dt, ρx=ρx)
    return dy__dt
