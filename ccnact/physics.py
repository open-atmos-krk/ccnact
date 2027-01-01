"""
constants, formulae and dimensional-analysis logic; symbol naming:
- dry-air, vapour and liquid densities: ρ_d, ρ_v, ρ_l
- vapour mass mixing ratio: q_v := ρ_v / ρ_d
- temperature, total pressure, vapour partial pressure: T, p, e
- molar masses of vapour, dry air: M_v, M_d
- specific gravity: ε = M_v / M_d
"""

# pylint: disable=too-many-arguments,too-many-positional-arguments,invalid-name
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


def constants(*, R_d=None, R_v=None, l_v=None, g=None, c_pd=None, ρ_l=None, D_v=None):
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
    ρ_l = ρ_l or 1 * si.kg / si.liter
    D_v = D_v or 0.25 * si.cm**2 / si.s

    c = namedtuple(
        "Consts",
        (
            tmp := {
                "R_d": R_d,
                "R_v": R_v,
                "ε": R_d / R_v,
                "T_0C": zero_c,
                "c_pd": c_pd,
                "l_v": l_v,
                "g": g,
                "ρ_l": ρ_l,
                "D_v": D_v,
                "ρ_stp": p_stp / R_d / (15 * si.K + zero_c),  # ICAO
                "r_0": 1 * si.nm,  # for ln(r/r_0)
                "B80_G0": 6.112 * si.hPa,
                "B80_G1": 17.67,
                "B80_G2": 243.5 * si.K,
            }
        ),
    )(**tmp)
    return c, si


def virtual_temperature(c, temperature, q_v):
    """for using dry-air equation of state for moist air"""
    return temperature * (1 + q_v / c.ε) / (1 + q_v)


def p_vs(c, T):
    """phase-equilibrium vapour pressure (solution to Clausius-Clapeyron eq.)
    for vapour-liquid interface, based on Bolton 1980 approximation
    (https://doi.org/10.1175/1520-0493(1980)108%3C1046:TCOEPT%3E2.0.CO;2)"""
    return c.B80_G0 * np.exp((c.B80_G1 * (T - c.T_0C)) / ((T - c.T_0C) + c.B80_G2))


def T_dew(c, e):
    """dewpoint temperature - the inverse of p_vs"""
    log_ratio = np.log(e / c.B80_G0)
    return c.T_0C + (c.B80_G2 * log_ratio / (c.B80_G1 - log_ratio))


def ideal_gas_density(T, p, R_spec):
    """Clapeyron's equation of state for an ideal gas, expressed
    using specific gas constant (i.e. R_spec = R / molar_mass)"""
    return p / R_spec / T


def equations(*, work_var, energy_var):
    """equations catalogue with a choice of:
    - dry or total pressure as the ODE work variable,
    - temperature or saturation as the ODE energy variable.
    """

    eqs = {
        "RH_eq": lambda c, s, r_w, r_d, T, κ: (r_w**3 - r_d**3)
        / (r_w**3 - r_d**3 * (1 - κ))
        * np.exp(2 * s.σ_w / (c.R_v * T * c.ρ_l * r_w)),
        "dpx__dt": lambda c, p, ρx: -p.w * ρx * c.g,
        "dr_w__dt": lambda c, r_w, ρ_v, ρ_o: c.D_v / c.ρ_l * (ρ_v - ρ_o) / r_w,
        "x": lambda c, r_w: np.log(r_w / c.r_0),
        "r_w": lambda c, x: c.r_0 * np.exp(x),
        "dr_w__dx": lambda r_w: r_w,
        "ρ_v": lambda c, p_v, T: ideal_gas_density(p=p_v, R_spec=c.R_v, T=T),
        "p_vs": p_vs,
        "q_l": lambda c, s, r_w: 4 / 3 * np.pi * (c.ρ_l * s.ξ @ r_w**3) / s.m_d,
        "dq_v": lambda c, s, r_w, dr_w: -4
        * np.pi
        * (s.ξ * r_w**2 @ dr_w)
        / s.m_d
        * c.ρ_l,
        "r_c": lambda c, s, r_d, T, κ: (
            3 * κ * r_d**3 / (2 * s.σ_w / (c.R_v * T * c.ρ_l))
        )
        ** 0.5,
        "ode_helper": __ode_helper,
    }

    eqs |= {
        "dry pressure": {
            "ρ_d": lambda c, px, T, q_v: ideal_gas_density(p=px, R_spec=c.R_d, T=T),
            "ρx": lambda ρ_d, q_v: ρ_d,
            "px": lambda p, e: p - e,
            "e": lambda c, px, q_v: q_v * px / c.ε,
        },
        "total pressure": {
            "ρ_d": lambda c, px, T, q_v: ideal_gas_density(
                p=px, R_spec=c.R_d, T=virtual_temperature(c, T, q_v)
            )
            / (1 + q_v),
            "ρx": lambda ρ_d, q_v: ρ_d * (1 + q_v),
            "px": lambda p, e: p,
            "e": lambda c, px, q_v: px * q_v / (q_v + c.ε),
        },
    }[work_var]

    def q1(c, T, RH):
        return ((RH * c.l_v * c.g) / (c.c_pd * c.R_v * T**2)) + RH * c.g / (c.R_d * T)

    def q2(c, T, RH, q_v):
        return RH * c.ε / (q_v * (q_v + c.ε)) + (RH * c.l_v**2) / (
            c.c_pd * c.R_v * T**2
        )

    def stop_cond_T(_, y, __, eqs, c, s, ix):
        _, _, _, dq_v__dt, T, q_v, RH = eqs.ode_helper(y, eqs, c, s, ix)
        return q1(c, T, RH) * s.w + q2(c, T=T, RH=RH, q_v=q_v) * dq_v__dt

    def stop_cond_S(_, y, __, eqs, c, s, ix):
        _, _, _, dq_v__dt, T, q_v, RH = eqs.ode_helper(y, eqs, c, s, ix)
        return eqs.dex(c, dpx__ρx=-c.g * s.w, dq_v=dq_v__dt, T=T, RH=RH, q_v=q_v)

    eqs |= {
        "temperature": {
            "RH": lambda q_v, ρ_vs, ρ_d, ex: ρ_d * q_v / ρ_vs,
            "ex": lambda c, T, e: T,
            "T": lambda c, ex, e: ex,
            "dex": lambda c, dpx__ρx, dq_v, T, RH, q_v: (dpx__ρx - dq_v * c.l_v)
            / c.c_pd,
            "stop_cond": stop_cond_T,
        },
        "saturation": {
            "RH": lambda q_v, ρ_vs, ρ_d, ex: ex,
            "ex": lambda c, T, e: e / p_vs(c, T),
            "T": lambda c, ex, e: T_dew(c, e / ex),
            "dex": lambda c, dpx__ρx, dq_v, T, RH, q_v: -q1(c, T=T, RH=RH)
            * dpx__ρx
            / c.g
            + q2(c, T=T, RH=RH, q_v=q_v) * dq_v,
            "stop_cond": stop_cond_S,
        },
    }[energy_var]

    return namedtuple(typename="Eqs", field_names=eqs.keys())(**eqs)


def ode_rhs(_, y, dy__dt, eqs, c, s, ix):
    """ODE system right-hand-side with:
    - work variable (`px`) corresponding to either dry or full air pressure,
    - energy variable (`ex`) corresponding to either temperature or saturation ratio, and
    - particle size variable (`x`) controled by an external variable transformation.

    If `px` is dry pressure, and `ex` is temperature, the system matches eq. (13)
    from Arabas & Shima 2017 (https://doi.org/10.5194/npg-24-535-2017)
    """
    ρx, r_w, dr_w__dt, dq_v__dt, T, q_v, RH = eqs.ode_helper(y, eqs, c, s, ix)
    dy__dt[ix.px] = eqs.dpx__dt(c, s, ρx=ρx)
    dy__dt[ix.x] = dr_w__dt / eqs.dr_w__dx(r_w=r_w)
    dy__dt[ix.ex] = eqs.dex(c, dpx__ρx=-c.g * s.w, dq_v=dq_v__dt, T=T, RH=RH, q_v=q_v)
    return dy__dt


def __ode_helper(y, eqs, c, s, ix):
    """common calculations for ODE solution"""
    r_w = eqs.r_w(c, x=y[ix.x])
    q_v = s.q_t - eqs.q_l(c, s, r_w=r_w)
    T = eqs.T(c, ex=y[ix.ex], e=eqs.e(c, px=y[ix.px], q_v=q_v))
    ρ_d = eqs.ρ_d(c, px=y[ix.px], T=T, q_v=q_v)
    ρ_vs = eqs.ρ_v(c, p_v=eqs.p_vs(c, T=T), T=T)
    RH = eqs.RH(ρ_vs=ρ_vs, ρ_d=ρ_d, q_v=q_v, ex=y[ix.ex])
    dr_w__dt = eqs.dr_w__dt(
        c,
        r_w=r_w,
        ρ_v=ρ_vs * RH,
        ρ_o=ρ_vs * eqs.RH_eq(c, s, r_w=r_w, r_d=s.r_d, T=T, κ=s.κ),
    )
    dq_v__dt = eqs.dq_v(c, s, r_w=r_w, dr_w=dr_w__dt)
    return eqs.ρx(ρ_d, q_v), r_w, dr_w__dt, dq_v__dt, T, q_v, RH
