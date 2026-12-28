"""
A minimal, yet complete, adiabatic parcel model with moving-sectional/particle-based
aerosol/cloud microphysics representation capturing condensation, CCN [de]activation,
ripening and evaporation.

Code based on the "Exploring Cloud Microphysics Modeling Concepts the Pythonic Way"
paper draft. Dependencies are: NumPy, SciPy, pytest and Pint (which is de-facto only
used within tests, by default all computations are done on pure floats).
"""

# pylint: disable=no-member,global-statement,too-many-arguments,too-many-locals,too-many-positional-arguments

import math
from collections import namedtuple
from importlib.metadata import PackageNotFoundError, version
from typing import Iterable, Optional

import numpy as np
import pint
import scipy
from scipy.optimize import elementwise as scipy_optimize_elementwise

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # package is not installed
    pass


def parcel(
    *,
    sigma: float = 0.072,
    kappa: Iterable[float],
    meanr: Iterable[float],
    n_stp: Optional[Iterable[float]] = None,
    n_vol: Optional[Iterable[float]] = None,
    gstdv: Iterable[float],
    MAC: float = 1,
    n_bins: float,
    RH: float,
    w: float,
    T: float,
    p: float,
    nt: int,
    dt: float = None,
    R_d: float = None,
    R_v: float = None,
    l_v: float = None,
    g: float = None,
    c_pd: float = None,
    rho_l: float = None,
    D_v: float = None,
    stop_at_s_max: bool = False,
    method: str = "LSODA",
    rtol: float = 1e-5,
    output_time=False,
    output_n_aer_stp=False,
    output_n_act_stp=False,
    output_act_flag=False,
    output_RH=False,
    output_wet_radii=False,
    output_dry_radii=False,
    output_temperature=False,
    hydrostatics="moist",
):
    """
    runs a simulation for the given parameters and returns a `namedtuple` composed
    of elements specified by the following flags (all returned values are in SI units):
    - if `output_n_act_stp` is True: volume concentration of droplets with r_wet>r_crit
        at final timestep (in metre^{-3} @ STP);
    - if `output_n_aer_stp` is True: complement of the above,
        i.e. volume concentration of unactivated particles (at STP)
    - if `output_RH` is True: relative humidity (saturation)
        profile during the ascent (1D float array);
    - if `output_wet_radii` is True: wet radii (2D float array);
    - if `output_dry_radii` is True: dry radii (1D float array, constant throughout the simulation);
    - if `output_time` is True: time coordinate (1D float array);
    - if `output_act_flag` is True: activation status defined
        by r_w>r_c condition (2D Boolean array);
    - if `output_temperature` is True: temperature profile (1D float array).

    parameters:
    - `n_stp`: volume concentration (per mode) at standard temperature (T = 15℃)
        and pressure (p = 1013.25 hPa) and RH=0
    - `n_vol`: volume concentration (per mode) at temperature `T` and pressure `p`
    """

    c, si = constants(R_d=R_d, R_v=R_v, l_v=l_v, g=g, c_pd=c_pd, rho_l=rho_l, D_v=D_v)

    assert hydrostatics in ("moist", "dry")
    eqp = equations(hydrostatics)

    assert n_stp is None or n_vol is None
    if n_vol is not None:
        p_v = RH * eqp.p_vs(c, T)
        ρ_v = eqp.ρ_v(c, p_v, T)
        ρ_d = (p - p_v) / c.R_d / T
        n_stp = tuple(n * c.ρ_stp / (ρ_d + ρ_v) for n in n_vol)
        del n_vol

    assert len(kappa) == len(meanr) == len(n_stp) == len(gstdv)
    assert MAC == 1  # TODO

    _, ix, s = cfg_ccn(
        c,
        si,
        eqp,
        w=w,
        sigma=sigma,
        RH=RH,
        T=T,
        n_sd=n_bins,
        kappa=kappa,
        meanr=meanr,
        n_stp=n_stp,
        gstdv=gstdv,
        nt=nt,
        dt=dt or 1 * si.s,
        p=p,
    )
    y0 = initial_condition(eqp, c, s, ix)
    sol = solve(
        c=c,
        s=s,
        ix=ix,
        eqp=eqp,
        y0=y0,
        stop_at_s_max=stop_at_s_max,
        method=method,
        rtol=rtol,
    )

    output = {}
    T = sol.y[ix.T] * si.K
    r_w = eqp.r_w(c, x=sol.y[ix.x])
    q_v = s.q_t - eqp.q_l(c, s, r_w=r_w)
    if output_temperature:
        output["T"] = T
    if output_wet_radii:
        output["wet_radii"] = r_w
    if output_dry_radii:
        output["dry_radii"] = s.r_d
    if output_RH:
        px = sol.y[ix.px] * si.Pa
        ρ_d = eqp.ρ_d(c, px=px, T=T, q_v=q_v)
        output["RH"] = eqp.RH(
            q_v=q_v,
            ρ_vs=eqp.ρ_v(c, p_v=eqp.p_vs(c, T=T), T=T),
            ρ_d=ρ_d,
        )
    if output_n_act_stp or output_n_aer_stp or output_act_flag:
        act = r_w > eqp.r_c(c, s, r_d=s.r_d[:, None], T=T[None, :], κ=s.κ[:, None])
        if output_n_act_stp:
            output["n_act_stp"] = act[:, -1] @ s.ξ / s.m_d * c.ρ_stp
        if output_n_aer_stp:
            output["n_aer_stp"] = ~act[:, -1] @ s.ξ / s.m_d * c.ρ_stp
        if output_act_flag:
            output["act_flag"] = act
    if output_time:
        output["time"] = sol.t * si.s
    return namedtuple("ccnact_output", output.keys())(**output)


def cfg_ccn(
    c,
    si,
    eqp,
    *,
    w=2.5,
    sigma=0.072,
    RH=0.91,
    T=300,
    p=106216,
    n_sd=44,
    meanr=(3.2e-8,),
    gstdv=(1.75,),
    n_stp=(8e9,),
    kappa=(0.7,),
    nt=150,
    dt=1,
):
    """returns a tuple of (internally used): config dict, indices namedtuple
    and setup namedtuple; the default function arguments match the setup
    used in the GMD draft"""
    v_m3_stp = 1
    cfg = {
        "dist": tuple(
            scipy.stats.lognorm(  # dry CCN spectrum
                s := math.log(gstdv[m]),
                scale=(meanr[m]) / math.exp((s**2) / 2),
            )
            for m in range(len(n_stp))
        ),
        "norm": tuple(n_stp[m] * v_m3_stp for m in range(len(n_stp))),
        "Δv_m3_stp": v_m3_stp,
        "n_sd": n_sd,
    }
    cfg["r_d"], cfg["ξ"], cfg["κ"] = quantile_sample(
        dist=cfg["dist"], n_sd=cfg["n_sd"], norm=cfg["norm"], kappa=kappa
    )
    e = RH * eqp.p_vs(c, T * si.K)
    q_t = c.eps * e / (p * si.Pa - e)
    return (
        cfg,
        namedtuple(
            "Indices",
            (
                ix := {
                    "x": slice(0, cfg["n_sd"]),
                    "px": cfg["n_sd"],
                    "T": cfg["n_sd"] + 1,
                    "size": cfg["n_sd"] + 2,
                }
            ),
        )(**ix),
        namedtuple(
            "Setup",
            (
                s := {
                    "px_0": eqp.px(p * si.Pa, e=e),  # initial dry/total presure
                    "t_max": nt * dt * si.s,  # temporal extent
                    "q_t": q_t,  # total water
                    "w": w * si.m / si.s,  # updraft speed
                    "T_0": T * si.K,  # initial temp.
                    "κ": cfg["κ"],  # hygroscopicity
                    "σ_w": sigma * si.J / si.m**2,  # surf tension coef.
                    "m_d": cfg["Δv_m3_stp"] * si.m**3 * c.ρ_stp,
                    "r_d": cfg["r_d"] * si.m,
                    "ξ": cfg["ξ"],
                }
            ),
        )(**s),
    )


def quantile_sample(*, dist, n_sd, norm, kappa):
    """samples muti-mode lognormal size distribution on `n_sd` size sections
    with a uniform-in-multiplicity-per-mode layout, in which each mode is
    represented with `n_sd // len(dist)` super-particles"""
    n_modes = len(dist)
    n_per_mode = n_sd // n_modes
    if n_per_mode * n_modes != n_sd:
        raise ValueError("n_sd must be a multiple of len(dist)")
    q = (np.arange(n_per_mode) + 0.5) / n_per_mode
    return (
        np.concatenate(tuple(dist[m].ppf(q) for m in range(n_modes))),
        np.concatenate(
            tuple(
                np.full(n_per_mode, norm[m] / n_per_mode, dtype=np.int64)
                for m in range(n_modes)
            )
        ),
        np.concatenate(tuple(np.full(n_per_mode, kappa[m]) for m in range(n_modes))),
    )


def constants(*, R_d=None, R_v=None, l_v=None, g=None, c_pd=None, rho_l=None, D_v=None):
    """returns a constants catalogue instantiated as a `nametuple` with default values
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
    rho_l = 1 * si.kg / si.liter
    D_v = 0.25 * si.cm**2 / si.s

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
    ρ_d = e.ρ_d(c, px=y[ix.px], T=y[ix.T], q_v=q_v)
    ρ_vs = e.ρ_v(c, p_v=e.p_vs(c, T=y[ix.T]), T=y[ix.T])
    dr_w__dt = e.dr_w__dt(
        c,
        r_w=r_w,
        ρ_v=ρ_vs * e.RH(ρ_vs=ρ_vs, ρ_d=ρ_d, q_v=q_v),
        ρ_o=ρ_vs * e.RH_eq(c, s, r_w=r_w, r_d=s.r_d, T=y[ix.T], κ=s.κ),
    )
    dq_v__dt = e.dq_v__dt(c, s, r_w=r_w, dr_w__dt=dr_w__dt)
    return e.ρx(ρ_d, q_v), ρ_vs, r_w, dr_w__dt, dq_v__dt


def equations(hydrostatics):
    """equations catalogue with a choice of dry or total pressure as the ODE var"""

    def virtual_temperature(c, temperature, q_v):
        return temperature * (1 + q_v / c.eps) / (1 + q_v)

    return namedtuple(
        "Eqs",
        (
            eqp := {
                "RH_eq": lambda c, s, r_w, r_d, T, κ: (r_w**3 - r_d**3)
                / (r_w**3 - r_d**3 * (1 - κ))
                * np.exp(2 * s.σ_w / (c.R_v * T * c.ρ_w * r_w)),
                "dpx__dt": lambda c, p, ρx: -p.w * ρx * c.g,
                "dT__dt": lambda c, dpx__dt, dq_v__dt, ρx: (
                    dpx__dt / ρx - dq_v__dt * c.l_v
                )
                / c.c_pd,
                "dr_w__dt": lambda c, r_w, ρ_v, ρ_o: c.D_v / c.ρ_w * (ρ_v - ρ_o) / r_w,
                "x": lambda c, r_w: np.log(r_w / c.r_0),
                "r_w": lambda c, x: c.r_0 * np.exp(x),
                "dr_w__dx": lambda r_w: r_w,
                "ρ_d": (
                    (lambda c, px, T, q_v: px / c.R_d / T)
                    if hydrostatics == "dry"
                    else (
                        lambda c, px, T, q_v: (
                            px / c.R_d / virtual_temperature(c, T, q_v)
                        )
                        / (1 + q_v)
                    )
                ),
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
                "ρx": (
                    (lambda ρ_d, q_v: ρ_d)
                    if hydrostatics == "dry"
                    else (lambda ρ_d, q_v: ρ_d * (1 + q_v))
                ),
                "px": (
                    (lambda p, e: p - e) if hydrostatics == "dry" else (lambda p, e: p)
                ),
                "ode_helper": __ode_helper,
            }
        ).keys(),
    )(**eqp)


def ode_rhs(_, y, dy__dt, e, c, s, ix):
    """ODE system right-hand-side following eq. (13) in Arabas & Shima 2017
    (https://doi.org/10.5194/npg-24-535-2017) but with dry/full air density
    choice generalised"""
    ρx, _, r_w, dr_w__dt, dq_v__dt = e.ode_helper(y, e, c, s, ix)
    dy__dt[ix.px] = e.dpx__dt(c, s, ρx=ρx)
    dy__dt[ix.x] = dr_w__dt / e.dr_w__dx(r_w=r_w)
    dy__dt[ix.T] = e.dT__dt(c, dpx__dt=dy__dt[ix.px], dq_v__dt=dq_v__dt, ρx=ρx)
    return dy__dt


def stop_cond(_, y, __, e, c, s, ix):
    """returns the time derivative of RH, following eq. 7.22 in Rogers & Yau book
    (eneralised with dry/full air density choice); the value is used to detect
    maximal saturation stopping point"""
    ρx, ρ_vs, __, ___, dq_v__dt = e.ode_helper(y, e, c, s, ix)
    q1 = (c.eps * c.l_v * c.g / c.R_d / c.c_pd / y[ix.T] - c.g / c.R_d) / y[ix.T]
    q2 = ρx * (1 / ρ_vs + c.eps * c.l_v**2 / y[ix.px] / y[ix.T] / c.c_pd)
    return q1 * s.w + q2 * dq_v__dt


stop_cond.terminal = True


def initial_condition(e, c, s, ix):
    """returns a state vector with wet radii in equilibrium with the dry radii"""
    cmn = {"c": c, "T": s.T_0}
    rh = e.RH(
        q_v=s.q_t,
        ρ_d=e.ρ_d(
            px=s.px_0, c=c, T=s.T_0, q_v=s.q_t
        ),  # NOTE ignoring water content of aerosol
        ρ_vs=e.ρ_v(p_v=e.p_vs(**cmn), **cmn),
    )
    cmn |= {"s": s}
    root = scipy_optimize_elementwise.find_root(
        lambda x, r_d, κ: rh - e.RH_eq(r_w=x, r_d=r_d, κ=κ, **cmn),
        (s.r_d, e.r_c(r_d=s.r_d, κ=s.κ, **cmn)),
        args=(s.r_d, s.κ),
    )
    assert all(root.success)

    y0 = np.empty(ix.size)
    y0[ix.px] = s.px_0
    y0[ix.T] = s.T_0
    y0[ix.x] = e.x(c, r_w=root.x)
    return y0


def solve(*, c, s, ix, eqp, y0, stop_at_s_max, method, rtol):
    """performs time integration using SciPy's interface to LSODA"""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sol = scipy.integrate.solve_ivp(
            ode_rhs,
            (0, s.t_max),
            y0,
            args=(np.empty(ix.size), eqp, c, s, ix),
            method=method,
            rtol=rtol,
            events=stop_cond if stop_at_s_max else None,
        )
    assert sol.success, sol.message
    return sol


def _fake(si_unit):
    return (1.0 * si_unit).to_base_units().magnitude


class FakeUnitRegistry:  # pylint: disable=too-few-public-methods
    """a mock of pint.UnitRegistry() with a subset of the API, but working on pure floats"""

    def __init__(self, si):
        self.dimensionless = 1.0
        for prefix in ("nano", "micro", "milli", "centi", "deci", "", "hecto", "kilo"):
            for unit in (
                "metre",
                "meter",
                "gram",
                "mole",
                "joule",
                "kelvin",
                "second",
                "minute",
                "pascal",
                "litre",
                "liter",
                "hour",
                "newton",
            ):
                self.__setattr__(prefix + unit, _fake(si.__getattr__(prefix + unit)))
                self.__setattr__(
                    prefix + unit + "s", _fake(si.__getattr__(prefix + unit + "s"))
                )

        for prefix in ("n", "u", "m", "c", "d", "", "h", "k"):
            for unit in (
                "m",
                "g",
                "mol",
                "J",
                "K",
                "s",
                "min",
                "day",
                "Pa",
                "l",
                "h",
                "bar",
                "N",
            ):
                self.__setattr__(prefix + unit, _fake(si.__getattr__(prefix + unit)))


PINT_SI = pint.UnitRegistry()
SI = FakeUnitRegistry(PINT_SI)


class DimensionalAnalysis:
    """context manager enabling true Pint unit checks"""

    def __enter__(*_):  # pylint: disable=no-method-argument,no-self-argument
        global SI
        SI = PINT_SI

    def __exit__(*_):  # pylint: disable=no-method-argument,no-self-argument
        global SI
        SI = FakeUnitRegistry(PINT_SI)
