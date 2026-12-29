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
from functools import Placeholder, partial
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
    rtol: float = 1e-4,
    output_time=False,
    output_n_aer_stp=False,
    output_n_act_stp=False,
    output_act_flag=False,
    output_RH=False,
    output_wet_radii=False,
    output_dry_radii=False,
    output_temperature=False,
    analytic_jacobian=0,
):
    """runs a simulation for the given parameters and returns a tuple of:
    - concentration of droplets with r_wet>r_crit at final timestep (in metre^{-3} @ STP);
    - relative humidity (saturation) profile during the ascent (1D float array);
    - wet radii (2D float array);
    - time coordinate (1D float array);
    - activation status defined by r_w>r_c condition (2D Boolea array);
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

    assert n_stp is None or n_vol is None
    if n_vol is not None:
        p_v = RH * eqp.p_vs(c, T)
        ρ_d = eqp.ρ_d(c, p - p_v, T)
        ρ_v = eqp.ρ_v(c, p_v, T)
        n_stp = tuple(n * c.ρ_stp / (ρ_d + ρ_v) for n in n_vol)
        del n_vol

    assert len(kappa) == len(meanr) == len(n_stp) == len(gstdv)
    assert MAC == 1  # TODO

    _, ix, s = cfg_ccn(
        c,
        si,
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
        y0=y0,
        stop_at_s_max=stop_at_s_max,
        method=method,
        rtol=rtol,
        analytic_jacobian=analytic_jacobian,
    )

    output = {}
    T = sol.y[ix.T] * si.K
    r_w = eqp.r_w(c, x=sol.y[ix.x])
    if output_temperature:
        output["T"] = T
    if output_wet_radii:
        output["wet_radii"] = r_w
    if output_dry_radii:
        output["dry_radii"] = s.r_d
    if output_RH:
        p_d = sol.y[ix.p_d] * si.Pa
        output["RH"] = eqp.RH(
            q_v=s.q_t - eqp.q_l(c, s, r_w=r_w),
            ρ_vs=eqp.ρ_v(c, p_v=eqp.p_vs(c, T=T), T=T),
            ρ_d=eqp.ρ_d(c, p_d=p_d, T=T),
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
                    "p_d": cfg["n_sd"],
                    "T": cfg["n_sd"] + 1,
                    "size": cfg["n_sd"] + 2,
                }
            ),
        )(**ix),
        namedtuple(
            "Setup",
            (
                s := {
                    "p_d0": p * si.Pa - e,  # initial dry pres.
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
    ρ_d = e.ρ_d(c, p_d=y[ix.p_d], T=y[ix.T])
    ρ_vs = e.ρ_v(c, p_v=e.p_vs(c, T=y[ix.T]), T=y[ix.T])
    r_w = e.r_w(c, x=y[ix.x])
    dr_w__dt = e.dr_w__dt(
        c,
        r_w=r_w,
        ρ_v=ρ_vs * e.RH(ρ_vs=ρ_vs, ρ_d=ρ_d, q_v=s.q_t - e.q_l(c, s, r_w=r_w)),
        ρ_o=ρ_vs * e.RH_eq(c, s, r_w=r_w, r_d=s.r_d, T=y[ix.T], κ=s.κ),
    )
    dq_v__dt = e.dq_v__dt(c, s, r_w=r_w, dr_w__dt=dr_w__dt)
    return ρ_d, ρ_vs, r_w, dr_w__dt, dq_v__dt


eqp = namedtuple(
    "Eqs",
    (
        eqp := {
            "RH_eq": lambda c, s, r_w, r_d, T, κ: (r_w**3 - r_d**3)
            / (r_w**3 - r_d**3 * (1 - κ))
            * np.exp(2 * s.σ_w / (c.R_v * T * c.ρ_w * r_w)),
            "dp_d__dt": lambda c, p, ρ_d: -p.w * ρ_d * c.g,
            "dT__dt": lambda c, dp_d__dt, dq_v__dt, ρ_d: (
                dp_d__dt / ρ_d - dq_v__dt * c.l_v
            )
            / c.c_pd,
            "dr_w__dt": lambda c, r_w, ρ_v, ρ_o: c.D_v / c.ρ_w * (ρ_v - ρ_o) / r_w,
            "x": lambda c, r_w: np.log(r_w / c.r_0),
            "r_w": lambda c, x: c.r_0 * np.exp(x),
            "dr_w__dx": lambda r_w: r_w,
            "ρ_d": lambda c, p_d, T: p_d / c.R_d / T,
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
    ).keys(),
)(**eqp)


def ode_rhs(_, y, dy__dt, e, c, s, ix, __):
    """ODE system right-hand-side following eq. (13) in Arabas & Shima 2017
    (https://doi.org/10.5194/npg-24-535-2017)"""
    ρ_d, _, r_w, dr_w__dt, dq_v__dt = e.ode_helper(y, e, c, s, ix)
    dy__dt[ix.p_d] = e.dp_d__dt(c, s, ρ_d=ρ_d)
    dy__dt[ix.x] = dr_w__dt / e.dr_w__dx(r_w=r_w)
    dy__dt[ix.T] = e.dT__dt(c, dp_d__dt=dy__dt[ix.p_d], dq_v__dt=dq_v__dt, ρ_d=ρ_d)
    return dy__dt


def stop_cond(_, y, __, e, c, s, ix, ___):
    """returns the time derivative of RH, following eq. 7.22 in Rogers & Yau book;
    the value is used to detect maximal saturation stopping point"""
    ρ_d, ρ_vs, ____, _____, dq_v__dt = e.ode_helper(y, e, c, s, ix)
    q1 = (c.eps * c.l_v * c.g / c.R_d / c.c_pd / y[ix.T] - c.g / c.R_d) / y[ix.T]
    q2 = ρ_d * (
        1 / ρ_vs + c.eps * c.l_v**2 / y[ix.p_d] / y[ix.T] / c.c_pd
    )  # TODO: rho vs. rho_d; p vs. pd
    return q1 * s.w + q2 * dq_v__dt


stop_cond.terminal = True


def initial_condition(e, c, s, ix):
    """returns a state vector with wet radii in equilibrium with the dry radii"""
    cmn = {"c": c, "T": s.T_0}
    rh = e.RH(
        q_v=s.q_t,
        ρ_d=e.ρ_d(p_d=s.p_d0, **cmn),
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
    y0[ix.p_d] = s.p_d0
    y0[ix.T] = s.T_0
    y0[ix.x] = e.x(c, r_w=root.x)
    return y0


def jacobian(_, y, __, e, c, s, ix, jac):
    """for an ODE problem y' = f(y, t) where y = {a,b,c},
    return a matrix J_{i,j} = \partial f_i / \partial_j
    where i, j in {a,b,c}

    In this case, an (n+2) x (n+2) matrix is returned
    where n is the number of size sections, and +2
    stems from two gas state variables (e.g., T, p).

    Parameters:
        jac: placeholder for jacobian matrix calculated inside this function
    """

    ρ_d, ρ_vs, r_w, dr_w__dt, dq_v__dt = e.ode_helper(y, e, c, s, ix)
    q_v = s.q_t - e.q_l(c, s, r_w=r_w)
    RH = e.RH(q_v=q_v, ρ_vs=ρ_vs, ρ_d=ρ_d)
    RH_eq = e.RH_eq(c, s, r_w=r_w, r_d=s.r_d, T=y[ix.T])

    jac[ix.p_d, ix.p_d] = -s.w * c.g / c.R_d / y[ix.T]
    jac[ix.p_d, ix.T] = s.w * c.g * y[ix.p_d] / c.R_d / y[ix.T] ** 2
    jac[ix.p_d, ix.x] = 0

    dp_vs_dT = (
        e.p_vs(c, y[ix.T]) * c.B80_G1 * c.B80_G2 / (y[ix.T] - c.T_0C + c.B80_G2) ** 2
    )
    dρ_vs_dT = (dp_vs_dT / y[ix.T] - e.p_vs(c, y[ix.T]) / y[ix.T] ** 2) / c.R_v
    dRH_dp_d = RH / y[ix.p_d]
    dRH_dT = -RH * dp_vs_dT / e.p_vs(c, y[ix.T])
    dRH_dx = -ρ_d / ρ_vs * (4 * np.pi * c.ρ_w / s.m_d) * s.ξ * r_w**3

    A = 2 * s.σ_w / (c.R_v * c.ρ_w)
    dRH_eq_dT = -RH_eq * A / (y[ix.T] ** 2 * r_w)

    r3 = r_w**3
    rd3 = s.r_d**3

    dRH_eq_dx = RH_eq * (
        3 * r3 / (r3 - rd3) - 3 * r3 / (r3 - rd3 * (1 - s.κ)) - A / (y[ix.T] * r_w)
    )

    eye = np.eye(len(r_w))
    K = c.D_v * ρ_vs / (c.ρ_w * r_w**2)
    F = dr_w__dt / r_w
    dF_dx = (
        K[:, None] * (dRH_dx[None, :] - eye * dRH_eq_dx[:, None]) - 2 * eye * F[:, None]
    )
    dF_dp_d = c.D_v * ρ_vs / (c.ρ_w * r_w**2) * dRH_dp_d
    dF_dT = (
        c.D_v
        / (c.ρ_w * r_w**2)
        * (dρ_vs_dT * (RH - RH_eq) + ρ_vs * (dRH_dT - dRH_eq_dT))
    )

    jac[ix.x, ix.x] = dF_dx
    jac[ix.x, ix.p_d] = dF_dp_d
    jac[ix.x, ix.T] = dF_dT

    weights = s.ξ * r_w**3
    C = 4 * np.pi * c.ρ_w / s.m_d
    ddq_v_dx = -C * weights @ dF_dx + 3 * weights * F
    ddq_v_dp_d = -C * weights @ dF_dp_d
    ddq_v_dT = -C * weights @ dF_dT

    jac[ix.T, ix.x] = -c.l_v / c.c_pd * ddq_v_dx
    jac[ix.T, ix.p_d] = -c.l_v / c.c_pd * ddq_v_dp_d
    jac[ix.T, ix.T] = -c.l_v / c.c_pd * ddq_v_dT
    return jac


def solve(*, c, s, ix, y0, stop_at_s_max, method, rtol, analytic_jacobian=0):
    """performs time integration using SciPy's interface to LSODA"""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if analytic_jacobian:
            jac = jacobian
            placeholder = np.empty(shape=(ix.size, ix.size))
        else:
            jac = None
            placeholder = None
        sol = scipy.integrate.solve_ivp(
            ode_rhs,
            (0, s.t_max),
            y0,
            args=(
                np.empty(shape=ix.size),
                eqp,
                c,
                s,
                ix,
                placeholder,
            ),
            method=method,
            rtol=rtol,
            events=stop_cond if stop_at_s_max else None,
            jac=jac,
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
