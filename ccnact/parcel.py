"""
the package facade: parcel() function
"""

# pylint:disable=too-many-arguments,too-many-locals

import math
from collections import namedtuple
from typing import Iterable, Optional

import numpy as np
import scipy

from ccnact.numerics import initial_condition, solve
from ccnact.physics import constants, equations
from ccnact.sampling import log_linear_sample, quantile_sample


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
    ρ_l: float = None,
    D_v: float = None,
    stop_at_s_max: bool = False,
    method: str = "LSODA",
    rtol: float = 1e-5,
    sampling: str = "quantile",
    output_time=False,
    output_n_aer_stp=False,
    output_n_act_stp=False,
    output_act_flag=False,
    output_RH=False,
    output_wet_radii=False,
    output_dry_radii=False,
    output_multiplicity=False,
    output_temperature=False,
    work_var="total pressure",
    energy_var="temperature",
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
    - if `output_multiplicity` is True: number of particles represented by a bin
        (1D array)
    - if `output_temperature` is True: temperature profile (1D float array).

    parameters:
    - `n_stp`: volume concentration (per mode) at standard temperature (T = 15℃)
        and pressure (p = 1013.25 hPa) and RH=0
    - `n_vol`: volume concentration (per mode) at temperature `T` and pressure `p`
    - `sampling`: "quantile" or "loglinear" determines the sampling method
    - `work_var`: "dry pressure" or "total pressure" to select if the hydrostatic balance
        applies to dry to total pressure
    - `energy_var`: "temperature" or "saturation" to select if the energy conservation
        is expressed in terms of temperature or saturation ratio
    """

    c, si = constants(R_d=R_d, R_v=R_v, l_v=l_v, g=g, c_pd=c_pd, ρ_l=ρ_l, D_v=D_v)

    assert work_var in ("total pressure", "dry pressure")
    assert energy_var in ("temperature", "saturation")
    eqs = equations(work_var=work_var, energy_var=energy_var)

    assert n_stp is None or n_vol is None
    if n_vol is not None:
        p_v = RH * eqs.p_vs(c, T)
        ρ_v = eqs.ρ_v(c, p_v, T)
        ρ_d = (p - p_v) / c.R_d / T
        n_stp = tuple(n * c.ρ_stp / (ρ_d + ρ_v) for n in n_vol)
        del n_vol

    assert len(kappa) == len(meanr) == len(n_stp) == len(gstdv)
    assert MAC == 1  # TODO

    _, ix, s = cfg_ccn(
        c,
        si,
        eqs,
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
        sampling=sampling,
    )
    y0 = initial_condition(eqs, c, s, ix)
    sol = solve(
        c=c,
        s=s,
        ix=ix,
        eqs=eqs,
        y0=y0,
        stop_at_s_max=stop_at_s_max,
        method=method,
        rtol=rtol,
    )

    output = {}
    r_w = eqs.r_w(c, x=sol.y[ix.x])
    q_v = s.q_t - eqs.q_l(c, s, r_w=r_w)
    ex = (
        sol.y[ix.ex] * {"temperature": si.K, "saturation": si.dimensionless}[energy_var]
    )
    T = eqs.T(c, ex=ex, e=eqs.e(c, px=sol.y[ix.px] * si.Pa, q_v=q_v))
    if output_temperature:
        output["T"] = T
    if output_wet_radii:
        output["wet_radii"] = r_w
    if output_dry_radii:
        output["dry_radii"] = s.r_d
    if output_RH:
        px = sol.y[ix.px] * si.Pa
        ρ_d = eqs.ρ_d(c, px=px, T=T, q_v=q_v)
        output["RH"] = eqs.RH(
            q_v=q_v,
            ρ_vs=eqs.ρ_v(c, p_v=eqs.p_vs(c, T=T), T=T),
            ρ_d=ρ_d,
            ex=ex,
        )
    if output_n_act_stp or output_n_aer_stp or output_act_flag:
        act = r_w > eqs.r_c(c, s, r_d=s.r_d[:, None], T=T[None, :], κ=s.κ[:, None])
        if output_n_act_stp:
            output["n_act_stp"] = act[:, -1] @ s.ξ / s.m_d * c.ρ_stp
        if output_n_aer_stp:
            output["n_aer_stp"] = ~act[:, -1] @ s.ξ / s.m_d * c.ρ_stp
        if output_act_flag:
            output["act_flag"] = act
    if output_time:
        output["time"] = sol.t * si.s
    if output_multiplicity:
        output["multiplicity"] = s.ξ
    return namedtuple("ccnact_output", output.keys())(**output)


def cfg_ccn(
    c,
    si,
    eqs,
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
    sampling="quantile",
):
    """returns a tuple of (internally used): config dict, indices namedtuple
    and setup namedtuple; the default function arguments match the setup
    used in the GMD draft"""
    if (n_per_mode := n_sd // len(kappa)) * len(kappa) != n_sd:
        raise ValueError("n_sd must be a multiple of len(kappa)")
    assert sampling in ("quantile", "loglinear")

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

    cfg["κ"] = np.concatenate(tuple(np.full(n_sd // len(kappa), k) for k in kappa))
    cfg["r_d"], cfg["ξ"] = {
        "quantile": quantile_sample,
        "loglinear": log_linear_sample,
    }[sampling](
        dist=cfg["dist"],
        n_per_mode=n_per_mode,
        norm=cfg["norm"],
    )
    assert 0.975 * sum(cfg["norm"]) < sum(cfg["ξ"]) < 1.025 * sum(cfg["norm"])

    e = RH * eqs.p_vs(c, T * si.K)
    q_t = c.ε * e / (p * si.Pa - e)
    return (
        cfg,
        namedtuple(
            "Indices",
            (
                ix := {
                    "x": slice(0, cfg["n_sd"]),
                    "px": cfg["n_sd"],
                    "ex": cfg["n_sd"] + 1,
                    "size": cfg["n_sd"] + 2,
                }
            ),
        )(**ix),
        namedtuple(
            "Setup",
            (
                s := {
                    "px_0": eqs.px(p * si.Pa, e=e),  # initial dry/total presure
                    "t_max": nt * dt * si.s,  # temporal extent
                    "q_t": q_t,  # total water
                    "e_0": e,  # initial vapour partial pressure
                    "w": w * si.m / si.s,  # updraft speed
                    "ex_0": eqs.ex(c=c, T=T * si.K, e=e),  # initial energy var
                    "κ": cfg["κ"],  # hygroscopicity
                    "σ_w": sigma * si.J / si.m**2,  # surf tension coef.
                    "m_d": cfg["Δv_m3_stp"] * si.m**3 * c.ρ_stp,
                    "r_d": cfg["r_d"] * si.m,
                    "ξ": cfg["ξ"],
                }
            ),
        )(**s),
    )
