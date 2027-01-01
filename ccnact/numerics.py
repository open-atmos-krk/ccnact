"""state vector initialization (dry -> wet radius equilibration) and
ODE integration logic based on SciPy library routines"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize.elementwise import find_root

from ccnact.physics import ode_rhs


def initial_condition(eqs, c, s, ix):
    """returns a state vector with wet radii in equilibrium with the dry radii
    ignoring water content of aerosol"""
    cmn = {"c": c, "T": eqs.T(c=c, ex=s.ex_0, e=s.e_0)}
    rh = eqs.RH(
        q_v=s.q_t,
        ρ_d=eqs.ρ_d(px=s.px_0, **cmn, q_v=s.q_t),
        ρ_vs=eqs.ρ_v(p_v=eqs.p_vs(**cmn), **cmn),
        ex=s.ex_0,
    )
    cmn |= {"s": s}
    roots = find_root(
        lambda x, r_d, κ: rh - eqs.RH_eq(r_w=x, r_d=r_d, κ=κ, **cmn),
        (s.r_d, eqs.r_c(r_d=s.r_d, κ=s.κ, **cmn)),
        args=(s.r_d, s.κ),
    )
    if not all(roots.success):
        raise AssertionError(f"finding wet radius failed for: {
            [f"{s.r_d[i]:.2g} m" for i, ok in enumerate(roots.success) if not ok]
        }")

    y0 = np.empty(ix.size)
    y0[ix.px] = s.px_0
    y0[ix.ex] = s.ex_0
    y0[ix.x] = eqs.x(c, r_w=roots.x)
    return y0


# pylint: disable=too-many-arguments
def solve(*, c, s, ix, eqs, y0, stop_at_s_max, method, rtol):
    """performs time integration using SciPy's interface to LSODA"""
    eqs.stop_cond.terminal = True
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sol = solve_ivp(
            ode_rhs,
            (0, s.t_max),
            y0,
            args=(np.empty(ix.size), eqs, c, s, ix),
            method=method,
            rtol=rtol,
            atol=0,
            events=eqs.stop_cond if stop_at_s_max else None,
        )
    assert sol.success, sol.message
    return sol
