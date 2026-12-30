"""state vector initialization (dry -> wet radius equilibration) and
ODE integration logic based on SciPy library routines"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize.elementwise import find_root

from ccnact.physics import ode_rhs, stop_cond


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
    root = find_root(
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


# pylint: disable=too-many-arguments
def solve(*, c, s, ix, eqp, y0, stop_at_s_max, method, rtol, analytic_jacobian=False):
    """performs time integration using SciPy's interface to LSODA"""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if analytic_jacobian:
            jac = jacobian
        else:
            jac = None
        sol = solve_ivp(
            ode_rhs,
            (0, s.t_max),
            y0,
            args=(np.empty(ix.size), eqp, c, s, ix),
            method=method,
            rtol=rtol,
            events=stop_cond if stop_at_s_max else None,
            jac=jac,
        )
    assert sol.success, sol.message
    return sol


def jacobian(
    _, y, __, e, c, s, ix, jac
):  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    """for an ODE problem y' = f(y, t) where y = {a,b,c},
    return a matrix J_{i,j} = \\partial f_i \\partial_j
    where i, j in {a,b,c}

    In this case, an (n+2) x (n+2) matrix is returned
    where n is the number of size sections, and +2
    stems from two gas state variables (e.g., T, p).

    Parameters:
        jac: placeholder for jacobian matrix calculated inside this function
    """

    ρ_d, ρ_vs, r_w, dr_w__dt, _ = e.ode_helper(y, e, c, s, ix)
    q_v = s.q_t - e.q_l(c, s, r_w=r_w)
    rh = e.RH(q_v=q_v, ρ_vs=ρ_vs, ρ_d=ρ_d)
    rh_eq = e.RH_eq(c, s, r_w, s.r_d, y[ix.T], s.κ)

    jac[ix.px, ix.px] = -s.w * c.g / c.R_d / y[ix.T]
    jac[ix.px, ix.T] = s.w * c.g * y[ix.px] / c.R_d / y[ix.T] ** 2
    jac[ix.px, ix.x] = 0

    dp_vs_dT = (  # pylint: disable=invalid-name
        e.p_vs(c, y[ix.T]) * c.B80_G1 * c.B80_G2 / (y[ix.T] - c.T_0C + c.B80_G2) ** 2
    )
    dρ_vs_dT = (  # pylint: disable=invalid-name
        dp_vs_dT / y[ix.T] - e.p_vs(c, y[ix.T]) / y[ix.T] ** 2
    ) / c.R_v  # pylint: disable=invalid-name
    drh_dpx = rh / y[ix.px]
    drh_dT = -rh * dp_vs_dT / e.p_vs(c, y[ix.T])  # pylint: disable=invalid-name
    drh_dx = -ρ_d / ρ_vs * (4 * np.pi * c.ρ_w / s.m_d) * s.ξ * r_w**3

    a = 2 * s.σ_w / (c.R_v * c.ρ_w)
    drh_eq_dT = -rh_eq * a / (y[ix.T] ** 2 * r_w)  # pylint: disable=invalid-name

    r3 = r_w**3
    rd3 = s.r_d**3

    drh_eq_dx = rh_eq * (
        3 * r3 / (r3 - rd3) - 3 * r3 / (r3 - rd3 * (1 - s.κ)) - a / (y[ix.T] * r_w)
    )

    eye = np.eye(len(r_w))
    k = c.D_v * ρ_vs / (c.ρ_w * r_w**2)
    f = dr_w__dt / r_w
    df_dx = (
        k[:, None] * (drh_dx[None, :] - eye * drh_eq_dx[:, None]) - 2 * eye * f[:, None]
    )
    df_dpx = c.D_v * ρ_vs / (c.ρ_w * r_w**2) * drh_dpx
    df_dT = (  # pylint: disable=invalid-name
        c.D_v
        / (c.ρ_w * r_w**2)
        * (dρ_vs_dT * (rh - rh_eq) + ρ_vs * (drh_dT - drh_eq_dT))
    )

    jac[ix.x, ix.x] = df_dx
    jac[ix.x, ix.px] = df_dpx
    jac[ix.x, ix.T] = df_dT

    weights = s.ξ * r_w**3
    ddq_v_dx = -4 * np.pi * c.ρ_w / s.m_d * weights @ df_dx + 3 * weights * f
    ddq_v_dpx = -4 * np.pi * c.ρ_w / s.m_d * weights @ df_dpx
    ddq_v_dT = (  # pylint: disable=invalid-name
        -4 * np.pi * c.ρ_w / s.m_d * weights @ df_dT
    )

    jac[ix.T, ix.x] = -c.l_v / c.c_pd * ddq_v_dx
    jac[ix.T, ix.px] = -c.l_v / c.c_pd * ddq_v_dpx
    jac[ix.T, ix.T] = -c.l_v / c.c_pd * ddq_v_dT
    return jac
