import time
import numpy as np
import scipy

from ccnact.numerics import initial_condition, jacobian
from ccnact.parcel import cfg_ccn, parcel
from ccnact.physics import constants, equations, ode_rhs

eqp = equations(hydrostatics="dry")
def test_analytical_jacobian_against_scipy():
    """test analytical jacobian values against scipy jacobian"""
    # arrange
    c, si = constants()
    _, ix, s = cfg_ccn(
        c,
        si,
        eqp
    )
    y0 = initial_condition(eqp, c, s, ix)

    # act
    res = scipy.differentiate.jacobian(
        lambda x: np.apply_along_axis(
            lambda y: ode_rhs(
                _, y, np.empty(shape=ix.size), eqp, c, s, ix
            ),
            axis=0,
            arr=x,
        ),
        y0,
    )
    jac_scipy = res.df
    y0 = initial_condition(eqp, c, s, ix)
    jac_our = jacobian(
        _=None,
        y=y0,
        __=np.empty(shape=ix.size),
        e=eqp,
        c=c,
        s=s,
        ix=ix,
        jac=np.empty(shape=(ix.size, ix.size)),
    )

    # assert
    np.testing.assert_allclose(jac_our, jac_scipy, rtol=0.001, atol=1e-6)


def test_jacobian_execution_time(basic_arguments, basic_1mode_args, n_stp_1mode, n_stp_2modes, basic_2modes_args, helper_args, ):
    """test speedup using analytic jacobian vs none in solve_ivp function"""
    # TODO check dependence on n_iters
    # arrange
    n_iters = 50
    n_warmup = 10
    times = {False: [], True: []}
    params = {**basic_arguments, **basic_1mode_args, **n_stp_1mode, **n_stp_2modes, **basic_2modes_args, **helper_args}
    # act
    for i in times.keys():
        for _ in range(n_warmup):
            parcel(**params, analytic_jacobian=i)
        for _ in range(n_iters):
            start = time.perf_counter()
            parcel(**params, analytic_jacobian=i)
            times[i].append(time.perf_counter() - start)

    speedup = np.min(times[False]) / np.min(times[True])
    print(speedup)
    expected_speedup = 1
    assert speedup > expected_speedup
