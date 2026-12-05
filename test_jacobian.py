import time

import numpy as np

from ccnact import parcel


def test_analytical_jacobian_against_scipy():
    """test analytical jacobian values against scipy jacobian"""
    # TODO: check results equivalent (up to epsilon...)
    # arrange

    # act

    # assert


def test_jacobian_execution_time(example_parameters):
    """test speedup using analytic jacobian vs none in solve_ivp function"""
    # TODO: check with Jacobian makes it faster
    # TODo check dependence on n_iters
    # arrange
    n_iters = 50
    n_warmup = 5
    times = {0: [], 2: []}

    for i in [0, 2]:
        for _ in range(n_warmup):
            parcel(**example_parameters, analytic_jacobian=i)

    # act
    for i in [0, 2]:
        for _ in range(n_iters):
            start = time.perf_counter()
            parcel(**example_parameters, analytic_jacobian=i)

            times[i].append(time.perf_counter() - start)

    speedup = np.median(times[0]) / np.median(times[2])

    expected_speedup_macos = 5.2
    print(speedup)  # FIXME it is for checking different platforms
    assert speedup > expected_speedup_macos
