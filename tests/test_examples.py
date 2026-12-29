"""testing results of computation in example notebooks (incl. time measurements)"""

import os
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
from open_atmos_jupyter_utils import notebook_vars

from ccnact import SI

# pylint:disable=missing-function-docstring


@pytest.fixture(scope="session", name="nb_vars_basics")
@staticmethod
def variables_fixture_basics():
    return notebook_vars(
        file=Path(__file__).parent.parent / "examples" / "basics.ipynb", plot=False
    )


@pytest.fixture(scope="session", name="nb_vars_raw_state")
@staticmethod
def variables_fixture_raw_state():
    return notebook_vars(
        file=Path(__file__).parent.parent / "examples" / "raw_state.ipynb", plot=False
    )


@staticmethod
def test_raw_state_nb(nb_vars_raw_state):  # pylint:disable=unused-argument
    pass  # TODO


@pytest.mark.parametrize("var", ("s_max", "n_act"))
@staticmethod
def test_monotonic_vars(nb_vars_basics, var):
    assert all(np.diff(nb_vars_basics[var])) > 0


@pytest.mark.parametrize(
    "var, index, value",
    (
        ("s_max", 0, 1.00117),
        ("n_act", 0, 80e6),
        ("s_max", -1, 1.00421),
        ("n_act", -1, 79e7),
    ),
)
@staticmethod
def test_check_values(nb_vars_basics, var, index, value):
    np.testing.assert_approx_equal(nb_vars_basics[var][index], value, significant=5)


@pytest.mark.xfail(
    platform.system() == "Darwin" and platform.machine() == "x86_64",
    reason="GitHub workers performance seem to vary",
)
@pytest.mark.xfail("CI" not in os.environ, reason="Checking only on CI")
@pytest.mark.skipif("coverage" in sys.modules, reason="Skip during coverage runs")
@staticmethod
def test_no_regression_in_walltime(nb_vars_basics):
    assert nb_vars_basics["wall_time"] < 15 * SI.s


@staticmethod
def test_concurrent(nb_vars_basics):
    assert (
        nb_vars_basics["cpu_time"]
        >= {
            "Linux": 2.5,
            "Darwin": 0.75,
            "Windows": 1,
        }[platform.system()]
        * nb_vars_basics["wall_time"]
    )
