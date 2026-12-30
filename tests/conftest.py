"""
fixture definitions for pytest
"""

import pytest

from ccnact.physics import SI


@pytest.fixture(name="basic_arguments")
def _basic_arguments():
    """
    Returns a dictionary of valid values for selected essential arguments
    """
    return {
        "w": 1 * SI.m / SI.s,
        "p": 1000 * SI.hPa,
        "n_bins": 100,
    }


@pytest.fixture(name="basic_1mode_args")
def _basic_1mode_args():
    """
    Returns a dictionary of arguments that are the same for example 1 run tests
    """
    return {
        "kappa": (0.8,),
        "meanr": (30 * SI.nm,),
        "gstdv": (1.5,),
    }


@pytest.fixture(name="n_stp_1mode")
def _n_stp_1mode():
    """Returns n_stp for single mode"""
    return {
        "n_stp": (0.5e9,),
    }


@pytest.fixture(name="n_stp_2modes")
def _n_stp_2modes():
    """Returns n_stp for two modes"""
    return {
        "n_stp": (0.5e9, 0.5e9),
    }


@pytest.fixture(name="basic_2modes_args")
def _basic_2modes_args():
    """
    Returns a dictionary of arguments that are the same example all 2-run tests
    """
    return {
        "kappa": (0.8, 0.8),
        "meanr": (3e-8, 3e-8),
        "gstdv": (1.5, 1.5),
    }


@pytest.fixture(name="helper_args")
def _helper_args():
    """
    Returns a dictionary of values that vary for one test, but stay the same for others
    """
    return {
        "T": 300 * SI.K,
        "RH": 0.0,
        "nt": 0,
    }
