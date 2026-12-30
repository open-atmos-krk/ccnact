"""
A minimal, yet complete, adiabatic parcel model with moving-sectional/particle-based
aerosol/cloud microphysics representation capturing condensation, CCN [de]activation,
ripening and evaporation.

Code based on the "Exploring Cloud Microphysics Modeling Concepts the Pythonic Way"
paper draft. Dependencies are: NumPy, SciPy, Pint and pint-lite, and pytest for tests.
"""

from importlib.metadata import PackageNotFoundError, version

from .parcel import parcel

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # package is not installed
    pass
