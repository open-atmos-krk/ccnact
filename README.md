# ☁️  [KISS](https://en.wikipedia.org/wiki/KISS_principle) SciPy-based [CCN](https://en.wikipedia.org/wiki/Cloud_condensation_nuclei) activation model

[![PyPI version](https://badge.fury.io/py/ccnact.svg)](https://pypi.org/project/ccnact)
[![Coverage Status](https://codecov.io/gh/open-atmos-krk/ccnact/branch/main/graph/badge.svg)](https://app.codecov.io/gh/open-atmos-krk/ccnact)    

## 📌 overview

`ccnact` is a simple, yet complete, adiabatic/hydrostatic air-parcel model implementation
based on [Arabas et al. 2026](https://doi.org/10.5194/egusphere-2026-3906).
It features moving-sectional/particle-resolved aerosol-cloud microphysics representation with:

- 🧮 integration using [SciPy's interface to LSODA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.LSODA.html) stiff ODE solver
- 📝 ODE system based on [Arabas & Shima 2017](https://doi.org/10.5194/npg-24-535-2017) (extended to polydisperse aerosol size spectrum)
- 🏁 [κ-Köhler](https://doi.org/10.5194/acp-7-1961-2007) wet radii equilibration of input dry-size spectrum with [SciPy's elementwise root finder](https://docs.scipy.org/doc/scipy/reference/optimize.elementwise.html)
- 🌪️ capability of resolving aerosol activation, deactivation, drop growth, evaporation and ripening
- 📈 mulit-modal lognormal (using [SciPy's stats routines](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html)) spectrum specification (concentration at STP)
- 🔌 portable across platforms and architectures (CI on Linux, macOS & Windows, on Intel & ARM CPUs)
- ⚙️ single-function interface allowing to modify every single constant, and returning a namedtuple with user-defined elements such as:
  - concentration of activated droplets (at STP)
  - relative humidity (saturation) along the ascent (1D array)
  - wet radii for all sections/particles (2D array)
  - time values (1D array)
- 🧩 effective interfacing options for [Matlab](https://www.mathworks.com/help/matlab/call-python-libraries.html), [IDL](https://www.nv5geospatialsoftware.com/docs/Python.html), [Julia](https://github.com/JuliaPy/PythonCall.jl), etc 
- ⚖️ unit-aware implementation using [Pint](https://pint.readthedocs.io/) (dimensional analysis enabled for tests only)
- 🚀 subsecond execution times for common parameter settings
- 🔗 [KISS design](https://en.wikipedia.org/wiki/KISS_principle): depends on [SciPy](https://scipy.org/), [NumPy](https://numpy.org/), [Pint](https://pint.readthedocs.io/) & [pint-lite](https://pypi.org/p/pint-lite) only; ~500 LOC file codebase + comprehensive unit and functional test suite

The last five points were the key motivating factors for the development -
  the project originated from a search for a simple, lightweight (in dependencies) and fast 
  CCN activation air-parcel model with concise code, automated testing and no hardcoded constants.

## 💡 example notebooks

- exploring dependence of activatied fraction and maximal supersaturation on updraft velocity:    
  [![View notebook](https://img.shields.io/static/v1?label=render%20on&logo=github&color=87ce3e&message=GitHub)](https://github.com/open-atmos-krk/ccnact/blob/main/examples/basics.ipynb) 
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/open-atmos-krk/ccnact/blob/main/examples/basics.ipynb) 
  [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/open-atmos-krk/ccnact.git/main?urlpath=lab/tree/examples/basics.ipynb)
- plotting the raw state of the model (saturation and wet radii profiles):    
  [![View notebook](https://img.shields.io/static/v1?label=render%20on&logo=github&color=87ce3e&message=GitHub)](https://github.com/open-atmos-krk/ccnact/blob/main/examples/raw_state.ipynb) 
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/open-atmos-krk/ccnact/blob/main/examples/raw_state.ipynb) 
  [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/open-atmos-krk/ccnact.git/main?urlpath=lab/tree/examples/raw_state.ipynb)


<p align="center">
    <img 
        src="https://github.com/open-atmos-krk/ccnact/releases/download/tip/raw_state.png" 
        alt="example simulation output"
    />
</p>

## 💻 notes for users

To install the package, try: `pip install ccnact`

The package consists of a single function `parcel()`,
and its parameters are described in a docstring which
can be displayed using:
```python
from ccnact import parcel
help(parcel)
```
<!-- BEGIN AUTO-GENERATED HELP -->
```text
Help on function parcel in module ccnact.parcel:

parcel(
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
    method: str = 'LSODA',
    rtol: float = 1e-05,
    sampling: str = 'quantile',
    output_time=False,
    output_n_aer_stp=False,
    output_n_act_stp=False,
    output_act_flag=False,
    output_RH=False,
    output_wet_radii=False,
    output_dry_radii=False,
    output_multiplicity=False,
    output_temperature=False,
    work_var='total pressure',
    energy_var='temperature',
    approx='R&Y'
)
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
    - `approx`: "R&Y" for Rogers and Yau approximation,  "R&W" for Rothenberg and Wang
        approximation and "no" for no approximation

```
<!-- END AUTO-GENERATED HELP -->

A minimal hello-world simulation can be run with:
```
n_act, rh, r_w, time = parcel(...)
```

Note that `ccnact` codebase includes multiple assertions aimed to
safeguard against silent sampling/numerical failures. 
One way to skip these assertions is to run Python interpretter
with the [`-O` option](https://docs.python.org/3/using/cmdline.html#cmdoption-O).

Interfacing from Matlab (using the [built-in Python bridge](https://www.mathworks.com/help/matlab/call-python-libraries.html)):
```matlab
ccnact = py.importlib.import_module('ccnact');
ccnact.parcel(pyargs(...
   'MAC', 1,...
   'n_bins', int32(100),...
   'p', 101300,...
   'T', 300,...
   'RH', .99,...
   'dt', 1,...
   'nt', int32(100),...
   'w', 2,...
   'sigma', 0.072,...
   'kappa', py.tuple({1}),...
   'meanr', py.tuple({3e-8}),...
   'gstdv', py.tuple({1.5}),...
   'n_tot', py.tuple({1e9})...
))
```

## ⚙ notes for developers

To execute the tests after checking out from git: `pip install -e .[dev]; pytest ccnact.py` 

To set-up [pre-commit](https://pre-commit.com/): `pip install pre-commit; pre-commit install`
