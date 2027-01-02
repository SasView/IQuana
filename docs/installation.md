# Installation

IQuana needs Python 3.10 or later. It is on
[PyPI](https://pypi.org/project/iquana/):

```bash
pip install iquana
```

That installs the library and everything it needs to load data, fit, sample
and plot. Check it worked:

```bash
python -c "import iquana; print(iquana.__version__)"
```

A virtual environment keeps IQuana and its dependencies apart from other
projects. With the standard library's `venv`:

```bash
python -m venv iquana-env
source iquana-env/bin/activate      # Windows: iquana-env\Scripts\activate
pip install iquana
```

In a conda or mamba environment, install with `pip` inside the activated
environment. IQuana is not on conda-forge yet.

## Optional extras

Extras add dependencies that only some users need. Combine them with commas,
for example `pip install "iquana[notebooks,report]"`.

| Extra | Adds | Install it to |
|---|---|---|
| `notebooks` | Jupyter, ipykernel, ipywidgets | run the walkthrough notebooks |
| `report` | kaleido | write Markdown reports with a PNG figure (HTML reports need nothing extra). kaleido also needs a compatible Chrome on the machine. |
| `dev` | pytest, pytest-cov, pandas | run the test suite |
| `docs` | MkDocs and its plugins | build this documentation |

## Notebooks and example scripts

The walkthrough notebooks (`notebooks/`) and example scripts (`examples/`)
live in the repository, not in the installed package. To run them, download
or clone the repository and install the `notebooks` extra:

```bash
git clone https://github.com/SasView/IQuana.git
cd IQuana
pip install "iquana[notebooks]"
jupyter notebook notebooks/iquana_demo.ipynb
```

The example datasets in the [Example Data guide](examples.md) come with the
installed `sasdata` package, so `iquana.examples` works without the
repository.

## Installing from source

To work on IQuana itself, or to use a change that is not released yet, install
an editable copy of the repository:

```bash
git clone https://github.com/SasView/IQuana.git
cd IQuana
pip install -e ".[dev,docs]"
```

Or, with [Pixi](https://prefix.dev/), which also provides the test, lint and
notebook tasks:

```bash
git clone https://github.com/SasView/IQuana.git
cd IQuana
pixi install
pixi run test
```

The [Developer Guide](developer.md) has the rest.

## GPU or CPU

sasmodels computes models on a GPU through OpenCL when `pyopencl` is
installed and a device is found, and on the CPU otherwise. IQuana does not
install `pyopencl`. If a GPU is present but too weak for a model (some
integrated GPUs fail on large polydisperse or 2D calculations), force the CPU
by setting `SAS_OPENCL=none` before importing IQuana:

```python
import os
os.environ['SAS_OPENCL'] = 'none'

import iquana
```

## Dependencies

`pip` installs these with IQuana:

- **numpy**: numerical computing
- **scipy**: optimisation (the `'lmfit'` engine uses `scipy.optimize`)
- **plotly**: interactive plots
- **sasmodels**: the scattering models
- **sasdata**: data loading
- **bumps**: the default fitting engine and DREAM sampling
- **sinccity**: the Generic Scattering Calculator, I(q) of a PDB, GRO, SLD or
  VTK structure
- **periodictable**: the SLD calculator
