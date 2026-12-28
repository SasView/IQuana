![IQuana](assets/images/iquana-banner-light.png#only-light)
![IQuana](assets/images/iquana-banner-dark.png#only-dark)

A flexible, model-agnostic Python template for fitting Small-Angle Neutron Scattering (SANS) data using the SasModels library.

## Overview

IQuana provides a unified interface for analysing and fitting SANS data using different optimization engines (BUMPS, LMFit) with any model from the SasModels library. It is designed to be flexible and easy to use, allowing researchers to focus on data analysis rather than writing fitting code.

## Key Features

- **Model-Agnostic Design**: Works with any model from the SasModels library (cylinder, sphere, core_shell, etc.)
- **Custom Models**: Loads your own SasModels plugin models by path or `custom.` prefix (see [Custom Models](custom_models.md))
- **Multiple Fitting Engines**: Supports both BUMPS (default) and LMFit optimization engines
- **Flexible Data Loading**: Reads CSV, XML, and HDF5 formats via sasdata
- **User-Friendly Parameter Management**: Easy-to-use interface for setting parameter values, bounds, and fitting flags
- **Comprehensive Visualization**: Automatic plotting of data, fitted model, and residuals
- **SESANS and SEMSANS**: Fit spin-echo SANS data and reduced SEMSANS visibility ratios with the same I(Q) models (see [SESANS and SEMSANS](sesans.md))
- **Series Fitting**: Fit a whole temperature scan, kinetic run or concentration series with one configured fitter, and get the parameters against the series variable (see [Series Fitting](series.md))
- **Result Export**: Save fitted parameters and curves to CSV files
- **Scattering from a Structure**: I(q) of a PDB, GRO, SLD or VTK structure by the exact Debye formula, with a 3D view of its points, handed straight to a fit (see [Scattering from a Structure](usage.md#scattering-from-a-structure-generic-scattering-calculator) and the `notebooks/structure_calculator.ipynb` walkthrough)

## Quick Example

```python
from iquana import IQuana

# Create fitter instance
fitter = IQuana()

# Load your data
fitter.load_data('my_sans_data.csv')

# Set the model
fitter.set_model('cylinder')

# Configure parameters
fitter.set_param('radius', value=20, min=1, max=100, vary=True)

# Perform the fit
result = fitter.fit()

# Visualize results
fitter.plot_results()
```

## For AI Assistants

[llms.txt](https://sasview.github.io/IQuana/llms.txt) is an index of this
documentation, and
[llms-full.txt](https://sasview.github.io/IQuana/llms-full.txt) holds the whole
public API on one plain-text page. Give your assistant the second one when it
writes IQuana code.

## License

This project is licensed under the BSD 3-Clause License.
