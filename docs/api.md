# API Reference

## Module-level helpers

::: iquana.fitter.get_all_models
::: iquana.fitter.get_structure_factors

## IQuana

The main class for SANS data fitting.

::: iquana.fitter.IQuana
    options:
      show_root_heading: true
      show_source: true
      members:
        - load_data
        - set_data
        - is_2d
        - is_sesans
        - mask_ring
        - mask_box
        - mask_invalid
        - set_mask
        - reset_mask
        - get_mask
        - circular_average
        - sector_average
        - annular_average
        - plot_cuts
        - set_q_range
        - reset_q_range
        - get_q_range
        - set_resolution
        - get_resolution
        - set_weighting
        - get_weighting
        - set_model
        - set_models
        - link_params
        - unlink_params
        - get_links
        - get_components
        - set_structure_factor
        - get_structure_factor
        - remove_structure_factor
        - get_params
        - set_param
        - calculate
        - plot_model
        - compare
        - fit
        - fit_bayesian
        - get_fit_report
        - get_posterior
        - plot_results
        - plot_posterior_pairs
        - plot_param_distribution
        - plot_posterior_predictive
        - plot_param_correlations
        - plot_trace
        - fit_series
        - suggest_models
        - save_results
        - save_analysis
        - load_analysis
        - report
        - supports_polydispersity
        - get_polydisperse_parameters
        - set_pd_param
        - get_pd_param
        - enable_polydispersity
        - is_polydispersity_enabled
        - get_pd_params
        - get_varying_pd_params
        - supports_magnetism
        - get_magnetic_parameters
        - enable_magnetism
        - is_magnetism_enabled

### Composite model naming

`set_models()` exposes parameters under friendly alias names; `set_model()`
with a composite expression keeps sasmodels' canonical names. Both spellings
are accepted by `set_param()`, `link_params()`, `set_pd_param()` and
`get_pd_param()`. For `set_models('dab', 'peak_lorentz')`:

| Friendly alias (`set_models`) | Canonical name (`set_model`) |
|---|---|
| `scale`, `background` | `scale`, `background` (shared natively) |
| `dab_scale` | `A_scale` |
| `dab_cor_length` | `A_cor_length` |
| `peak_lorentz_scale` | `B_scale` |
| `peak_lorentz_peak_pos` | `B_peak_pos` |
| `peak_lorentz_peak_hwhm` | `B_peak_hwhm` |

With keyword monikers (`set_models(small='sphere', large='sphere')`) the
prefix is the moniker (`small_radius` → `A_radius`). Parameters listed in
`shared=` collapse to a single unprefixed name (`sld` → `A_sld` + `B_sld`);
their prefixed aliases remain addressable for polydispersity configuration.

## SeriesResult

Returned by `IQuana.fit_series()`: one row per dataset of a series fit. See the
[Series Fitting](series.md) guide for the workflow.

::: iquana.series_results.SeriesResult
    options:
      show_root_heading: true
      show_source: true
      members:
        - parameters
        - is_sesans
        - flagged
        - warnings
        - table
        - to_dataframe
        - save_table
        - plot
        - plot_fits
        - fitter
        - update
        - save_analysis
        - load_analysis

::: iquana.series_results.SeriesRow
    options:
      show_root_heading: true
      show_source: true
      members:
        - estimate
        - varied
        - bounds
        - usable_as_start
        - why

## ModelSuggestions

Returned by `IQuana.suggest_models()`: the candidate models, ranked, each with
its own fitted `IQuana`. See [Suggesting a Model](usage.md#suggesting-a-model)
in the User Guide.

::: iquana.suggest.ModelSuggestions
    options:
      show_root_heading: true
      show_source: true
      members:
        - best
        - format_summary
        - to_dict
        - plot

::: iquana.suggest.ModelSuggestion
    options:
      show_root_heading: true
      show_source: true
      members:
        - parameters

## MultiFitter

Simultaneous, constrained fitting of several datasets through one bumps problem.
See the [Simultaneous Fitting](multifit.md) guide for the workflow and for what
sharing, linking and constraining each mean.

::: iquana.multifit.MultiFitter
    options:
      show_root_heading: true
      show_source: true
      members:
        - add
        - add_fitter
        - remove
        - share
        - unshare
        - link_params
        - unlink_params
        - constrain
        - unconstrain
        - set_param
        - set_dataset_weight
        - get_constraints
        - get_sharing
        - get_parameter_table
        - describe
        - calculate
        - plot_model
        - fit
        - get_fit_report
        - plot_results
        - save_results
        - save_analysis
        - load_analysis

## DatasetHandle

Returned by `MultiFitter.add()` and by `fit['name']`. Configures one dataset of
a joint analysis. Deliberately a facade rather than the underlying
`IQuana`: fitting, persistence and reporting belong to the analysis as a
whole, and a child that could fit itself while enrolled in one would produce a
result nobody asked for.

::: iquana.multifit.DatasetHandle
    options:
      show_root_heading: true
      show_source: true
      members:
        - set_model
        - set_models
        - set_structure_factor
        - remove_structure_factor
        - set_param
        - set_pd_param
        - enable_polydispersity
        - link_params
        - unlink_params
        - set_q_range
        - reset_q_range
        - set_resolution
        - mask_ring
        - mask_box
        - mask_invalid
        - set_mask
        - reset_mask
        - get_mask
        - enable_magnetism
        - supports_magnetism
        - get_magnetic_parameters
        - is_magnetism_enabled
        - is_2d
        - get_params
        - get_pd_param
        - get_pd_params
        - get_polydisperse_parameters
        - get_varying_pd_params
        - get_q_range
        - get_resolution
        - get_structure_factor
        - get_components
        - get_links

## MultiFitResult

The result of a simultaneous fit. Carries the joint statistics, every
parameter with its status and uncertainty, the joint covariance over the free
parameters, and a per-dataset breakdown.

::: iquana.multi_results.MultiFitResult
    options:
      show_root_heading: true
      show_source: true
      members:
        - weighted
        - corr
        - root_parameters
        - free_parameters
        - to_dict

::: iquana.multi_results.MultiParameter
    options:
      show_root_heading: true
      show_source: true

::: iquana.multi_results.DatasetResult
    options:
      show_root_heading: true
      show_source: true
      members:
        - rms_residual
        - mean_squared_residual
        - to_dict

## MultiFitReport

Self-rendering summary returned by `MultiFitter.get_fit_report()`.

::: iquana.multi_results.MultiFitReport
    options:
      show_root_heading: true
      show_source: true
      members:
        - strongly_correlated
        - to_markdown
        - to_dict

## Constraint graph

The backend-independent parameter graph behind a simultaneous fit: which
parameters are the same quantity, which are computed from others, and how many
independent coordinates that leaves. Deliberately free of any optimizer, so the
same graph can drive other backends later.

::: iquana.modeling.constraints
    options:
      show_root_heading: true
      show_source: true
      members:
        - ParameterRef
        - ParameterDescriptor
        - ShareGroup
        - ConstraintSpec
        - ParameterClass
        - CompiledGraph
        - compile_graph
        - parse_expression
        - parse_reference
        - ConstraintError
        - ExpressionError

## FitReport

Goodness-of-fit summary returned by `IQuana.get_fit_report()`: the χ²
statistics, the parameter table, the covariance and correlation matrices, the
convergence verdict, any parameter resting on a bound, and the fit-quality
checks (`checks`). Renders itself as a table in a notebook, as plain text, and
as Markdown.

::: iquana.report.FitReport
    options:
      show_root_heading: true
      show_source: true
      members:
        - from_contract
        - corr
        - strongly_correlated
        - undetermined
        - checks
        - to_markdown
        - to_dict
        - to_json

::: iquana.report.residual_runs
    options:
      show_root_heading: true
      show_source: false

## Report

The analysis document returned by `IQuana.report()`: the settings block, the
`FitReport` tables and the fit plot, as one HTML page or Markdown document.

::: iquana.reporting.Report
    options:
      show_root_heading: true
      show_source: true
      members:
        - to_markdown
        - to_html
        - write

## PosteriorSummary

Posterior sample chain and per-parameter statistics returned by `fit_bayesian()`.

::: iquana.results.PosteriorSummary
    options:
      show_root_heading: true
      show_source: true
      members:
        - index_of
        - format_summary
        - save_posterior_csv

## PosteriorDigest

Posterior statistics without the sample chain: what an analysis loaded from a
file carries. The statistics tables render exactly as they would after a fit,
while displays that need the samples themselves raise instead of inventing them.

::: iquana.results.PosteriorDigest
    options:
      show_root_heading: true
      show_source: true
      members:
        - from_summary
        - format_summary

## data_ops

Dataset arithmetic: add, subtract, multiply and divide datasets (or a dataset
and a scalar) with propagated uncertainties, returning fit-ready `Data1D`
objects. And the 2D-to-1D averages: circular and sector averages, which return
fit-ready `Data1D` objects, and the annular average I(φ). `sesans()` builds a
SESANS dataset from arrays (see [SESANS and SEMSANS](sesans.md)).

::: iquana.data.ops
    options:
      show_root_heading: true
      show_source: true
      members:
        - load
        - add
        - subtract
        - multiply
        - divide
        - circular_average
        - sector_average
        - annular_average
        - plot_cuts
        - sesans

## AnnularAverage and AnisotropyFit

I(φ) inside a ring, from `annular_average()`, and its fit to
I = A + B·sin²(φ − φ₀). Both are exported from the package root.

::: iquana.data.averaging
    options:
      show_root_heading: true
      show_source: true
      members:
        - AnnularAverage
        - AnisotropyFit


## pr_inversion

Model-free P(r) inversion (indirect Fourier transform): recover the pair
distance distribution function from I(q), with automatic parameter
estimation and D_max exploration.

::: iquana.inversion
    options:
      show_root_heading: true
      show_source: true
      members:
        - invert
        - auto_invert
        - estimate_alpha
        - estimate_n_terms
        - explore_dmax
        - PrResult
        - DmaxScan
        - AlphaEstimate
        - NTermsEstimate
        - InsufficientDataError
        - PrEstimationError
        - DEFAULT_N_TERMS
        - DEFAULT_R_POINTS
        - REGULARIZERS
        - SASVIEW_N_REG

## modelfree

Model-free first-look analysis: Guinier, power law, Porod, Kratky and the
scattering invariant. The result types and `ModelFreeError` are also exported
from the package root.

::: iquana.modelfree
    options:
      show_root_heading: true
      show_source: true
      members:
        - guinier
        - power_law
        - porod
        - kratky
        - invariant
        - ModelFreeResult
        - ModelFreeFit
        - GuinierResult
        - PowerLawResult
        - PorodResult
        - KratkyCurve
        - InvariantResult
        - ModelFreeError

## SLD calculator and contrast

Neutron scattering length densities from `periodictable`, in the same
10⁻⁶ Å⁻² units as every SLD in IQuana and sasmodels. The functions and
result types are exported from the package root. Compounds need a density
(the polymorph matters); deuterated materials take the hydrogenous density
as `natural_density`; Cd, Sm, Eu and Gd need a `wavelength`. See
[SLD and contrast](usage.md#sld-calculator-and-contrast) in the User Guide.

::: iquana.sld_calc
    options:
      show_root_heading: true
      show_source: true
      members:
        - sld
        - sld_info
        - solvent_sld
        - contrast
        - contrast_match
        - SldInfo
        - ContrastResult
        - MatchPoint
        - SldError

## GenericScatteringCalculator and `iquana.structure`

The orientationally averaged I(q) of a real-space structure (PDB, GRO, SLD or
VTK file) by the exact Debye formula. `iquana.GenericScatteringCalculator` and
the names in `iquana.structure` are the [SincCity](https://sasview.github.io/SincCity/)
package's own objects; its [API reference](https://sasview.github.io/SincCity/)
documents them. See [Scattering from a Structure](usage.md#scattering-from-a-structure-generic-scattering-calculator)
for how a computed curve reaches a fit.

::: iquana.structure
    options:
      show_root_heading: true
      show_source: false
      members: false

## examples

Curated example datasets and a simulator for generating data.
See the [Example Data](examples.md) guide for the full collection.

::: iquana.examples
    options:
      show_root_heading: true
      show_source: true
      members:
        - list_examples
        - describe
        - get_example
        - example_path
        - load
        - load_fitter
        - simulate
        - simulate_pair
        - Example


## Console output

Methods such as `load_data`, `set_model` and `fit` report what they did through
the `iquana` logger rather than with `print`, so the running commentary can
be turned off:

```python
import iquana

iquana.set_verbosity('quiet')   # keep warnings, drop the progress messages
iquana.set_verbosity('info')    # back to the default
```

Tables you ask for explicitly - `get_params()`, `get_pd_params()`,
`examples.describe()` - are printed either way; they are the result of the call
rather than a side effect of it. The Generic Scattering Calculator's messages
go through the same logger, so `set_verbosity` covers them too.

::: iquana.console
    options:
      show_root_heading: true
      show_source: true
      members:
        - set_verbosity
        - adopt_logger

## ParameterManager

Internal class for managing model parameters and polydispersity settings.

::: iquana.modeling.parameters.ParameterManager
    options:
      show_root_heading: true
      show_source: true
      members:
        - initialize_from_kernel
        - get_param_dict
        - get_param_values
        - set_param
        - get_polydisperse_parameters
        - has_polydisperse_parameters
        - set_pd_param
        - get_pd_param
        - toggle_pd_visibility
        - is_pd_enabled
        - get_pd_params_for_fitting
        - display_pd_params

## PolydispersityManager

Internal class for managing per-parameter polydispersity state.

::: iquana.modeling.polydispersity.PolydispersityManager
    options:
      show_root_heading: true
      show_source: true
      members:
        - initialize
        - get_parameters
        - has_parameters
        - set_param
        - get_param
        - set_enabled
        - is_enabled
        - get_fitting_params
        - get_varying_params
        - display
        - backup
        - restore
        - has_backup
        - clear

## StructureFactorManager

Internal class for managing structure factor selection and parameter backup/restore.

::: iquana.modeling.structure_factor.StructureFactorManager
    options:
      show_root_heading: true
      show_source: true
      members:
        - apply
        - remove
        - backup_params
        - restore_params
        - has_backup
        - clear

::: iquana.modeling.structure_factor.default_parameter_bounds
    options:
      show_root_heading: true
      show_source: true

## Polydispersity Constants

::: iquana.modeling.polydispersity
    options:
      show_root_heading: false
      show_source: false
      members:
        - PD_DEFAULTS
        - PD_DISTRIBUTION_TYPES

Supported polydispersity distribution types:

| Type | Description |
|------|-------------|
| `gaussian` | Gaussian/normal distribution (default) |
| `rectangle` | Uniform/rectangular distribution |
| `lognormal` | Log-normal distribution |
| `schulz` | Schulz distribution (common for polymers) |
| `boltzmann` | Boltzmann distribution |
