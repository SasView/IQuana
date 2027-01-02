# User Guide

This guide provides detailed instructions on how to use IQuana for your data analysis.

## Basic Workflow

The typical workflow involves:
1.  Loading data
2.  Selecting a model
3.  Configuring parameters
4.  Previewing the model
5.  Fitting
6.  Visualizing and saving results

### 1. Loading Data

Use `load_data` to import your SANS data. The fitter supports various formats including CSV, XML (CanSAS), and HDF5 (NXcanSAS) via the `sasdata` library.

```python
from iquana import IQuana

fitter = IQuana()
fitter.load_data('path/to/data.csv')
```

Some files contain **more than one dataset** (e.g. a CanSAS XML with several
`SASentry` blocks, or an NXcanSAS file with multiple entries). In that case
`load_data()` (and `data_ops.load()`) print a warning listing all available
datasets and load the first one. Select a specific dataset by 0-based index
or by name (title, run id, or filename):

```python
# Pick the second dataset by index
fitter.load_data('multi_dataset.xml', dataset=1)

# Or by name (title, run id, or filename)
fitter.load_data('multi_dataset.xml', dataset='beta sample')

# data_ops.load accepts the same argument
import iquana.data_ops as data_ops
sample = data_ops.load('multi_dataset.xml', dataset='beta sample')
```

### 2. Selecting a Model

You can use any model available in the [SasModels library](https://www.sasview.org/docs/user/models/index.html).

```python
# Load a cylinder model
fitter.set_model('cylinder')

# Or a sphere model
fitter.set_model('sphere')
```

### 3. Configuring Parameters

Once a model is loaded, you can inspect and modify its parameters.

```python
# View all parameters
fitter.get_params()

# Set parameter values and bounds
fitter.set_param('radius', value=20, min=10, max=50, vary=True)
fitter.set_param('length', value=400, vary=False)  # Fix this parameter
```

-   `value`: The initial guess for the parameter.
-   `min` / `max`: The lower and upper bounds for the fit.
-   `vary`: Set to `True` to fit this parameter, `False` to keep it fixed.

### 4. Previewing the Model

Check that the starting values are sane before committing to a fit. None of
these change the fitter's parameters or its fit results.

```python
import numpy as np

# Data, model at the current parameters, and residuals - no fit required
fitter.plot_model()

# The intensities themselves: on the data grid (NaN outside the fit range,
# data's own resolution applied) or on any grid, optionally smeared by dQ/Q
intensity = fitter.calculate()
smooth = fitter.calculate(q=np.geomspace(0.005, 0.5, 300), dq=0.05)

# Overlay candidate parameter sets: a one-parameter sweep, or labelled cases
fitter.compare(radius=[20, 30, 40])
fitter.compare({'current': {}, '20% polydisperse': {'radius_pd': 0.2}})
```

The goodness of fit shown by `plot_model()` is χ²/dof, the same number BUMPS
prints as "Initial χ²" at the start of a fit, and the same convention every
engine reports in `result['reduced_chisq']`. The preview is evaluated through the
active resolution mode, so it is directly comparable with the fit that follows.
It is reported as not available when the data has no `dI` column, and when the
free parameters outnumber the fitted points.

See `examples/theory_preview_example.py` for a runnable walkthrough.

### 5. Fitting

IQuana supports two fitting engines: **BUMPS** and **LMFit**.

#### Using BUMPS (Default)

BUMPS is robust and offers several optimization methods.

```python
# Default method (Nelder-Mead simplex)
result = fitter.fit(engine='bumps', method='amoeba')

# Differential Evolution
result = fitter.fit(engine='bumps', method='de')
```

#### Using LMFit

LMFit provides access to SciPy's optimization algorithms.

```python
# Default method: trust-region reflective, which keeps every parameter
# inside its min/max bounds
result = fitter.fit(engine='lmfit')

# Levenberg-Marquardt: unconstrained, ignores the bounds
result = fitter.fit(engine='lmfit', method='leastsq')

# Global search within the bounds
result = fitter.fit(engine='lmfit', method='differential_evolution')
```

| Method | Bounds | Uncertainties |
|---|---|---|
| `'least_squares'` (default) | enforced | from the Jacobian |
| `'leastsq'` | ignored; a warning names any parameter that ends outside them | from `cov_x` |
| `'differential_evolution'` | enforced; every varying parameter needs finite bounds | none |

Every varying parameter must **start** inside its bounds. Setting bounds with
`set_param(name, min=..., max=...)` leaves the value where it was, so the fit
refuses a value the new bounds exclude and names the parameter, its value and
its bounds. Move the value with `set_param(name, value=...)` or widen the
bounds. A varying parameter also needs room to move: the fit refuses bounds
that meet (`min == max`; hold such a parameter with `vary=False` instead) or
cross (`min > max`). The checks run for both engines and for
`fit_bayesian()`.

!!! warning "Changed in 0.5"
    The LMFit default method is `'least_squares'`; it was `'leastsq'`, which
    does not enforce bounds and could return parameter values outside the
    limits you set, such as a negative radius. Pass `method='leastsq'` for
    the old behaviour; it now warns when a fitted value leaves its bounds.
    A start value outside the bounds used to be accepted and is now refused
    before the fit.

#### Reading the result

Both engines return the same structure, so code written against one works
against the other:

```python
result['engine']   # 'bumps' or 'lmfit'
result['method']   # the optimization method used
result['chisq']    # raw chi-squared: sum of squared weighted residuals
result['parameters']  # one entry per model parameter
```

The goodness-of-fit block means the same thing whichever engine ran:

| Field | Meaning |
|---|---|
| `chisq` | Σ((I − I_fit)/dI)² over the fitted points: **raw**, not normalized |
| `reduced_chisq` | `chisq / dof`; not a number when `dof <= 0` |
| `n_points` | Points that took part in the fit (inside the Q range, unmasked, finite) |
| `n_free` | Parameters the optimizer varied, polydispersity widths included |
| `dof` | `n_points - n_free` |
| `converged` | `True` / `False` when the optimizer reports a verdict, `None` when it does not |
| `message` | The optimizer's own termination message |
| `weighting_note` | How the residuals were weighted, e.g. `'dI'` |
| `cov`, `cov_labels`, `cov_source` | Covariance over the varied parameters, its parameter order, and where it came from |
| `on_bounds` | `(parameter, 'min' \| 'max')` for each fitted parameter resting on a bound |

!!! warning "Changed in 0.4"
    `result['chisq']` from the bumps engine was χ²/dof before 0.4; use
    `result['reduced_chisq']`. The two engines previously disagreed: bumps
    normalized by the degrees of freedom while the LMFit engine stored the raw
    sum, so the same fit produced numbers a factor of `dof` apart. Both now
    report raw χ² in `chisq` and the normalized value in `reduced_chisq`.

Each entry in `result['parameters']` carries the same five fields:

| Field | Meaning |
|---|---|
| `value` | Fitted value, or the value the parameter was held at |
| `stderr` | Uncertainty on the value; `0.0` for a genuinely fixed parameter |
| `formatted` | Display string, e.g. `45.041(46)`, `2 (fixed)` |
| `fixed` | `False` for the parameters the optimizer varied, `True` otherwise |
| `linked_to` | Name of the parameter this one follows, or `None` |

```python
fitted = {
    name: info['value'] for name, info in result['parameters'].items() if not info['fixed']
}
```

A parameter that follows another one - through `link_params()` or
`radius_effective_mode='link_radius'` - reports its target's *fitted* value and
names that target in `linked_to`.

**It also reports its target's uncertainty.** An equality link makes the two
parameters one quantity under two names, so the follower's error is the
target's, not zero. `fixed=True` still separates the optimizer's coordinates
from everything else, but it no longer implies a zero uncertainty: read
`linked_to` to tell a follower from a genuinely fixed parameter, whose error
really is zero. A follower of a *fixed* target keeps the zero, because its
target never moved.

*Changed in 0.5.* Before, a follower reported `stderr = 0.0` and a `(linked)`
suffix in `formatted`. Analyses saved earlier are normalized on load wherever
the target's uncertainty is still in the file; where it cannot be recovered the
saved value stands rather than being invented.

#### The fit report

`get_fit_report()` returns the same information as an object that renders itself,
so a notebook cell shows a table instead of a wall of text:

```python
report = fitter.get_fit_report()
report                      # rich table in a notebook
print(report)               # plain text in a terminal
report.to_markdown()        # a string for a document or an issue comment
report.to_dict()            # JSON-safe data (non-finite values become None)
report.strongly_correlated(threshold=0.95)   # [(param_a, param_b, rho), ...]
report.checks               # [(code, message), ...]: what to look at, see below
```

The report carries a header line (model, engine, resolution, weighting), the
quality table, one row per parameter with its status (`fitted`, `fixed`,
`linked → target`, `fitted, on bound (max)`), the correlation matrix when more
than one parameter varied, a **Checks** section when one of the fit-quality
checks below fires, and the posterior summary after `fit_bayesian()`.
It is a snapshot: running another fit does not change a report already returned.
`get_fit_report()` raises if no fit has been run. `plot_model()` previews the
theory without fitting and produces no result.

#### Judging a fit

- **Reduced χ² near 1** means the residuals are the size the error bars claim.
  Much greater than 1 is a model that does not describe the data (or `dI` that
  is too small); much less than 1 usually means `dI` is too large, or that the
  model has more freedom than the data supports.
- **χ² is not comparable across resolution modes**, because smearing
  redistributes residual structure. It is also not comparable across different
  Q ranges or masks, since `n_points` changes with them.
- **A parameter on a bound** raises a warning and appears in `on_bounds`. That
  can be physically correct - a non-negative background at zero, say - so the
  warning says the estimate *may be* constrained by the limit rather than that a
  better one lies outside it. When the boundary was not intentional, widen it
  and refit.
- **Uncertainties are not rescaled.** `stderr` is √diag(`cov`) with no
  √(χ²/dof) factor, which is what both bumps and SciPy's `leastsq` report. If
  your `dI` values are relative weights rather than absolute uncertainties,
  multiply by `sqrt(result['reduced_chisq'])` yourself:

    ```python
    import math

    scale = math.sqrt(result['reduced_chisq'])
    absolute = {
        name: info['stderr'] * scale
        for name, info in result['parameters'].items()
        if not info['fixed']
    }
    ```

- **Covariance is a local, symmetric estimate.** It is unreliable at an active
  bound, and for strongly non-linear or non-identifiable models. A very large
  variance is a diagnostic worth following up, not an uncertainty to quote.
  `cov_source` says where the matrix came from: `'jacobian'` for the bumps
  point estimate and LMFit's `least_squares`, `'scipy cov_x'` for `leastsq`,
  `'posterior sample'` after `fit_bayesian()`. Differential evolution supplies
  none, and `cov` is then `None`.
- **Strong correlations** mean the data does not separate those parameters.
  `report.strongly_correlated()` lists pairs at |ρ| ≥ 0.95; fix one of them, or
  reparameterize.
- **The report checks the fit for you.** `report.checks` lists what it found
  as `(code, message)` pairs, and the report prints them under *Checks*, so they
  appear in the log after every `fit()`:

    | Code | Fires when | Usual cause |
    |---|---|---|
    | `correlated` | two fitted parameters have \|ρ\| ≥ 0.95 | `scale` and an SLD both free; size and polydispersity over a short Q range |
    | `undetermined` | a fitted parameter's uncertainty is at least its own magnitude, or is infinite | a parameter the Q range does not reach; a background that may well be zero |
    | `residual_structure` | the residuals change sign far less often than random scatter would (runs test, z ≤ −3) | the wrong model, a sloping background, the wrong resolution, or a Q range that includes a feature the model lacks |

    The checks are advice, not refusals: the fit and its result are unchanged,
    and nothing is raised as a Python warning. An empty list means none of them
    fired, not that the model is right. A parameter on a bound is left out of
    `undetermined`, because the bound warning already covers it. The residual
    check sorts the residuals by Q first, needs at least 20 points, and runs on
    1D and SESANS data only: the pixels of a 2D image are not neighbours in
    storage order. `report.undetermined()` and `report.residual_runs` (the
    numbers of the runs test) give the details; the thresholds are
    `iquana.report.UNDETERMINED_RELATIVE_ERROR` and
    `iquana.report.RESIDUAL_RUNS_Z`. `MultiFitter`'s report does not run them.
- **Convergence is `None` on the bumps engine.** bumps reports success for every
  fit regardless of the outcome, so there is no verdict to pass on; the message
  carries the iteration count and the configured maximum instead.

### 6. Visualization and Export

After fitting, you can plot the results and save them.

```python
# Plot data, fit, and residuals
fitter.plot_results(show_residuals=True, log_scale=True)

# Save results to CSV
fitter.save_results('fit_results.csv')
```

`plot_results` returns the plotly figure. In scripts it opens the plot
automatically; in Jupyter notebooks the returned figure is rendered by the
notebook itself, so the plot appears exactly once. Pass `show=True` or
`show=False` to override this behaviour.

Error bars are drawn from the `dI` column (vertical) and, when present, the
`dQ` resolution column (horizontal). Columnar text/CSV files are read in the
order `Q, I, dI, dQ`. If your file stores `dQ` in the third column, it will
be misinterpreted as `dI`. The summary printed by `load_data()` shows which
columns were detected.

### 7. Saving and sharing an analysis

`save_results()` writes the *outcome* of a fit. `save_analysis()` writes how the
fit was set up, so the analysis can be reproduced later or by someone else:

```python
fitter.save_analysis('silica_35C.json')

fitter = IQuana.load_analysis('silica_35C.json')
fitter.plot_results()      # the saved result, no refit needed
```

The file is JSON, so it is readable, reviewable in a pull request, and safe to
accept from a collaborator. It records the model expression and its component
names, every parameter value, bound and vary flag, polydispersity, links, the
structure factor, the resolution mode and the Q range. It does not record
fitted curves or posterior sample chains; the covariance matrix, being small
and useful, is kept. Data from a file is recorded by its path; a dataset given
with `set_data()` (a `data_ops` result, a simulated or computed curve) has no
file, so its arrays are written into the analysis.

**Saving and loading guarantee the configuration, not a refit.** A restored
fitter is identical in setup and produces the same theory, residuals and fit
index as the one that was saved. Calling `fit()` afterwards runs a fresh
optimization with the current API defaults, because the file records the engine
and method but not the iteration budget, random seed or starting point, and
several optimizers are not deterministic.

#### The result is saved only while it still describes the setup

Changing a parameter, the Q range, the resolution or the data does not clear
the last fit result. Saving both together would pair a χ² with a configuration
that never produced it, so `save_analysis()` compares the two and leaves the
result out when they disagree:

```
✓ Analysis saved to silica_35C.json
  Fit result NOT included: the model or its parameters changed after the fit
```

The setup is still written, so nothing is lost. Fit before you save, or save
before you experiment. The same check runs on load: an analysis opened against
different data restores the configuration and reports that the result was not
restored.

#### Finding the data again

The path to the data file is recorded twice, relative to the analysis file and
absolute, so moving both together to another machine still works. An
in-memory dataset reloads from the arrays stored in the file. Supply another
dataset with `data=`:

```python
# A different sample, same model setup
fitter = IQuana.load_analysis('silica_35C.json', data='silica_45C.dat')

# An in-memory dataset or a computed curve in place of the stored one
fitter = IQuana.load_analysis('difference.json', data=data_ops.subtract(a, b))
```

An analysis saved by IQuana 0.5 or earlier (schema version 2) holds no arrays,
so an in-memory dataset still has to be passed with `data=`.

An analysis of an in-memory dataset contains that dataset: the measured or
derived intensities are written into the file, so sharing the file shares the
data.

An analysis saved with `include_result=False` is a template: a configured model
with no sample-specific outcome, ready to apply to the next dataset. A template
never embeds arrays, so loading a template of in-memory data needs `data=`.

!!! note "Custom models"
    By default only models built into sasmodels are loaded. Loading a
    `custom.<name>` expression imports a plugin module named by the file, which
    is code execution chosen by whoever wrote it, so it needs
    `load_analysis(path, allow_custom_models=True)`.

#### Reports

`report()` renders one document holding the settings, the fit tables and the
plot:

```python
fitter.report('fit.html')     # self-contained page, opens in any browser
fitter.report('fit.md')       # for an issue, a pull request or a logbook
doc = fitter.report()         # renders in a notebook; str(doc) is the Markdown
```

Before any fit this produces a configuration report, showing the settings and
the current parameter values with a theory preview in place of the fit plot.

HTML embeds the interactive Plotly figure and needs nothing beyond the standard
dependencies; `offline=True` inlines the library for a file that needs no
network. Markdown references a PNG next to the report, named after it, which
has to be rasterized: install the optional extra with
`pip install "iquana[report]"` (it also needs a compatible Chrome on the
machine). Without it the report is still written, without the figure, and says
so.

## Advanced Usage

### Resolution (Smearing)

Instrument resolution changes the fitted parameters, so IQuana treats it
as a stated choice rather than a property of the input file. The four modes
mirror SasView's Fit Page (*None* / *Use dQ Data* / *Custom Pinhole* /
*Custom Slit*).

```python
fitter.set_resolution('data')                      # default: the file's own columns
fitter.set_resolution('none')                      # perfect resolution
fitter.set_resolution('pinhole', dq_over_q=0.10)   # constant relative width
fitter.set_resolution('slit', slit_length=0.05)    # constant slit geometry

fitter.get_resolution()
# {'mode': 'pinhole', 'dq_over_q': 0.1, 'slit_length': None, 'slit_width': None}
```

The setting reaches `fit(engine='bumps')`, `fit(engine='lmfit')`,
`fit_bayesian()` and the post-fit curves through one shared evaluation copy of
your dataset. **`fitter.data` is never modified**: plots, CSV export, P(r)
inversion and `data_ops` all keep seeing the dataset you loaded.

`get_resolution()` works before any data is loaded, and the mode **persists**
across `load_data()` / `set_data()`, exactly as the model and the parameters
do. The summary printed on load reports the active mode, so a custom width
cannot reach a new dataset unnoticed.

#### What each mode does

| Mode | Dataset has | Result |
|---|---|---|
| `'data'` | a real `dQ` column | pinhole smearing from that column |
| `'data'` | slit columns only (`dxl`/`dxw`) | slit smearing from those columns |
| `'data'` | no resolution columns | warns, evaluates unsmeared |
| `'none'` | anything | unsmeared, file columns ignored |
| `'pinhole'` | anything | `dx = dq_over_q · q` |
| `'slit'` | anything | constant `dxl` (and optional `dxw`) |

A dataset carrying both a `dQ` column and slit columns warns: sasmodels gives
`dQ` priority and ignores the slit columns. A dataset carrying a slit *width*
with no slit *length* is refused with an explanatory error rather than being
smeared wrongly or silently. See the note on slit conventions below.

#### Units and conventions

`dq_over_q` is **σ_q/q, a Gaussian 1-σ** - the same quantity as the file's
`dQ` column and as `examples.simulate(dq=...)`. **It is not FWHM.** If your
instrument scientist quotes ΔQ/Q as a full width at half maximum, divide by
about 2.355 first.

`slit_length` (sasmodels' `dxl`, along q) and `slit_width` (`dxw`,
perpendicular) are **absolute** widths in Å⁻¹, constant across every Q point.
`slit_length` is required: sasmodels does not implement smearing from a slit
width alone, so `slit_width` refines a real slit rather than describing one on
its own. Omit it for the usual long-slit (USANS) geometry.

Out of scope: per-point custom widths, constant *absolute* σ_q, 2D/oriented
resolution and fittable resolution parameters.

#### Pairing simulated data with a mode

`examples.simulate(dq=...)` both smears the simulated intensity and attaches a
`dQ` column, so it behaves like a measurement. Fitting the wrong mode against
it double-smears or under-smears.

| Data produced by | Fit with |
|---|---|
| `simulate(...)` without `dq`, or a file with no `dQ` | `'none'`, or a `'pinhole'`/`'slit'` you supply |
| `simulate(..., dq=0.1)`, or a file with `dQ` | `'data'` (the default) |
| a file with `dQ` you want to ignore | `'none'` |

#### Things to know

- **χ² across modes is evidence, not a dial.** Changing the mode changes the
  forward model and nothing else - same points, same `dI`, same free
  parameters - so a χ² that drops really does mean the data prefers that
  smearing. Do not go looking for the mode that minimises it, though:
  resolution is a property of the instrument, and smearing is degenerate with
  real physics (polydispersity broadens a form-factor minimum much as
  resolution does), so tuning it absorbs sample physics into an instrument
  setting. Use the mode the beamline actually had, and read χ² as a check on
  it.
- **The exported `dQ` column is the file's own**, not the width the fit used.
  `save_results()` writes a `# Resolution mode:` header line recording what was
  actually applied, and `plot_results()` draws horizontal error bars from the
  file's column.
- **Smearing costs time.** Pinhole and slit resolution build a weight matrix
  and evaluate the model on an extended Q grid; this is a one-time cost per
  fit, but a noticeable one on large datasets.
- **P(r) inversion is unaffected.** `pr_inversion` reads `fitter.data`, which
  this setting deliberately leaves alone: `set_resolution('none')` will not
  change a P(r) result, and `'slit'` will not make `invert()` slit-aware.
- **Dataset arithmetic.** Under `'data'`, a background-subtracted result
  inherits the combined-`dQ` caveat noted under *Dataset Operations*.
  `'pinhole'`, `'slit'` and `'none'` are the way to override it.

See `examples/resolution_example.py` and
`notebooks/resolution_control.ipynb` for a complete walkthrough.

### Data Weighting

Every engine minimises χ² = Σ((I − I_model)/σ)² over the fitted points. Which
σ divides each residual is a stated choice too. The four modes, and their
formulas, are SasView's Fit Page options (*No Weighting* / *Use dI Data* /
*Use |sqrt(I Data)|* / *Use |I Data|*):

```python
fitter.set_weighting('dI')     # default: the dataset's own dI column
fitter.set_weighting('sqrt')   # σ = √|I|
fitter.set_weighting('abs')    # σ = |I|
fitter.set_weighting('none')   # σ = 1

fitter.get_weighting()
# {'mode': 'sqrt'}
```

| Mode | σ | What it means |
|---|---|---|
| `'dI'` | the data's `dI` | Measured uncertainty. The right choice when `dI` is real. |
| `'sqrt'` | `√|I|` | Poisson statistics for count-like data with no `dI`. |
| `'abs'` | `|I|` | Constant relative error: residuals become `(I − fit)/I`, so every decade of intensity counts equally, close to fitting `log I`. Emphasises high Q. |
| `'none'` | `1` | Unweighted least squares, in intensity units. The brightest (lowest-Q) points dominate. |

Which one to use:

| Your data | Use |
|---|---|
| has a real `dI` column from the reduction | `'dI'` (default) |
| counts without `dI` | `'sqrt'` |
| no `dI`, and you want every decade of I(q) to matter equally | `'abs'` |
| noise-free simulation, or you want a plain least-squares fit | `'none'` |

Like the resolution mode, the weighting is fitter state: it persists across
`load_data()` / `set_data()`, the load summary prints it, and it reaches
`fit(engine='bumps')`, `fit(engine='lmfit')`, `fit_bayesian()` and the χ² of
`plot_model()` alike. It is also what makes data **without `dI`** fittable
with the bumps engine and with `fit_bayesian()`: under `'dI'` both refuse such
data, and the error message points here.

#### Things to know

- **χ² means something different under each mode.** Only `'dI'` with
  correct uncertainties gives a reduced χ² near 1 for a good fit; under the
  other modes χ² compares fits of the same data under the same mode. Do not
  pick the mode that minimises χ².
- **Uncertainties inherit the caveat.** `stderr`, the covariance and DREAM
  credible intervals are computed from the σ you chose. Under `'none'` they
  scale with the intensity units and are not uncertainties, and
  `fit_bayesian()` warns. Nothing is rescaled by χ²/dof.
- **`fitter.data` is never modified.** Error bars, the `dI_exp` column of
  `save_results()`, `data_ops` and P(r) inversion all see the file's `dI`.
  The CSV header records both the `# Weighting mode:` that was set and the
  engine's `# Weighting:` note; the HTML report has a *Weighting* row.
- **Zero σ is caught before the fit.** Under `'dI'` a missing or zero `dI`,
  and under `'sqrt'` or `'abs'` an intensity of exactly zero, gives σ = 0;
  bumps and DREAM refuse it, and lmfit unit-weights it with a warning and
  records that in `weighting_note`.
- **The residual panel follows the mode**: residuals are in σ units, or in
  intensity units (`Residuals (intensity units)`) under `'none'`. The label
  names no sign because the panel shows the residuals the engine stored, and
  bumps stores `fit − I` where lmfit stores `I − fit`.
- **Saved analyses** restore the mode, and a saved fit is dropped on reload
  if the weighting changed after it — exactly as for resolution.
- **SESANS data** is always weighted by its own uncertainties; a mode other
  than `'dI'` is refused at fit time.
- **Joint fits** (`MultiFitter`) always weight each dataset by its own `dI`,
  and `add_fitter()` refuses a fitter set to another mode rather than
  silently refitting it under `'dI'`. Weighting modes for joint fits are
  tracked in [issue #87](https://github.com/SasView/IQuana/issues/87).
- **Exporting data without `dI`.** When the dataset was built with no
  uncertainties at all (`dy=None`), `save_results()` writes `nan` in the
  `dI_exp` column and says so in the header, rather than passing off unit
  weights or the mode's σ as measured errors.
- **Reports describe the fitted settings.** Changing the weighting (or the
  resolution) after a fit keeps the result; the report's settings rows then
  show the setting the fit ran under and note the change.

Noise-free simulated data has no uncertainties at all, so it pairs with
`'none'`:

```python
data = examples.simulate('sphere', radius=50, noise=0)
fitter.set_data(data)
fitter.set_weighting('none')
fitter.fit()
```

See `examples/weighting_example.py` for a complete walkthrough.

### Restricting the Q Range

Real datasets often contain points you do not want to fit: beam-stop
spillover at low Q or background-dominated points at high Q. Use
`set_q_range` to restrict the fit without editing the data file.

```python
# Fit only points with 0.01 <= Q <= 0.3 Å⁻¹
fitter.set_q_range(qmin=0.01, qmax=0.3)

# Either bound may be given alone; the other resets to the full range
fitter.set_q_range(qmax=0.3)

# Inspect and restore
fitter.get_q_range()  # -> (qmin, qmax)
fitter.reset_q_range()  # back to the full data range
```

The restriction applies to both fitting engines. Excluded points still
appear in plots (grayed out, labelled "Excluded Data"), but the fitted
curve, residuals, χ², and the CSV export only cover the fitted range, and
`n_points` counts those points.
The range can be changed freely between fits. Each fit result remembers
the range it was fitted with.

### Dataset Operations

The `iquana.data.ops` module manipulates datasets with arithmetic
operations - similar to SasView's *Data Operation* utility. Typical uses are
background subtraction, rescaling to absolute units, and transmission
correction.

```python
from iquana import IQuana, data_ops

sample = data_ops.load('sample.csv')  # standalone loader, returns Data1D
background = data_ops.load('empty_cell.csv')

net = data_ops.subtract(sample, background)  # sample − background
net = data_ops.divide(net, 0.8)  # transmission correction

fitter = IQuana()
fitter.set_data(net)  # inject the in-memory dataset
fitter.set_model('sphere')
fitter.fit()
```

Available operations - each returns a new, fit-ready `Data1D`:

| Function | Result |
|---|---|
| `data_ops.add(a, b)` | `a + b` |
| `data_ops.subtract(a, b)` | `a − b` (order matters) |
| `data_ops.multiply(a, b)` | `a × b` |
| `data_ops.divide(a, b)` | `a / b` (order matters) |

The second operand can be a dataset or a scalar. For two datasets,
uncertainties are propagated (`dI = sqrt(dI_a² + dI_b²)` for add/subtract,
relative errors in quadrature for multiply/divide) and both must share the
same Q grid (x-values matching within 1% - interpolation onto a common grid
is not yet supported). For a scalar, `multiply`/`divide` scale both `I` and
`dI`, while `add`/`subtract` shift `I` and leave `dI` unchanged; the Q grid
is never altered.

Every result records its provenance: the title becomes the operation (e.g.
`"sample.csv - empty_cell.csv"`) and a `Process` entry is appended, which
survives in saved CanSAS output.

Things to know:

- **Missing dI** on an operand triggers a warning: it is treated as zero in
  error propagation. Error-free data warns again at fit time: the `lmfit`
  engine falls back to unit weights, while `bumps` refuses to fit.
- **NaN points** propagate through the arithmetic and are masked in the
  result (excluded from fits); a warning reports the masked count.
- **Resolution (dQ) propagation** through arithmetic is not validated
  upstream. A warning is emitted when any operand carries resolution data.
  Treat resolution on results with care, especially for slit-smeared data.

`IQuana.set_data()` accepts any sasdata `Data1D` - arithmetic results,
simulated data, or datasets built programmatically - and validates and
normalizes it so it is fit-ready.

See `examples/data_operations_example.py` and
`notebooks/data_operations_demo.ipynb` for a complete walkthrough.

### Series Fitting

A temperature scan, a kinetic run or a concentration series: many datasets, one
model, and the parameters wanted against the series variable. Configure and
fit one dataset, then hand the fitter a file pattern:

```python
series = fitter.fit_series('scan/T_{temperature}K.dat')
series.plot('radius')
series.flagged()
```

Each dataset is fitted independently by `fit()` on a copy of the configured
fitter, so the model, bounds, resolution, weighting and Q cut reach every one.
See the [Series Fitting](series.md) guide for the value sources, ordering,
start values, flags, repairing a row and saving the series.

### SESANS and SEMSANS Data

Spin-echo SANS data loads from a `.ses` file and fits with the same models and
calls; reduced SEMSANS visibility ratios go in through `data_ops.sesans()`:

```python
fitter.load_data('sphere2micron.ses')   # fitter.is_sesans is True
fitter.set_model('sphere')
fitter.set_q_range(5000, 30000)         # spin-echo lengths in Å
fitter.fit()
```

Resolution and weighting settings do not apply, plots use linear axes, and a
fit warns when structure is smaller than the transform resolves. See the
[SESANS and SEMSANS](sesans.md) guide, including which acceptance angle to give.

### Simultaneous Fitting of Several Datasets

Contrast variation, a temperature or concentration series, and one sample
measured on several instrument configurations all need the same thing: one
model fitted to N datasets with some parameters shared and some kept separate.
`MultiFitter` does that through a single joint optimization rather than a
sequence of independent fits.

```python
from iquana import MultiFitter

fit = MultiFitter()
fit.add('h2o', 'contrast_h2o.xml', model='sphere')
fit.add('d2o', 'contrast_d2o.xml', model='sphere')

for name in ('h2o', 'd2o'):
    fit[name].set_param('radius', value=45, min=10, max=100, vary=True)
    fit[name].set_param('scale', value=0.02, min=0.001, max=0.1, vary=True)
    fit[name].set_param('background', value=0.01, min=0, max=0.1, vary=True)

fit.share('radius', 'scale')             # one radius and scale for both curves
fit.constrain('h2o.sld_solvent', -0.56)  # the known solvent contrasts
fit.constrain('d2o.sld_solvent', 6.34)

fit.describe()                 # datasets, relationships, free-parameter count
result = fit.fit()
print(fit.get_fit_report())
fit.plot_results()
```

Parameters are addressed as `dataset.parameter`. Three relationships are
available — `share()` for one quantity held by several datasets,
`link_params()` for one parameter following another, and `constrain()` for a
constant or an arithmetic expression such as `'0.8 * h2o.scale'`. Each dataset
keeps its own Q range, mask and resolution; nothing is interpolated or merged,
and a shared parameter costs exactly one degree of freedom.

See the [Simultaneous Fitting](multifit.md) guide for the full picture:
choosing what to share, how expression bounds are enforced, what dataset
weights do to the reported uncertainties, and the CSV export. A runnable
walkthrough is in `examples/simultaneous_fitting_example.py` and
`notebooks/simultaneous_fitting.ipynb`.

### SLD Calculator and Contrast

Every SANS analysis starts by looking up scattering length densities.
`iquana.sld()` returns them as plain floats in 10⁻⁶ Å⁻², the same units as
every sasmodels parameter, so they drop straight into a fit:

```python
import iquana

iquana.sld('D2O')                          # 6.363093 (20 C, 1.1056 g/cm³)
iquana.sld('C12H25SO4Na', density=1.01)    # 0.336110
iquana.sld('SiO2@2.65')                    # quartz; amorphous silica is 2.2!

fitter.set_param('sld', value=iquana.sld('SiO2', density=2.65))
fitter.set_param('sld_solvent', value=iquana.sld('D2O'))
```

Compounds have no default density — the polymorph matters, so IQuana asks
rather than guesses. H₂O and D₂O use the 20 °C values 0.9982 and
1.1056 g/cm³; elements use periodictable's standard-state density and warn
that a different phase needs `density=`. The full record (density source,
molar mass, molecular volume, scattering length Σb, imaginary and
incoherent parts) is one call away:

```python
info = iquana.sld_info('C12H25SO4Na', density=1.01)
print(info)
```

**Deuterated materials.** Deuteration keeps the molar volume, so the true
density scales with mass. Give the *hydrogenous* density as
`natural_density` (or the `@…n` suffix); a plain `density=` (or `@…`)
for a deuterated formula is off by ~9% in SLD, and warns
`deuterated_density`:

```python
iquana.sld('C12D25SO4Na', natural_density=1.01)   # 5.824684, correct
iquana.sld('C12D25SO4Na@1.01n')                   # the same
```

Surfactant and lipid literature gives molecular volumes (Å³) instead of
densities: `iquana.sld('C12H25SO4Na', molecular_volume=474.1)`.

**Contrast variation.** `solvent_sld()` mixes H₂O and D₂O (ideal mixing,
volume basis by default — weight basis is one argument away, and the two
differ by ~10% at 30%). It accepts arrays, so a contrast series is one
call. `contrast()` gives Δρ and Δρ² for the invariant; `contrast_match()`
finds the D₂O fraction where the solvent matches the material:

```python
import numpy as np

iquana.solvent_sld(np.linspace(0, 1, 11))         # a contrast series
c = iquana.contrast('SiO2@2.65', 'D2O')
inv = iquana.modelfree.invariant(data, delta_sld=c.delta)

m = iquana.contrast_match('C12H25SO4Na', density=1.01)
m.d2o_fraction        # 0.1294 → 12.94 vol% D2O
m.contrast_at(1.0)    # the contrast at 100% D2O, for planning
m.plot()
```

Two caveats the results state explicitly:

- The match point assumes **no labile H/D exchange** with the solvent.
  For proteins, nucleic acids, sugars — anything with OH, NH or COOH — the
  true match point moves with the solvent D fraction; see
  `periodictable.fasta` for biomolecules. (fasta's D₂O SLD is 6.3867
  against IQuana's 6.3631: it assumes D₂O at H₂O's molar volume, while
  IQuana uses the measured density.)
- A material whose SLD lies outside the H₂O/D₂O range (Ni, for instance)
  cannot be matched: `d2o_fraction` is NaN on either basis, and the
  `out_of_range` warning names the volume-basis extrapolation for
  reference.

The resonant absorbers **Cd, Sm, Eu and Gd** have wavelength-dependent
SLDs: pass `wavelength=` (Å) for your instrument setting, or read the
`energy_dependent` warning and the 1.798 Å default it names. For work at
another temperature, `solvent_sld()` and `contrast_match()` take
`h2o_density=`/`d2o_density=` overrides (25 °C: 0.99705 and 1.1044).

### Model-Free Analysis

`iquana.modelfree` answers the first questions about a curve before any model
is chosen: the background, Rg, the Porod constant, the invariant. Like P(r)
inversion, it uses no sasmodels kernel and works on datasets directly
(`fitter.data` or `data_ops` results).

```python
from iquana import data_ops, modelfree

data = data_ops.load('sample.csv')

# Background first, so every later step subtracts the same level.
p = modelfree.porod(data, qmin=0.15)                    # I = Kp/q^4 + B
g = modelfree.guinier(data, background=p.background)    # Rg, I(0), automatic window
k = modelfree.kratky(data, guinier=g)                   # takes g's background
inv = modelfree.invariant(data, low_q=g, high_q=p, delta_sld=2.5)
pl = modelfree.power_law(data, qmin=0.05, qmax=0.2)     # slope over a window

print(g.format_summary())
g.report()                 # a FitReport, like a model fit's
g.plot(data)               # the dataset is passed explicitly
g.save_csv('guinier.csv')

fitter.set_param('radius', value=g.sphere_radius)       # starting values
fitter.set_param('background', value=p.background)
```

| Function | Result |
|---|---|
| `guinier(data, qmin=None, qmax=None, kind='standard', qr_limit=None, background=0.0, min_points=5)` | `GuinierResult`: `radius`, `intercept`; `rg`, `i0`, `sphere_radius` (standard), `cross_section_radius` (rod), `thickness` (sheet) |
| `power_law(data, qmin, qmax, background=0.0, fit_background=False)` | `PowerLawResult`: `exponent`, `prefactor`, `background` |
| `porod(data, qmin, qmax=None)` | `PorodResult`: `porod_constant`, `background`, `free_exponent`, `specific_surface(delta_sld)` |
| `kratky(data, guinier=None, background=None)` | `KratkyCurve`: `x`, `y`, `dy`, `peak_position`, `peak_height` |
| `invariant(data, low_q=None, high_q=None, background=None, delta_sld=None, volume_fraction=None, qmin=None, qmax=None)` | `InvariantResult`: `qstar` and its three parts, `volume_fraction`, `specific_surface_porod`, `specific_surface_invariant`, `scale_check` |

Every result has `format_summary()`, `to_dict()`, `save_csv()`, `plot()` and
`warnings`, a list of `(code, message)` pairs that are also emitted through
Python's `warnings`. The three fits also have `report()`.

#### Guinier

| `kind` | Law (background subtracted) | Valid for | Result |
|---|---|---|---|
| `'standard'` | ln I = ln I(0) − q²Rg²/3 | any particle, q below 1/Rg | Rg, I(0) |
| `'rod'` | ln(q·I) = ln c − q²Rc²/2 | 2π/L ≲ q ≲ 1/Rc | cross-section Rc |
| `'sheet'` | ln(q²·I) = ln c − q²Rt² | 2π/D ≲ q ≲ 1/Rt | Rt, thickness √12·Rt |

The standard law applies to the whole particle whatever its shape, elongated
ones included. `'rod'` and `'sheet'` measure only the small dimension, and
need an explicit `qmin` above 2π/L.

Without `qmax`, the window grows from the lowest point until q_max·R reaches
`qr_limit` (1.3 for the standard law; 1.0 is safer for elongated or flexible
particles), and stops at the first violation. The low-Q edge is never trimmed:
to cut an upturn, pass `qmin`. Checks:

- `qr_limit`: an explicit `qmax` reaches past the limit.
- `low_q_coverage`: q_min·Rg > 1, so the data do not reach the Guinier
  plateau, and a larger structure may be present that the data cannot show.
- `curvature_negative` / `curvature_positive`: the window's ln I is fitted as
  a quadratic in q², and its curvature c is compared with what real particles
  show (sphere −0.009, Gaussian coil +0.025, thin rod +0.028). Below −0.03 the
  intensity turns down at low Q (repulsion?); above +0.015 it bends up, from
  elongation, flexibility, polydispersity or aggregation, which curvature
  cannot tell apart.
- `few_points`: fewer than 8 points in the window.

#### Porod and power law

`porod()` fits I = Kp·q⁻⁴ + B as a line of q⁴·I against q⁴, giving the Porod
constant and the flat background in one step. A free three-parameter power
law over the same window checks the exponent (`porod_exponent` when it is not
4: below 4 a rough or fractal surface, above 4 a diffuse interface).
`specific_surface(delta_sld)` returns S/V = Kp × 10⁴/(2π·Δρ²) in Å⁻¹.

`power_law()` with a fixed background fits a line in log-log space and drops
points with I − B ≤ 0; near the background level that fit is biased, and the
`low_signal` warning recommends `fit_background=True`, a fit in linear space.

#### Kratky

The dimensionless form (q·Rg)²·I/I(0) against q·Rg marks q·Rg = √3 and
height 3/e = 1.104, the peak of the Guinier law and the usual reference for
globular proteins. A homogeneous sphere peaks below and to the left of it, at
(1.612, 1.027); a flexible chain rises to a plateau and reports no peak.

#### Invariant

Q* = ∫q²(I − B)dq is the trapezoid between the first and last measured points,
plus a Guinier or power-law (n < 3) extrapolation below and a Porod or
power-law (n > 3) one above. The summary gives each part's share of Q*, and
warns when the extrapolations are large.

| Given | Derived |
|---|---|
| `delta_sld` | φ(1−φ) = Q* × 10⁴/(2π²·Δρ²) and both roots (the data cannot say which phase is the minority); with a Porod result, S/V = Kp × 10⁴/(2π·Δρ²). Both need intensity in cm⁻¹. |
| `volume_fraction` | With a Porod result, S/V = π·φ(1−φ)·Kp/Q*, which needs neither absolute scale nor contrast. |
| both | Both S/V values and `scale_check`, the measured φ(1−φ) over the expected one. |

The uncertainty of Q* is propagated once from the dataset's intensities,
through the trapezoid and through each fit's sensitivity to the same points.
The parts share data, so their individual errors do not add in quadrature.
`delta_sld` and `volume_fraction` are taken as exact.

Things to know:

- **Units.** Q in Å⁻¹. `delta_sld` is in 10⁻⁶ Å⁻², like every SLD in IQuana;
  a value outside 10⁻³ to 100 is refused as a likely unit mistake.
- **One background, one dataset.** `kratky()` and `invariant()` inherit the
  background of their input results, and raise when results disagree on it
  or come from another dataset. Fit Porod first and pass its background on.
- **Q window.** An explicit `qmin`/`qmax` replaces the dataset's own limit
  (from `fitter.set_q_range()`) on that side; the mask always applies.
- **Missing dI** fabricates uncertainties as P(r) does, flags the result, and
  scales the fit uncertainties by the reduced χ².
- **Refused:** slit-smeared data (the results change in kind, and even Rg is
  off by 10 to 40 % for elongated particles), 2D and SESANS data. Pinhole dQ
  is ignored, with a `dq_ignored` warning.

See `examples/modelfree_example.py` and `notebooks/first_look.ipynb` for a
walkthrough.

### Suggesting a Model

When you do not know which model to start with, `suggest_models()` fits ten
candidates to the loaded 1D data and ranks them:

```python
fitter = IQuana()
fitter.load_data('sample.csv')

suggestions = fitter.suggest_models()     # prints the ranking
suggestions.plot(top=3)                   # the leading fits over the data

best = suggestions.best.fitter            # a fitted IQuana
best.plot_results()
best.get_fit_report()

suggestions['cylinder'].parameters        # any candidate, by name or position
```

The candidates are `sphere` (with a Gaussian size distribution), `ellipsoid`,
`cylinder`, `lamellar`, `mono_gauss_coil`, `polymer_excl_volume`, `power_law`,
`dab`, `lorentz` and `guinier_porod`. Pass a list of names to fit only some of
them: `suggest_models(['sphere', 'ellipsoid'])`.

Starting values come from a Guinier fit or, when the data have no Guinier
region, from the lowest Q. Each candidate is fitted with LMFit's bounded least
squares and ranked by the Bayesian information criterion (BIC), which charges
each model for its free parameters. The BIC is taken for errors of unknown
common scale, so the ranking does not depend on how the error bars are scaled.
The Q range, mask, resolution and weighting of your fitter apply, and your
fitter is not changed. The same data and settings always give the same answer.

The search is bounded. Lengths stay between 0.1/q_max and 100/q_min. The
exponents stay within `power` 0 to 6 (`power_law`), `porod_exp` 1 to 4
(`polymer_excl_volume`), and `s` 0 to 2.9 with `porod_exp` 1 to 6
(`guinier_porod`). The background may go slightly below zero, by the scatter of
the highest-Q points, so subtracted data can be fitted. A fitted value resting
on one of these limits is flagged `on_bounds`.

`suggestions.verdict` sums up the ranking and `suggestions.headline` puts it in
a sentence:

| `verdict` | Meaning |
|---|---|
| `'single'` | One model fits better than the others. |
| `'ambiguous'` | Other models are within a BIC difference of 6 of the best one, so the data cannot tell them apart. A monodisperse sphere, for example, ties with a nearly spherical ellipsoid. A model that leaves structure in the residuals does not count as one of them. |
| `'none_describes'` | The best model leaves structure in the residuals, and no model within a BIC difference of 6 is free of it. Expect this for micelles and for interacting particles. |
| `'none_fitted'` | Every fit failed; each candidate's `error` says why, and `suggestions.best` is `None`. |

The headline also says when the best fit did not converge.

Each candidate also lists `flags`: the codes of the
[fit-quality checks](#judging-a-fit) (`correlated`, `undetermined`,
`residual_structure`), and

- `on_bounds`: a fitted parameter rests on one of its bounds.
- `not_converged`: the optimizer stopped early.
- `chisq_high`: the reduced χ² is more than three standard deviations above 1.
  Checked only when every fitted point is weighted by its own dI.

`residual_structure` is left out for a fit that reproduces the data to
numerical precision, as happens with noise-free simulated or computed curves:
the signs of such residuals carry no information.

`suggestions` is a record of the ranking. Editing or refitting a candidate's
`fitter` afterwards does not change its `parameters`, its flags, `to_dict()` or
`plot()`.

Things to know:

- **The suggestion can be wrong.** The candidates are dilute shapes with one
  contrast, and empirical laws. There is no structure factor and no core-shell
  model, yet one of the candidates can still fit such data well: noisy
  core-shell data can pass for an ellipsoid. Look at the plot, and prefer what
  you know about the sample.
- **SLDs are not fitted.** They stay at the sasmodels defaults, so `scale`
  absorbs the contrast and is not a volume fraction. Set the SLDs on `best`
  (the fitter from the example above) and refit to get one.
- **1D I(Q) only**, with at least 20 fitted points. Average a 2D image first
  (see [From 2D to 1D](#from-2d-to-1d)).

See `examples/model_suggestion_example.py` for a complete script.

### P(r) Inversion

The `iquana.inversion` module recovers the real-space pair distance
distribution function P(r) from I(q) by indirect Fourier transform (Moore's
sine-basis expansion, as in SasView's Inversion perspective). It is
**model-free** - no sasmodels kernel is involved - and operates directly on
datasets (`fitter.data` or `data_ops` results). Typical use: monodisperse
protein solutions, where P(r) yields D_max, Rg and I(0) without assuming a
form factor.

For buffer-subtracted data (the usual protein case), pass
`fit_background=False`. The default fitted flat background can absorb I(0)
and bias Rg on already-subtracted data. Explore D_max **before** trusting an
inversion: every result is conditional on it.

```python
from iquana import data_ops, pr_inversion

data = data_ops.load('protein.csv')

# 1. Find a stable D_max: look for the Rg/I(0) plateau and chi2 minimum
scan = pr_inversion.explore_dmax(data, d_max=120.0, fit_background=False)
scan.plot()  # or scan.plot(quantity='all'), scan.format_summary()

# 2. One-shot inversion with automatic selection of n_terms and alpha
result = pr_inversion.auto_invert(data, d_max=120.0, fit_background=False)
print(result.format_summary())  # Rg, I(0), oscillations, positivity, diagnostics

# 3. Plots and export
result.plot_pr()  # P(r) with its 1-sigma band
result.plot_fit(data)  # data vs fit, residuals (data passed explicitly)
result.save_csv('pr_result.csv')
```

Explicit control is available through the individual functions:

| Function | Result |
|---|---|
| `invert(data, d_max, n_terms=10, alpha=0.0, fit_background=True, background=0.0, r_points=101, regularizer='corrected')` | Core inversion → `PrResult` |
| `estimate_n_terms(data, d_max, fit_background=True, ..., background=0.0)` | `NTermsEstimate(n_terms, alpha, message)`; its `alpha` is authoritative: use it directly |
| `estimate_alpha(data, d_max, n_terms, fit_background=True, ..., background=0.0)` | `AlphaEstimate(alpha, message)` |
| `auto_invert(data, d_max, ...)` | `estimate_n_terms` → `invert`, silent |
| `explore_dmax(data, d_max, ..., refit_alpha=False, background=0.0)` | `DmaxScan` over 0.9–1.1×d_max (25 points); raises when every point fails |

When working with a known fixed background (`fit_background=False`), pass the
same `background` value to the estimators and `explore_dmax` too. The
selection and the scan then operate on exactly the problem the final
inversion solves (`auto_invert` does this automatically).

Things to know:

- **P(r) can go negative.** The fit is unconstrained (unlike GNOM/ATSAS);
  the `positive_fraction` diagnostics quantify how positive the result is.
- **alpha and n_terms are heuristics, not physics.** `estimate_alpha`
  descends from a norm-balance suggestion and stops at spurious structure or
  the discrepancy principle (chi-squared per point near 1); `estimate_n_terms`
  prefers the smallest N that fits the data with a significantly positive
  P(r). Always inspect `format_summary()`.
- **Missing dI** triggers fabricated uncertainties
  (`max(0.05*|I|, 0.01*median|I|)`), a warning, and an
  `uncertainties_fabricated` flag on the result. Chi-squared diagnostics are
  then not interpretable.
- **Q range is honoured**: the inversion uses the same accepted-point rule as
  the fit engines, so `fitter.set_q_range()` restricts it identically.
- **Shannon limits are checked**: warnings fire when `d_max > pi/q_min` or
  `n_terms` exceeds `q_max*d_max/pi` (the data cannot support either).
- **Slit smearing is not supported** (a warning fires on slit-smeared data);
  pinhole dQ resolution is ignored, as in SasView.
- **`regularizer='sasview'`** reproduces SasView's exact smoothing operator
  for comparison; the default `'corrected'` penalizes the true second
  derivative on a resolved grid (validated against SasView: identical for
  spheres, and it remains reliable above 20 terms where SasView's fixed
  20-point penalty grid degrades).
- **Uncertainties are conditional**: the covariance (and the P(r) band)
  assumes known Gaussian errors at the chosen alpha and D_max, and is biased
  by the regularization. The summary's "approx. chi2 per residual dof" uses
  the regularization-aware effective dof, not the parameter count.

See `examples/pr_inversion_example.py` and
`notebooks/pr_inversion_demo.ipynb` for a complete walkthrough.

### Scattering from a Structure (Generic Scattering Calculator)

`GenericScatteringCalculator` computes the orientationally averaged I(q) of a
real-space structure: atoms from a PDB or GRO file, pixels from an SLD file, or
the cells of a VTK mesh. It is the [SincCity](https://sasview.github.io/SincCity/)
package, the nuclear, 1D part of SasView's *Generic Scattering Calculator*,
which IQuana installs and re-exports; `iquana.structure` holds the rest of its
API (`ScatteringProfile`, `Structure`, `load`, the readers and the errors).

```python
from iquana import GenericScatteringCalculator

gsc = GenericScatteringCalculator()
gsc.load_structure('particle.sld')     # .pdb, .gro, .sld or .vtk
gsc.plot_points()                      # SasView's "Draw Points"
gsc.set_q_grid(3e-4, 0.3, 30)          # optional: SasView's defaults
gsc.set_params(sld_solvent=6.34)       # optional: 10^-6 Å^-2, D2O here
profile = gsc.calculate()
gsc.plot_profile()                     # or gsc.plot_profile(data=fitter.data)
```

The calculation is the exact Debye sum over all points:

```text
w_j  = (sld_j - sld_solvent * 1e-6) * volume_j        SLD in Å^-2, volume in Å^3
D(q) = Σ_j Σ_k w_j w_k sin(q r_jk) / (q r_jk)
I(q) = scale * 1e8 * D(q) / V_norm + background       1/cm
```

`sld_solvent` is in 10⁻⁶ Å⁻², like every sasmodels SLD parameter
(`fit.constrain('d2o.sld_solvent', 6.34)`). SasView's calculator takes Å⁻²
instead; a value that looks like Å⁻² triggers a warning. The structure's own
SLDs stay in Å⁻², as the files store them.

**Normalisation.** `V_norm` is the volume of the points that scatter, those
whose SLD differs from the solvent's. For a particle of pixels or cells in a
box of solvent, the curve at `scale=1` then equals sasmodels' form factor at
`scale=1`, so `scale` is a volume fraction. When the solvent exactly matches a
population of points, those points stop counting, and the curve jumps by the
volume ratio. The calculation line always prints `V_norm` and the number of
zero-contrast points, and a population that almost matches triggers a warning.
For contrast-variation series, set `set_params(normalisation_volume=...)`
explicitly (`normalisation_volume='auto'` restores the default).

File formats, the four kernels, deuteration, size polydispersity, speed, and
what to know about PDB volumes in a solvent are covered in the
[SincCity user guide](https://sasview.github.io/SincCity/).

**The curve is theory.** It has no dI and no dQ. `set_data()` takes the profile
directly (or `profile.to_data1d()`), and the data line it prints says what to
set before fitting:

```python
fitter = IQuana()
fitter.set_data(profile)
fitter.set_weighting('abs')      # σ = |I|, equal relative weight
fitter.set_resolution('none')
fitter.set_q_range(qmax=0.1)     # optional: stay below the first minimum
```

Fitting under the default `'dI'` weighting stops with a message that names
these two calls. A pixel or cell structure deviates most from its smooth
counterpart at the form-factor minima, which `'abs'` weighting counts fully, so
start near the expected size or fit below the first minimum.

**Contrast series.** `calculate_series()` computes one profile per entry and
runs the pair pass once. `MultiFitter` weights every dataset by its own dI
(weighting modes for joint fits are issue #87), so give each computed curve
uncertainties with `to_data1d(dI=...)`:

```python
profiles = gsc.calculate_series([
    {'label': 'D2O', 'params': {'sld_solvent': 6.34}},
    {'label': 'H2O', 'params': {'sld_solvent': -0.56}},
])
fit = MultiFitter()
for p in profiles:
    fit.add(p.label.lower(), p.to_data1d(dI=0.02 * p.intensity), model='sphere')
fit.share('radius')
```

The structure must then be the particle alone: pixels of a solvent box that
match D₂O start scattering in H₂O.

**Overlays are unsmeared.** `plot_profile(data=...)` draws measured data,
which is usually resolution-smeared, next to an unsmeared curve.

**Reproducibility.** `save_analysis()` stores a computed curve's arrays and its
`sinccity:` provenance line, which names the structure file, the first twelve
characters of its SHA-256, the parameters, the kernel and `V_norm`, so the
analysis reopens with `load_analysis(path)` alone. The file's `schema` block
records the SincCity version. To keep the recipe for the curve itself,
`gsc.get_settings()` returns a JSON record of the file path and SHA-256, the q
grid, the parameters and the package versions, and
`GenericScatteringCalculator.from_settings(settings)` rebuilds the calculator,
warning if the file or the periodictable version changed.

Console messages from the calculator go through IQuana's logger, so
`iquana.set_verbosity('quiet')` silences them too.

See `examples/structure_calculator_example.py` and
`notebooks/structure_calculator.ipynb` for a complete walkthrough.

### Structure Factors

You can combine a form factor with a structure factor to model interacting systems.

```python
fitter.set_model('sphere')
fitter.set_structure_factor('hardsphere')
```

The available structure factors are **queried from sasmodels at runtime** (not
hardcoded), so new ones added upstream are picked up automatically. List them
with `get_structure_factors()`:

```python
from iquana import get_structure_factors

get_structure_factors()
# e.g. ('hardsphere', 'hayter_msa', 'squarewell', 'stickyhardsphere', 'two_yukawa')
```

As of the current sasmodels install this includes `hardsphere`, `hayter_msa`,
`squarewell`, `stickyhardsphere`, and `two_yukawa`.

### Effective Radius

When using a structure factor, you often need to define an effective radius. You can link this to the form factor's radius.

```python
# Link effective radius to the sphere radius
fitter.set_structure_factor('hardsphere', radius_effective_mode='link_radius')
```

This is an ordinary parameter link (see [Linking parameters](#combining-models-composite-models)):
`get_links()` reports it as `{'radius_effective': 'radius'}`, `radius_effective`
is held at `radius` throughout the fit, and writing to it directly raises. Pass
`radius_effective_mode='unconstrained'` (the default) to fit it independently.

!!! warning "Changed in 0.5"
    Before 0.5 the structure factor ignored the `radius_effective` parameter
    in both modes: sasmodels' product kernel has its own switch, also named
    `radius_effective_mode`, whose default computes the effective radius from
    the form factor instead. IQuana now sets that kernel switch so
    `radius_effective` is used. A fit with a structure factor can therefore
    give different results from 0.4. The difference is largest for
    `'unconstrained'` and for non-spherical form factors. An analysis file
    saved by 0.4 loads with the switch corrected and a warning, and its saved
    fit result is not restored, because it was computed with the old kernel.

### Combining Models (Composite Models)

Datasets with several distinct features - for example a low-Q diffuse
scattering contribution plus a high-Q correlation peak - are often best
described by *several models fitted simultaneously* against the same data.
`set_models()` combines any sasmodels models into one fit:

```python
fitter = IQuana()
fitter.load_data('data.csv')

fitter.set_models('dab', 'peak_lorentz')
fitter.set_param('dab_cor_length', value=50, min=1, max=500, vary=True)
fitter.set_param('dab_scale', value=10, min=0.1, max=100, vary=True)
fitter.set_param('peak_lorentz_peak_pos', value=0.1, min=0.01, max=0.5, vary=True)
fitter.set_param('peak_lorentz_peak_hwhm', value=0.01, min=0.001, max=0.1, vary=True)
fitter.set_param('background', value=0.001, min=0, max=0.1, vary=True)

result = fitter.fit(engine='bumps')
fitter.plot_results(show_components=True)
```

**How the combination works.** With the default `operation='+'` the combined
intensity is

```text
I(q) = scale · [dab_scale·I_dab(q) + peak_lorentz_scale·I_peak(q)] + background
```

The global `scale` and `background` are shared by every component natively
(sasmodels' mixture semantics), while each component carries its own
`<name>_scale`. Varying the global `scale` together with a component scale is
degenerate - only their product is fitted - so `fit()` warns when both are
free. With `operation='*'` the part intensities multiply instead.

**Friendly parameter names.** Every component parameter is prefixed with the
model name (`dab_cor_length`, `peak_lorentz_peak_pos`). Give components custom
names (monikers) with keyword arguments - useful for long model names,
duplicates, or physics labels:

```python
fitter.set_models(small='sphere', large='sphere', shared=['sld', 'sld_solvent'])
fitter.set_param('small_radius', value=20, min=5, max=100, vary=True)
fitter.set_param('large_radius', value=200, min=50, max=1000, vary=True)
fitter.set_param('sld', value=4.0, vary=True)  # one knob drives both spheres
```

**Sharing parameters.** Each name in `shared=[...]` must exist in at least
two components; it becomes a single unprefixed parameter driving all of them
(the per-component versions disappear from the parameter list). This is the
one-line answer to "share SLD across models". Note that polydispersity
configuration stays per-component: after `shared=['radius']`,
`set_pd_param('small_radius', ...)` and `set_pd_param('large_radius', ...)`
still configure the two components independently.

**One component per entry.** Each `set_models()` entry must be a single
component (optionally with `@`, see below). An entry that is itself a
composite expression - e.g. `set_models(diffuse='dab+peak_lorentz',
particle='sphere')` - raises an error, because the two entries would expand
to three kernel components and the monikers could not map 1:1. Pass each
component separately, or use the raw string path
(`set_model('dab+peak_lorentz+sphere')`) with canonical `A_`/`B_`/`C_` names.

**Structure factors on one part.** A component entry may itself contain `@`,
applying a structure factor to that part only:

```python
fitter.set_models('sphere@hardsphere', 'peak_lorentz')
```

(`@` binds tighter than `+`, so this is `(sphere@hardsphere) + peak_lorentz`.)
Applying `set_structure_factor()` to an already-composite model raises an
error: sasmodels cannot express `(A+B)@S`.

**Component curves.** After fitting a `'+'` mixture,
`plot_results(show_components=True)` overlays one dashed curve per component,
each drawn as `scale · part_scale · I_part(q)` (background excluded, shown
implicitly in the total curve). For `'*'` mixtures and atomic models the flag
is a documented no-op.

**Equality links.** For sharing that `shared=` cannot express - linking only
some components, or parameters with different names - use explicit links:

```python
fitter.link_params('large_sld', to='small_sld')  # follower mirrors target
fitter.link_params('shell_sld_core', to='small_sld')  # different names work too
fitter.unlink_params('large_sld')  # escape hatch
```

A follower is forced `vary=False` and mirrors the target's value before,
during, and after the fit; writing it directly raises. It also inherits the
target's uncertainty, because the link makes the two one quantity. Link chains
are not supported.

To relate parameters *across datasets* rather than within one model, see
[Simultaneous Fitting](multifit.md), where the same vocabulary — `share()`,
`link_params()` and `constrain()` — works on qualified `dataset.parameter`
names.

**Raw string syntax (advanced).** `set_model()` accepts sasmodels' native
composite expressions directly and keeps the canonical `A_`/`B_` parameter
names - zero magic when following sasmodels documentation:

```python
fitter.set_model('dab+peak_lorentz')  # A_scale, A_cor_length, B_scale, ...
```

Every atomic name in the expression is validated before loading, with a
nearest-match suggestion for typos.

**Engine support.** Composite models currently work with the `bumps` engine
only; `fit(engine='lmfit')` and `fit_bayesian()` raise `NotImplementedError`
when one is active. Parameter links themselves work with every engine.

See `examples/composite_model_example.py` for a complete runnable example.
For a harder case, four form factors against one dataset, see
`notebooks/four_form_factors.ipynb` (script version:
`examples/four_form_factors_example.py`).

## 2D Data

IQuana fits 2D detector images, I(qx, qy), with the same workflow as 1D
curves. `load_data()` recognises 2D files through sasdata (IGOR/NIST ASCII,
NXcanSAS HDF5, ...), and `set_data()` accepts a sasdata or sasmodels
`Data2D` with flat `qx_data`, `qy_data` and `data` arrays.

```python
from iquana import IQuana, examples

fitter = IQuana()
fitter.load_data(examples.example_path('p123_2d'))
fitter.is_2d            # True
fitter.mask_ring(qmax=0.006)   # beam stop
fitter.mask_invalid()          # 33 pixels with dI = 0

fitter.set_model('sphere')
fitter.set_structure_factor('hardsphere')
fitter.set_param('radius', value=50, min=10, max=200, vary=True)
fitter.set_param('scale', value=0.05, min=1e-6, max=10, vary=True)

fitter.plot_model()     # data | model | residual maps
result = fitter.fit()   # bumps or lmfit
fitter.plot_results()
```

Everything else works as for 1D data: `set_q_range()` now selects an annulus
in |Q|, `set_weighting()` writes the chosen σ for every pixel, `calculate()`
returns one value per pixel (NaN where a pixel is excluded),
`save_results()` writes the fitted pixels with `Qx` and `Qy` columns, and
`save_analysis()`/`load_analysis()` and `report()` include the pixel
selection.

### Selecting pixels

A 2D fit nearly always needs a mask. The selection is held by the fitter, so
the file's own mask is never rewritten, and it is saved with the analysis:

| Call | Effect |
|---|---|
| `mask_ring(qmin=0.0, qmax=0.012)` | exclude pixels with qmin ≤ \|Q\| ≤ qmax |
| `mask_box(qx=(-0.01, 0.01), qy=None)` | exclude a box (an omitted interval is unbounded) |
| `mask_invalid()` | exclude pixels whose dI is zero or not finite |
| `set_mask(array_or_callable)` | replace the user exclusions (`True` = excluded, or `f(qx, qy)`) |
| `reset_mask()` | drop the user exclusions; the file's mask still applies |
| `get_mask()` | pixel counts and the exclusion array |

Ring, box and invalid masks add to each other. The pixel at |Q| = 0 is always
excluded: sasmodels cannot evaluate it reliably. Nothing is masked
automatically, so data with zero-dI pixels has to be masked (or weighted
differently) before the bumps engine can fit it; the error message says so.

sasdata's 2D readers mark *included* pixels with `mask = True`, sasmodels the
*excluded* ones. IQuana reads the convention from the class (sasdata
`Data2D`: included; anything else: excluded). For a sasdata object whose
mask `sasmodels.data.load_data()` already flipped, pass
`set_data(data, mask_convention='exclude')`.

### Resolution on 2D data

| Mode | 2D behaviour |
|---|---|
| `'data'` | smear with the file's radial and azimuthal widths (`dqx_data`, `dqy_data`) when both are present; warn and evaluate unsmeared otherwise |
| `'none'` | unsmeared |
| `'pinhole'` | radial = azimuthal = `dq_over_q · \|Q\|`, an isotropic approximation |
| `'slit'` | refused: slit smearing is a 1D geometry |

sasmodels reads `dqx_data` and `dqy_data` as the widths **parallel and
perpendicular to Q**, not along x and y. 2D smearing oversamples every pixel;
`set_resolution(..., accuracy='low' | 'med' | 'high' | 'xhigh')` chooses
12, 30, 60 or 200 evaluations per pixel (default `'low'`). The setting can be
given at any time and has no effect on 1D data.

### From 2D to 1D

Three averages turn an image into 1D data. Each is a method of the fitter, which
uses the fitter's pixel selection, Q range and resolution setting, and a
function in `data_ops` for a bare dataset:

| Call | Gives |
|---|---|
| `circular_average(bins=None, log=False)` | I(Q) over the whole detector, a `Data1D` |
| `sector_average(phi, half_width=10, mirror=True, bins=None, log=False)` | I(Q) inside a sector, a `Data1D` |
| `annular_average(qmin, qmax, bins=36)` | I(φ) inside a ring, an `AnnularAverage` |
| `plot_cuts(*cuts)` | the regions outlined on the image, next to the curves |

```python
fitter = examples.load_fitter('sanspol_plus')     # beam stop masked

iq     = fitter.circular_average()
along  = fitter.sector_average('horizontal')      # 0° ± 10°, both sides of the beam
across = fitter.sector_average('vertical')        # 90° ± 10°
ring   = fitter.annular_average(0.02, 0.04)

fitter.plot_cuts(along, across, ring)              # did I cut where I meant to?
anisotropic = data_ops.subtract(across, along)     # same Q grid: no rebinning

one_d = IQuana()
one_d.set_data(across)                             # an ordinary 1D fit from here on

aniso = ring.fit_sin2()                            # I = A + B·sin²(φ − φ₀)

# Without a fitter:
iq = data_ops.circular_average(examples.load('p123_2d'), qmin=0.006)
```

The I(Q) cuts are fit-ready `Data1D` objects: `set_data()`,
`MultiFitter.add()`, `fit_series()`, `modelfree`, P(r) and
`data_ops.subtract()` take them as they are, and a fit to a cut saves and
reloads with its provenance.

**Angles** are in degrees, anticlockwise from +Qx, as for the magnetic
parameters. Any finite value is accepted (370 means 10); `'horizontal'` and
`'vertical'` are 0 and 90. These are detector directions: which one is the
field depends on the instrument. A sector holds the pixels with
phi − half_width ≤ angle < phi + half_width; `mirror=True` adds the sector on
the other side of the beam, pooled with it. No result has negative Q.

**Pixels.** The fitter methods use exactly the pixels a 2D fit uses: the file
mask, `mask_ring()` and the other masks, and the Q range of `set_q_range()`
(the ring of `annular_average()` is given by its own `qmin` and `qmax`). For
other limits on one cut, call the function:
`data_ops.circular_average(fitter.data, qmin=..., mask=fitter.get_mask()['excluded'])`.
The functions take `mask=` (a boolean array, True = excluded, or
`f(qx, qy)`) and `mask_convention=` as `set_data()` does. A pixel belongs to
the bin its centre falls in. Each bin holds the plain mean of its pixels,
with σ = √(Σσᵢ²) / N.

**One grid per image.** The bin edges depend on the image and on `bins` only,
never on the sector, the mask or the Q range, so every cut of one image has the
same Q values. The Q value of a bin is the mean |Q| of a fully covered ring
between its edges, (2/3)(b³ − a³)/(b² − a²).

| `bins` | Grid |
|---|---|
| `None` | from Q = 0 outward, each bin as wide as the local pixel pitch |
| an integer | that many equal bins from the smallest \|Q\| to the largest; equal in log Q with `log=True` |
| an array | the edges as given |
| a cut | the grid of that cut: how a second file is put on the grid of the first |
| any `Data1D` | edges halfway between its Q values, and its Q values as x: how a cut lands on the points of a reduced 1D file |

The default follows the pixels: the merged two-distance S50 images get bins
0.00104 Å⁻¹ wide at low Q and about 0.0039 above Q ≈ 0.1, and the log line
says "2 pixel pitches". Two files from the same detector setting are not the
same image (their coordinates differ by rounding, the beam centre moves), so
put them on one grid before subtracting:

```python
minus = examples.load_fitter('sanspol_minus')
cross_term = data_ops.subtract(minus.sector_average('vertical', bins=across), across)
```

**Empty and edge bins.** A bin without pixels stays in the curve as NaN, which
IQuana masks everywhere: it is neither fitted nor plotted, and the data summary
says "151 (104 with data)". A bin that the beam stop, a mask or the detector
edge cuts through is dropped as well (NaN, counted as an *edge bin*) when the
mean |Q| of its pixels is more than 2 % from the bin's Q value, because that Q
value no longer describes its pixels. The same test drops the odd fully covered
bin close to the beam, where a ring holds only a few pixels. A Q limit never
leaves a half-filled bin: a bin that `qmin` or `qmax` cuts through is left out
whole.

**Uncertainties.** Whether the image has dI is decided as everywhere in IQuana:
an all-zero column, which is how sasdata stores a missing one, counts as none.

- *Without dI*, a bin's uncertainty is the standard error of the mean of its
  pixels (warning `uncertainties_from_scatter`). The scatter also holds the
  slope of I(Q) across the bin and any variation with angle, so it
  overestimates the error, most of all for an annulus. Bins with fewer than 5
  pixels are left out.
- *Pixels with dI = 0* are kept, as the fitter keeps them, and counted
  (warning `zero_uncertainty_pixels`). They add nothing to Σσ², so the dI of a
  bin holding them is too small. If they are dead pixels, call
  `mask_invalid()` first.
- The formula takes pixels as independent. An image that was regridded during
  reduction has correlated neighbours, and its dI comes out too small.

**Resolution.** The fitter methods follow `set_resolution()`: with `'data'`
the file's radial width `dqx_data`, with `'pinhole'` a width
`dq_over_q·|Q|` per pixel, with `'none'` no dQ. The cut's dQ is then
√(mean(σ∥²) + mean((|Q| − Q_bin)²)): the pixel width plus the spread of |Q|
inside the bin. None of the bundled 2D files has dQ, so
`set_resolution('pinhole', dq_over_q=...)` on the 2D fitter is the usual
route. The `data_ops` functions know only the file column. Without a width the
cut has no dQ, and the log line says so.

**What a sector measures on anisotropic data.** A sector returns the mean over
its opening. On I = A + B·sin²θ (θ from the field) a sector across the field
gives A + B·½(1 + sin 2w / 2w) and one along it A + B·½(1 − sin 2w / 2w), for
half-width w:

| `half_width` | across: A + B × | along: A + B × |
|---|---|---|
| 5° | 0.997 | 0.003 |
| 10° | 0.990 | 0.010 |
| 20° | 0.960 | 0.040 |
| 30° | 0.914 | 0.086 |
| 45° | 0.818 | 0.182 |

At low Q a narrow sector holds few pixels (4 per bin in the first bins of a
±10° sector of `p123_2d`), so the opening actually sampled there is only
approximately the one asked for. Use coarser `bins` or a wider sector when the
low-Q points matter.

**The annular average** is I(φ): bin centres in degrees, a bin centred on 0°.
It is not a `Data1D`, since the angles are not Q values, so `set_data()`,
`modelfree` and P(r) refuse it. It has `format_summary()`, `plot()`,
`save_csv()` and `fit_sin2()`. Every angular bin averages the whole ring, so
if the bins hold different radii (the ring passes the detector edge, or is
narrow compared with the pixels) a slope of I(Q) shows as variation with
angle; warning `uneven_ring` says so when the mean |Q| varies by more than 5 %
between angular bins.

**`fit_sin2()`** fits I(φ) = A + B·sin²(φ − φ₀) by weighted linear least
squares, corrected for the width of the angular bins. With φ₀ free, B is
positive and φ₀ is **the direction of least intensity**, which is the field
only where the physics makes B positive. On the S50 ring 0.02 to 0.04 Å⁻¹ the
free fit gives φ₀ ≈ 0° for I⁺ and the unpolarised beam but 90° for I⁻, for one
and the same field. Fit φ₀ on the unpolarised or I⁺ ring, then pass it on:

```python
direction = plus.annular_average(0.02, 0.04).fit_sin2().phi0
minus.annular_average(0.02, 0.04).fit_sin2(phi0=direction)   # B < 0
```

When B is below 3 σ the direction is not determined: warning
`weak_anisotropy`, and φ₀ gets no error bar. The result has `a`, `b`, `phi0`
and their errors, `ratio` = B / A, `format_summary()`, `report()` and
`plot()`.

**Arithmetic on cuts.** Cuts of one image subtract at once. sasdata propagates
the uncertainty as for independent datasets, which is wrong when the two cuts
share pixels (a circular average minus a sector, two overlapping sectors):
warning `shared_pixels`. The along and across sectors of the example share
none. Within one spin channel, `subtract(across, along)` is the anisotropic
part of that channel, |M|² ∓ 2·Re(N M*) for a saturated sample, not the
magnetic scattering alone; see "Magnetic (Polarised) SANS".

**Isotropy.** P(r), the invariant and Porod assume isotropic scattering. On a
sector of anisotropic data they run, but the numbers are not the quantities
their names promise. Use a circular average of an isotropic sample for them.

**Other warnings.** `one_sided`: `mirror=True` but one of the two sectors has
no usable pixel. `sides_differ`: the two sides of a mirrored sector differ
significantly *and* by more than 2 % (median); the message lists the possible
causes (beam centre, gravity, detector efficiency, scattering that is not
centrosymmetric) and suggests comparing `mirror=False` at φ and φ + 180.
`partial_ring`: less than half of a ring has pixels.

#### Differences from SasView

SasView's slicers use sasdata's averagers, which give different numbers in
some cases. A mismatch there is not an IQuana bug:

- SasView's circular average uses only the pixels with qy ≥ 0, and ignores the
  mask unless asked.
- Its annular (Ring) average reports angles shifted by 180°.
- Its folded sector weights the two sides equally whatever their pixel counts,
  and fails when one side is empty; IQuana pools the pixels of both sides.
- A pixel with dI = 0 gets dI = √|I| there; IQuana keeps the zero and says so.
- SasView's unfolded sector plots the second side at negative Q; IQuana never
  returns negative Q.

### What stays 1D

`compare()`, `plot_posterior_predictive()`, `fit_series()`, the `data_ops`
arithmetic, `modelfree` and P(r) inversion accept 1D data only and say so; a
circular or sector average of the image is the way in. `MultiFitter` takes 2D
data; see [2D and polarised data](multifit.md#2d-and-polarised-data). Composite models
(`set_models()`) still need the bumps engine. Component maps
(`show_components=True`) are not drawn for 2D data.

### Speed

A detector image has thousands of pixels, and the cost multiplies:

| Configuration (sphere, 31 000 pixels) | Time per evaluation |
|---|---|
| unsmeared | about 1 ms |
| unsmeared, `radius_pd` with 35 points | about 30 ms |
| magnetic, unpolarised beam, unsmeared | about 16 ms |
| magnetic, unpolarised, 5 % pinhole, `accuracy='low'` | about 200 ms |
| the same with `accuracy='high'` | about 3 s |

An `amoeba` fit takes a few hundred evaluations; `fit_bayesian()` takes
10⁴–10⁵, which can mean hours once smearing or polydispersity is on. Mask the
beam stop, restrict the |Q| range to where the information is, and start
unsmeared. Fewer fitted pixels change the likelihood and the uncertainties,
so treat that as an analysis choice, not a free speed-up.

## Magnetic (Polarised) SANS

sasmodels adds magnetic parameters to every compiled model with an SLD, and
evaluates them **for 2D data only**. IQuana exposes them when you ask:

```python
fitter = examples.load_fitter('sanspol_plus')   # S50 nanoparticles, I+ channel
# ...or by hand:
fitter.set_model('sphere')
fitter.supports_magnetism()          # True
fitter.get_magnetic_parameters()     # ['up_frac_i', 'up_frac_f', 'up_theta', 'up_phi',
                                     #  'sld_M0', 'sld_mtheta', 'sld_mphi', ...]
fitter.enable_magnetism(beam='sanspol+', efficiency_in=0.95)
fitter.set_param('sld_mtheta', value=90)                    # M in the detector plane
fitter.set_param('sld_M0', value=1.0, min=0.01, max=5, vary=True)
result = fitter.fit()
fitter.enable_magnetism(False)       # hides them again; values are remembered
```

The parameters:

| Parameter | Meaning |
|---|---|
| `up_frac_i`, `up_frac_f` | fraction of spin-up neutrons before and after the sample |
| `up_theta`, `up_phi` | direction of the polarisation axis **P** (degrees) |
| `<sld>_M0` | magnetic SLD of that region, 10⁻⁶ Å⁻² |
| `<sld>_mtheta`, `<sld>_mphi` | direction of that region's magnetisation **M** (degrees) |

**Convention.** z is the beam axis and x, y are the detector axes. A
direction (θ, φ) is (sin θ cos φ, sin θ sin φ, cos θ): θ from the beam, φ
from +x, for **M** and **P** alike. The defaults put **P** along +x and **M**
along the beam. This is what the sasmodels code computes; its
`magnetism.rst` writes **M** differently.

**Beam presets.** `beam=` sets the two spin fractions: `'unpolarised'`
(0.5 / 0.5), `'sanspol+'` and `'sanspol-'` (polariser, no analyser),
`'pa++'`, `'pa--'`, `'pa+-'`, `'pa-+'` (full polarisation analysis),
scaled by `efficiency_in` / `efficiency_out`. Without a preset the sasmodels
defaults (0 / 0) apply and a fit warns about them.

**Checks before a fit.**

- In channels where the nuclear term is weighted differently from 1 (spin
  flip, imperfect analysers), a fit whose magnetisation can reach zero is
  refused. At M0 = 0 sasmodels switches to its non-magnetic kernel, which
  ignores the polarisation, so the model would jump there. Give a varied
  `*_M0` a range that excludes zero.
- A varied magnetic parameter the model does not respond to is reported:
  `mphi` with **M** along the beam, `up_theta`/`up_phi` with an unpolarised
  beam, `M0` when **M** is perpendicular to **P** in a non-spin-flip channel, and
  so on. The non-spin-flip channels only see the part of **M** along **P**.
- Only the difference of collinear particle and solvent magnetisations
  matters, just as for nuclear SLDs.

**Lifecycle.** Loading 1D data disables magnetism with a warning and keeps the
values; loading 2D data again does not re-enable it. Disabling drops links
that involve magnetic parameters. Magnetic values are saved with an analysis
while magnetism is enabled. In `set_models()` the magnetic parameters get the
component prefixes (`small_sld_M0`); `shared=` may name them
(`shared=['sld_solvent', 'sld_solvent_M0']`), and sharing a nuclear SLD does
not share its magnetisation.

**Sectors and rings.** Cuts along and across the field are often the first
look at a magnetic image. For a saturated sample with the field in the detector
plane, the unpolarised `across − along` is the magnetic term, and I⁻ − I⁺
across the field the nuclear-magnetic cross term. A cut of a second file goes
on the grid of the first with `bins=`:

```python
plus, unpol, minus = (examples.load_fitter(f'sanspol_{c}') for c in ('plus', 'unpol', 'minus'))
across = plus.sector_average('vertical')
magnetic = data_ops.subtract(unpol.sector_average('vertical', bins=across),
                             unpol.sector_average('horizontal', bins=across))
cross_term = data_ops.subtract(minus.sector_average('vertical', bins=across), across)
```

`annular_average(...).fit_sin2()` measures the sin² anisotropy; see "From 2D
to 1D" for what its φ₀ means in each channel.

To fit several spin channels of one sample together, with the nuclear and
magnetic parameters shared between them, use `MultiFitter`: see
[2D and polarised data](multifit.md#2d-and-polarised-data).

**Not yet.** Models with vector SLDs (`core_multi_shell`, `onion`), and the
beta approximation of structure factors in 2D.

See `notebooks/magnetic_2d_fitting.ipynb` and
`examples/magnetic_2d_example.py` for a complete walk-through, and
`notebooks/averaging_2d.ipynb` and `examples/averaging_example.py` for the
averages.

## Polydispersity

IQuana supports polydispersity, which models size distributions in your samples. Many real samples have a distribution of particle sizes rather than a single monodisperse size.

### Checking Polydispersity Support

Not all model parameters support polydispersity. Check which parameters are polydisperse:

```python
# Check if model supports polydispersity
if fitter.supports_polydispersity():
    # Get list of polydisperse parameters
    pd_params = fitter.get_polydisperse_parameters()
    print(f'Polydisperse parameters: {pd_params}')
```

### Configuring Polydispersity

Configure polydispersity for a specific parameter:

```python
# Set polydispersity width (relative, 0.0 = monodisperse, 0.1 = 10% width)
fitter.set_pd_param('radius', pd_width=0.1)

# Configure all PD options
fitter.set_pd_param(
    'radius',
    pd_width=0.15,  # 15% polydispersity
    pd_n=50,  # Number of quadrature points (default: 35)
    pd_nsigma=4.0,  # Number of sigmas to include (default: 3.0)
    pd_type='gaussian',  # Distribution type
    vary=True,  # Allow pd_width to vary during fitting
)

# Get current PD configuration
pd_config = fitter.get_pd_param('radius')
print(
    pd_config
)  # {'pd': 0.15, 'pd_n': 50, 'pd_nsigma': 4.0, 'pd_type': 'gaussian', 'vary': True, 'active': True}
```

### Distribution Types

IQuana supports several polydispersity distribution types:

- `gaussian` - Gaussian/normal distribution (default)
- `rectangle` - Uniform/rectangular distribution
- `lognormal` - Log-normal distribution
- `schulz` - Schulz distribution (common for polymers)
- `boltzmann` - Boltzmann distribution

```python
# Use Schulz distribution for polymer samples
fitter.set_pd_param('radius', pd_width=0.2, pd_type='schulz')
```

### Enabling/Disabling Polydispersity

Polydispersity is off for a freshly loaded model. The first `set_pd_param()`
call that asks for it (a `pd_width` above zero or `vary=True`) switches it on.
Once you switch it off explicitly, it stays off: further `set_pd_param()` calls
still store their settings but warn that they take no part in the fit until you
enable it again.

You can globally enable or disable polydispersity:

```python
# Enable polydispersity globally
fitter.enable_polydispersity(True)

# Check if enabled
if fitter.is_polydispersity_enabled():
    print('Polydispersity is enabled')

# Disable polydispersity (values are preserved)
fitter.enable_polydispersity(False)
```

### Viewing Polydispersity Parameters

Display all polydispersity parameter settings:

```python
# Print PD parameter table
fitter.get_pd_params()
```

### Fitting with Polydispersity

When fitting with polydispersity, you can choose to fix or vary the polydispersity width:

```python
# Set up model and polydispersity
fitter.set_model('sphere')
fitter.set_param('radius', value=50, min=10, max=200, vary=True)
fitter.set_pd_param('radius', pd_width=0.1, vary=True)  # Fit the PD width; switches PD on

# Fit - will optimize both radius and radius_pd
result = fitter.fit(engine='bumps')
```

## Bayesian / Uncertainty Analysis

Beyond point estimates, IQuana can sample the full posterior
distribution of the varying parameters with the DREAM Markov chain Monte
Carlo sampler (via BUMPS, which is already a dependency - no extra
installs needed).

### Running a Bayesian Fit

```python
fitter.load_data('my_sans_data.csv')
fitter.set_model('sphere')
fitter.set_param('radius', value=50, min=10, max=200, vary=True)
fitter.set_param('scale', value=0.1, min=0.01, max=1.0, vary=True)

# Sample the posterior with DREAM
result = fitter.fit_bayesian(samples=10000, burn=200)
```

`fit_bayesian()` prints the usual fit report plus a posterior
table with the mean, median, standard deviation, 68%/95% credible
intervals, and convergence diagnostics (R-hat, effective sample size) for
each sampled parameter. The `cov` on a Bayesian result is the **sample**
covariance of the posterior draw rather than a Jacobian estimate
(`cov_source` reads `'posterior sample'`), and the `message` carries the
sampler settings and the largest R-hat. The reported parameter values are the best
(maximum-likelihood) posterior sample, and `stderr` is the posterior 68%
credible half-width.

Sampler controls:

- `samples`: number of posterior samples to draw (default 10000)
- `burn`: burn-in generations discarded before sampling (default 200)
- `thin`: keep every nth sample (default 1)
- `pop`: chain population scale per varying parameter (default 10)

### Posterior Displays

All five displays follow the same `show` convention as `plot_results()`
and return Plotly figures:

```python
# Corner plot: marginal densities + pairwise sample clouds
fitter.plot_posterior_pairs()
fitter.plot_posterior_pairs(params=['radius', 'scale'])  # subset

# Marginal posterior for a single parameter
fitter.plot_param_distribution('radius')

# Posterior predictive check: 95% credible band over the data
fitter.plot_posterior_predictive()  # band only
fitter.plot_posterior_predictive(style='band+draws')  # band + sampled curves
fitter.plot_posterior_predictive(n_draws=100)  # more model evaluations

# Correlation heatmap of the sampled parameters
fitter.plot_param_correlations()

# MCMC chain traces (convergence check)
fitter.plot_trace()
```

Note: `plot_posterior_predictive()` re-evaluates the model once per draw,
so large `n_draws` values can be slow, especially with polydispersity
enabled.

### Accessing the Posterior Programmatically

```python
posterior = fitter.get_posterior()

posterior.labels  # sampled parameter names (chain order)
posterior.samples  # ndarray [n_samples, n_params]
posterior.ci_95  # {name: (low, high)} 95% credible intervals
posterior.diagnostics  # {name: {'r_hat': ..., 'ess': ...}}

print(posterior.format_summary())

# Export the raw chain for external analysis (e.g. corner, arviz, pandas)
posterior.save_posterior_csv('posterior_chain.csv')
```

`save_results()` also includes the credible intervals in the CSV header
after a Bayesian fit.
