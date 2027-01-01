"""
SANS Model Fitter - A flexible template for fitting SANS data with SasModels

This module provides a unified interface for fitting SANS data using different
optimization engines (BUMPS, LMFit) with any model from the SasModels library.
"""

import copy
import dataclasses
import difflib
import functools
import logging
import os
import re
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from plotly.graph_objects import Figure

# SasModels and SasData imports
from sasmodels import core
from sasmodels.core import load_model
from sasmodels.direct_model import DirectModel

from . import plotting
from .console import ANGSTROM, ARROW, CHI_SQUARED, INVERSE_ANGSTROM, OK, SIGMA, logger
from .data import averaging
from .data.loader import (
    get_fit_index,
    has_real_data,
    load_sans_dataset,
    normalize_sans_data,
)
from .data.provenance import DataSource, fingerprint_arrays
from .data.resolution import ResolutionSetting, apply_resolution, validate_resolution
from .data.selection import (
    Selection,
    box,
    mask_from,
    ring,
    validate_2d,
    zero_uncertainty,
)
from .data.sesans import describe_transform, with_finer_transform
from .data.view import axis_text, intensity, is_2d, is_sesans, n_points, q_magnitude, uncertainty
from .data.weighting import WeightingSetting, apply_weighting, validate_weighting
from .fitting import (
    BUMPS_METHODS,
    DEFAULT_BUMPS_METHOD,
    DEFAULT_DREAM_BURN,
    DEFAULT_DREAM_POP,
    DEFAULT_DREAM_SAMPLES,
    DEFAULT_DREAM_THIN,
    SCIPY_AVAILABLE,
    SCIPY_METHODS,
    fit_bumps,
    fit_bumps_dream,
    fit_scipy,
)
from .fitting.base import (
    at_bound,
    extract_fit_index,
    pd_is_active,
    reduced_chisq,
    select_fit_points,
)
from .fitting.theory import (
    build_model_parameters,
    evaluate_theory,
    preview_quality,
    scatter_to_full_length,
    theory_data,
    theory_data_2d,
)
from .modeling.magnetism import beam_fractions, channel_factor
from .modeling.parameters import ParameterManager
from .modeling.structure_factor import validate_radius_effective_mode
from .persistence import build_fit_context, read_analysis, write_analysis
from .plotting import DEFAULT_POSTERIOR_PREDICTIVE_DRAWS, format_reduced_chisq, plot_fit
from .report import RESIDUAL_RUNS_MIN_POINTS, FitReport, residual_runs
from .reporting import Report, format_for, warn_if_no_image
from .reporting import render as render_report
from .results import (
    PREVIEW_ENGINE,
    FitArtifacts,
    FitResultContract,
    PosteriorSummary,
    resolve_fit_index,
    save_fit_result,
)

if TYPE_CHECKING:
    from .series_results import SeriesResult
    from .suggest import ModelSuggestions


def get_all_models() -> list[str]:
    """
    Fetch all available models from sasmodels.

    Returns:
        List of model names

    Raises:
        Exception: Whatever ``sasmodels.core.list_models()`` raises. A broken
            sasmodels installation surfaces as an error rather than as an
            empty model list.
    """
    return sorted(core.list_models())


@functools.lru_cache(maxsize=1)
def get_structure_factors() -> tuple[str, ...]:
    """Return the structure-factor model names available in sasmodels.

    Derived from sasmodels rather than a hardcoded whitelist: every built-in
    model whose ``ModelInfo.structure_factor`` flag is set (via
    ``sasmodels.core.load_model_info``). New structure factors added upstream
    (e.g. ``two_yukawa``) are picked up automatically, so this list cannot go
    stale. The result is cached; the immutable tuple prevents accidental
    mutation of the cached value.

    Returns:
        Sorted tuple of structure-factor names.
    """
    return tuple(
        sorted(name for name in core.list_models() if core.load_model_info(name).structure_factor)
    )


def _validate_model_expression(model_name: str) -> None:
    """Validate atomic model names in a (possibly composite) expression.

    Splits on top-level ``+``/``*`` and on ``@`` (product parts). Only parts
    that look like plain model identifiers are checked against
    ``sasmodels.core.list_models()``; unknown names raise a ``ValueError``
    with a nearest-match suggestion. Anything else — custom plugin-model
    paths, parenthesized or scaled expressions — is passed through for
    ``sasmodels.core.load_model`` to accept or reject, since it is the
    authority on those forms.
    """
    available = set(core.list_models())
    for part in re.split(r'[+*]', model_name):
        part = part.strip()
        if not part:
            raise ValueError(f"Invalid model expression '{model_name}': empty component.")
        for atomic in part.split('@'):
            atomic = atomic.strip()
            if not atomic:
                raise ValueError(f"Invalid model expression '{model_name}': empty component.")
            if not re.fullmatch(r'[A-Za-z_]\w*', atomic):
                continue  # custom path or expression form — load_model decides
            if atomic not in available:
                suggestions = difflib.get_close_matches(atomic, available, n=1)
                hint = f" Did you mean '{suggestions[0]}'?" if suggestions else ''
                raise ValueError(f"Unknown model '{atomic}' in '{model_name}'.{hint}")


def _interval(name: str, interval: Any) -> tuple[float, float] | None:
    """A ``(low, high)`` mask interval as plain floats, rejecting NaN limits."""
    if interval is None:
        return None
    low, high = (float(limit) for limit in interval)
    if np.isnan(low) or np.isnan(high):
        raise ValueError(f'{name} limits must not be NaN, got ({low!r}, {high!r}).')
    return low, high


LMFIT_AVAILABLE = SCIPY_AVAILABLE
if not LMFIT_AVAILABLE:
    warnings.warn('scipy not available. Only bumps engine will work.', stacklevel=2)

#: How the post-fit warnings about bounds and convergence begin. Named so a
#: caller that reports these conditions itself (a series fit flags them per
#: row) can tell them from other warnings without a second copy of the text.
BOUND_WARNING = 'Fitted parameter(s) at a bound:'
#: How the warning of IQuana._warn_if_transform_sensitive begins.
TRANSFORM_WARNING = 'The SESANS curve depends on the integration limit:'
#: The share of the curve's depth a finer transform may change it by unnoticed.
TRANSFORM_SENSITIVITY = 0.01
CONVERGENCE_WARNING = 'The optimizer did not report convergence:'


def _count_points(y: Any) -> str:
    """'91' or, for a curve with NaN rows (a cut's empty bins), '91 (61 with data)'."""
    values = np.asarray(y, dtype=float)
    with_data = int(np.isfinite(values).sum())
    return (
        str(values.size) if with_data == values.size else f'{values.size} ({with_data} with data)'
    )


class IQuana:
    """
    A flexible SANS model fitter that works with any SasModels model.

    Features:
    - Loads data from various file formats (CSV, XML, HDF5)
    - Model-agnostic: works with any model from SasModels library
    - Supports multiple fitting engines (BUMPS, LMFit)
    - User-friendly parameter management

    For model-free P(r) inversion (pair distance distribution analysis), see
    :mod:`iquana.inversion`, and for Guinier, Porod, Kratky and invariant
    analysis :mod:`iquana.modelfree`. Both operate directly on datasets
    (``fitter.data`` or ``data_ops`` results) and need no model setup.

    Example:
        >>> fitter = IQuana()
        >>> fitter.load_data('my_sans_data.csv')
        >>> fitter.set_model('cylinder')
        >>> fitter.set_param('radius', value=20, min=1, max=100)
        >>> fitter.set_param('length', value=400, min=10, max=1000)
        >>> result = fitter.fit(engine='bumps')
        >>> fitter.plot_results()
    """

    def __init__(self):
        """Initialize the fitter."""
        self.data = None
        self.kernel = None
        self.fit_result = None
        # Where self.data came from, recorded at ingestion by load_data() and
        # set_data(); None until one of them runs. See data/provenance.py.
        self._data_source: DataSource | None = None
        self._fit_contract: FitResultContract | None = None
        self._fitted_model = None
        self._full_q_range: tuple[float, float] | None = None
        # The (qmin, qmax) given to the last successful set_q_range(), None for
        # an end that was not given. The resolved range lives on the dataset;
        # this is what the user asked for, so a saved analysis or a series can
        # replay it on another dataset and an open end stays open.
        self._q_range_request: tuple[float | None, float | None] | None = None
        # 2D data only: which pixels the fit excludes. Fitter state, so the
        # caller's mask is never rewritten (see data/selection.py).
        self._selection: Selection | None = None

        # Resolution is an analysis choice, like the model and the parameters:
        # it lives on the fitter and survives load_data()/set_data(). The
        # default 'data' means "whatever the loaded dataset carries", so it
        # keeps doing the right thing when the dataset is swapped.
        self._resolution = ResolutionSetting()
        # Weighting is the same kind of choice: which sigma divides each
        # residual. The default 'dI' means "the loaded dataset's own column".
        self._weighting = WeightingSetting()

        # Parameter management delegated to ParameterManager
        self._param_manager = ParameterManager()

    def load_data(self, filename: str, dataset: int | str = 0) -> None:
        """
        Load SANS data from a file.

        Supports CSV, XML, and HDF5 formats through sasdata. Columnar text/CSV
        files are interpreted in the order Q, I, dI, dQ (per the sasdata ASCII
        convention) — a file whose third column is dQ rather than dI will have
        its uncertainties and resolution swapped. Check the column summary
        printed after loading.

        Files may hold several datasets (e.g. CanSAS XML with multiple
        ``SASentry`` blocks). Pass *dataset* to select one by 0-based index or
        by name (title, run id or filename); the first dataset is used by
        default. If the file contains more than one dataset, a warning lists
        them all.

        Args:
            filename: Path to the data file
            dataset: Which dataset to load — a 0-based index or a name (title,
                run id or filename). Defaults to the first dataset.

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the data cannot be loaded or is invalid
        """
        loaded = load_sans_dataset(filename, dataset=dataset)
        selection = self._new_selection(loaded.data, None)
        self._check_measurement_setup(loaded.data)
        self.data = loaded.data
        self._adopt_data(selection)
        # Recorded here because nothing downstream can recover it: the selector
        # is resolved to a position and dropped, and the dataset's own
        # .filename metadata is not an authoritative path.
        self._data_source = DataSource.from_file(
            filename,
            self.data,
            requested=dataset,
            index=loaded.index,
            n_datasets=loaded.n_datasets,
        )
        logger.info(self._data_summary(f'{OK} Loaded data from {filename}'))

    def set_data(self, data: Any, mask_convention: str | None = None) -> None:
        """
        Use an in-memory dataset for fitting.

        This is the injection point for datasets that were not loaded from a
        file: results of dataset arithmetic (see :mod:`iquana.data.ops`),
        simulated data, or any sasdata ``Data1D`` built programmatically. The
        dataset is validated, and the fitter's copy is normalized
        (``qmin``/``qmax``/``mask`` are recomputed as needed) so it is
        fit-ready.

        The object passed in is never modified: the fitter keeps a shallow
        copy that shares its arrays but holds its own ``qmin``, ``qmax`` and,
        for 1D data, ``mask``. So calling ``set_data`` twice on the same
        object, or giving one object to several fitters, is safe: each keeps
        its own Q range and masks. A 2D object's mask is read once into the
        fitter's pixel selection and never rewritten.

        Args:
            data: A sasdata ``Data1D`` object with populated ``x`` and ``y``
                arrays, a ``Data2D`` with flat ``qx_data``, ``qy_data`` and
                ``data`` arrays, or any object with a ``to_data1d()`` method,
                such as a :class:`~iquana.structure.ScatteringProfile` from
                the Generic Scattering Calculator, which is converted first. A
                computed curve has no dI and no dQ, so choose the weighting
                and resolution before fitting it (``set_weighting('abs')``,
                ``set_resolution('none')``).
            mask_convention: 2D only. How to read the object's ``mask``:
                ``'include'`` (True = pixel used, sasdata's readers) or
                ``'exclude'`` (True = pixel excluded, sasmodels). The default
                follows the class: sasdata ``Data2D`` is ``'include'``,
                anything else ``'exclude'``. Pass ``'exclude'`` for a sasdata
                object whose mask ``sasmodels.data.load_data`` already flipped.

        Raises:
            TypeError: If the object lacks ``x``/``y`` (1D) or
                ``qx_data``/``qy_data``/``data`` (2D) arrays.
            ValueError: If the arrays are empty, have mismatched lengths, or
                contain non-positive Q values (1D) or non-finite coordinates
                (2D), or every 2D pixel is excluded.
        """
        if isinstance(data, averaging.AnnularAverage):
            raise TypeError(averaging.ANNULAR_NOT_A_CURVE)
        if hasattr(data, 'to_data1d') and not hasattr(data, 'x'):
            data = data.to_data1d()
        if is_2d(data):
            selection = self._new_selection(data, mask_convention)
            # A shallow copy: it shares the arrays, which IQuana never writes,
            # but holds its own qmin/qmax, so fitters given the same object
            # keep independent Q ranges.
            self.data = copy.copy(data)
            self._adopt_data(selection)
        else:
            self._ingest_1d(data, mask_convention)
        # Replaces any file provenance: this dataset did not come from a path,
        # and inferring one from its metadata would be wrong (data_ops results
        # carry an operation string in .filename, not a file).
        self._data_source = DataSource.from_memory(self.data)
        label = getattr(data, 'title', '') or getattr(data, 'filename', '') or 'in-memory dataset'
        summary = self._data_summary(f'{OK} Data set: {label}')
        if self._data_source.is_computed_curve() and not has_real_data(self.data.dy):
            summary += (
                "\n  Computed curve: fit it with set_weighting('abs') and "
                "set_resolution('none'), or attach dI with to_data1d(dI=...)"
            )
        logger.info(summary)

    def _ingest_1d(self, data: Any, mask_convention: str | None) -> None:
        """Validate and normalize 1D *data* into ``self.data``."""
        if mask_convention is not None:
            raise ValueError('mask_convention applies to 2D data only.')
        x = getattr(data, 'x', None)
        y = getattr(data, 'y', None)
        if x is None or y is None:
            raise TypeError('Dataset must have populated x and y arrays.')
        x = np.asarray(x)
        y = np.asarray(y)
        if x.size == 0 or y.size == 0:
            raise ValueError('Dataset is empty: x and y must contain data points.')
        if x.size != y.size:
            raise ValueError(f'x and y have different lengths ({x.size} vs {y.size}).')
        if np.any(x[np.isfinite(x)] <= 0):
            raise ValueError('Q values must be positive.')
        if x.size < 5:
            warnings.warn(
                f'Dataset has only {x.size} points; fits may be unreliable.',
                stacklevel=2,
            )

        # normalize_sans_data() and set_q_range() set qmin/qmax/mask on the
        # dataset; a shallow copy keeps those off the caller's object, so
        # fitters given the same object keep independent Q ranges and masks.
        prepared = normalize_sans_data(copy.copy(data))
        self._check_measurement_setup(prepared)
        self.data = prepared
        self._adopt_data(None)

    @property
    def is_2d(self) -> bool:
        """True when the loaded dataset is 2D detector data."""
        return is_2d(self.data)

    @property
    def is_sesans(self) -> bool:
        """True when the loaded dataset is SESANS (or reduced SEMSANS) data."""
        return is_sesans(self.data)

    @staticmethod
    def _new_selection(data: Any, mask_convention: str | None) -> Selection | None:
        """Validate *data* and build its pixel selection, before any state changes."""
        if not is_2d(data):
            return None
        validate_2d(data)
        selection = Selection.from_data(data, mask_convention)
        if selection.excluded().all():
            raise ValueError(
                'Every pixel of the 2D dataset is excluded (by its mask, a non-finite '
                'intensity or |Q| = 0). If the mask means the opposite, pass '
                "mask_convention='include' or 'exclude' to set_data()."
            )
        return selection

    def _adopt_data(self, selection: Selection | None) -> None:
        """Finish ingesting ``self.data``: selection, full Q range, magnetism."""
        self._selection = selection
        self._q_range_request = None
        if selection is not None:
            # The |Q| extent of the usable pixels; sasmodels' own Data2D
            # defaults (1e-16, inf) would make set_q_range() meaningless.
            q = q_magnitude(self.data)[~selection.excluded()]
            self.data.qmin, self.data.qmax = float(q.min()), float(q.max())
        self._full_q_range = (self.data.qmin, self.data.qmax)
        if self.is_magnetism_enabled() and selection is None:
            self._param_manager.set_magnetism_enabled(False)
            warnings.warn(
                'Magnetism was disabled because the new dataset is 1D: sasmodels '
                'evaluates magnetic scattering for 2D data only. The magnetic values '
                'are kept; call enable_magnetism() again after loading 2D data.',
                stacklevel=3,
            )

    def _data_summary(self, header: str) -> str:
        """The multi-line summary printed when data is loaded or set."""
        data = self.data
        lines = [header]
        if self.is_sesans:
            text = axis_text(data)
            lines += [
                f'  {text.x_name}: {data.qmin:.6g} to {data.qmax:.6g} {text.x_unit}',
                f'  Data points: {_count_points(data.y)}',
                f'  Error column: {"yes" if has_real_data(data.dy) else "no"}',
            ]
        elif self._selection is None:
            lines += [
                f'  Q range: {data.qmin:.4f} to {data.qmax:.4f} {INVERSE_ANGSTROM}',
                f'  Data points: {_count_points(data.y)}',
                f'  Error (dI) column: {"yes" if has_real_data(data.dy) else "no"}',
                f'  Resolution (dQ) column: {"yes" if has_real_data(data.dx) else "no"}',
            ]
        else:
            counts = self._selection.counts()
            zero_di = int(zero_uncertainty(data).sum())
            qx, qy = np.asarray(data.qx_data), np.asarray(data.qy_data)
            has_dq = has_real_data(getattr(data, 'dqx_data', None)) and has_real_data(
                getattr(data, 'dqy_data', None)
            )
            lines += [
                f'  Dimension: 2D, {counts["pixels"]} pixels ({counts["file"]} excluded by '
                f'the file, {zero_di} with dI = 0)',
                f'  Qx range: {qx.min():.4f} to {qx.max():.4f} {INVERSE_ANGSTROM}, '
                f'Qy range: {qy.min():.4f} to {qy.max():.4f} {INVERSE_ANGSTROM}',
                f'  |Q| range: {data.qmin:.4f} to {data.qmax:.4f} {INVERSE_ANGSTROM}',
                f'  Error (dI) column: {"yes" if has_real_data(uncertainty(data)) else "no"}',
                f'  Resolution (radial/azimuthal dQ) columns: {"yes" if has_dq else "no"}',
            ]
        lines += [
            f'  {self._resolution_line("Resolution mode")}',
            f'  Weighting mode: {self._weighting.describe()}',
        ]
        if self._selection is not None and self.supports_magnetism():
            lines.append('  Magnetism: available (call enable_magnetism())')
        return '\n'.join(lines)

    def _fit_index(self) -> np.ndarray:
        """Points the fit selects in ``self.data``, honouring the 2D selection."""
        excluded = None if self._selection is None else self._selection.excluded()
        return get_fit_index(self.data, excluded=excluded)

    # =========================================================================
    # 2D pixel selection
    # =========================================================================

    def _require_2d(self) -> Selection:
        if self._selection is None:
            raise ValueError('Pixel masks apply to 2D data. Load a 2D dataset first.')
        return self._selection

    def _report_exclusion(self, what: str, newly: int) -> None:
        counts = self._selection.counts()
        logger.info(
            f'{OK} {what}: {newly} more pixels excluded '
            f'({counts["user"]} by masks, {int(self._fit_index().sum())} of '
            f'{counts["pixels"]} fitted)'
        )

    def mask_ring(self, qmin: float = 0.0, qmax: float = np.inf) -> None:
        """Exclude the pixels with ``qmin <= |Q| <= qmax`` (2D data).

        The usual beam-stop mask is ``mask_ring(qmax=0.012)``. Adds to any
        earlier exclusions; :meth:`reset_mask` removes them all.

        Raises:
            ValueError: If no 2D data is loaded, or the ring would exclude
                every |Q| (neither limit given).
        """
        selection = self._require_2d()
        qmin, qmax = float(qmin), float(qmax)
        if np.isnan(qmin) or np.isnan(qmax):
            raise ValueError(f'qmin and qmax must not be NaN, got {qmin!r} and {qmax!r}.')
        if qmin <= 0 and np.isinf(qmax):
            raise ValueError(
                'Give qmax (a beam stop) or qmin (an outer cut); both open masks everything.'
            )
        if qmin > qmax:
            raise ValueError(f'qmin ({qmin:g}) must not exceed qmax ({qmax:g}).')
        newly = selection.exclude(
            ring(self.data, qmin, qmax), {'op': 'ring', 'qmin': qmin, 'qmax': qmax}
        )
        self._report_exclusion(f'Ring {qmin:g} <= |Q| <= {qmax:g}', newly)

    def mask_box(
        self, qx: tuple[float, float] | None = None, qy: tuple[float, float] | None = None
    ) -> None:
        """Exclude the pixels inside a box (2D data).

        Each argument is an inclusive ``(low, high)`` interval; an omitted one
        is unbounded, so ``mask_box(qx=(-0.01, 0.01))`` removes a vertical
        stripe, for example a beam-stop holder.

        Raises:
            ValueError: If no 2D data is loaded or neither interval is given.
        """
        selection = self._require_2d()
        if qx is None and qy is None:
            raise ValueError('Give qx=(low, high), qy=(low, high), or both.')
        qx, qy = _interval('qx', qx), _interval('qy', qy)
        operation = {
            'op': 'box',
            'qx': None if qx is None else list(qx),
            'qy': None if qy is None else list(qy),
        }
        newly = selection.exclude(box(self.data, qx, qy), operation)
        self._report_exclusion('Box', newly)

    def mask_invalid(self) -> None:
        """Exclude the pixels whose dI is zero or not finite (2D data).

        The bumps engine and ``fit_bayesian()`` cannot weight such pixels under
        the default ``'dI'`` weighting. Nothing is excluded automatically: the
        choice is stated here, and saved with the analysis.
        """
        selection = self._require_2d()
        newly = selection.exclude(zero_uncertainty(self.data), {'op': 'invalid'})
        self._report_exclusion('Pixels with dI = 0', newly)

    def set_mask(self, mask: Any) -> None:
        """Replace every user exclusion with *mask* (2D data).

        Args:
            mask: A boolean array with one entry per pixel (True = excluded),
                or a callable ``f(qx, qy)`` returning one. The file's own mask
                still applies on top.

        Raises:
            TypeError: If the array is not boolean.
            ValueError: If no 2D data is loaded or the shape is wrong. The
                previous selection is kept.
        """
        selection = self._require_2d()
        excluded = mask_from(self.data, mask)
        selection.user_excluded = excluded
        selection.operations = [{'op': 'set_mask'}]
        self._report_exclusion('Mask set', int(excluded.sum()))

    def reset_mask(self) -> None:
        """Remove every user exclusion; the file's own mask still applies (2D data)."""
        selection = self._require_2d()
        selection.user_excluded = np.zeros_like(selection.user_excluded)
        selection.operations = []
        logger.info(f'{OK} Masks removed: {int(self._fit_index().sum())} pixels fitted')

    def get_mask(self) -> dict[str, Any]:
        """Pixel counts for 2D data and the boolean array of excluded pixels.

        Returns:
            ``{'pixels', 'file', 'user', 'invalid', 'fitted', 'excluded'}``:
            counts of all pixels, those excluded by the file, by the mask
            helpers, and as unusable (non-finite intensity or |Q| = 0), the
            number the fit uses (after the Q range too), and the exclusion
            array itself (True = excluded, before the Q range).
        """
        selection = self._require_2d()
        counts = selection.counts()
        counts['fitted'] = int(self._fit_index().sum())
        counts['excluded'] = selection.excluded()
        return counts

    def set_q_range(self, qmin: float | None = None, qmax: float | None = None) -> None:
        """
        Restrict the Q range used for fitting.

        Data points outside [qmin, qmax] are excluded from the fit (and from
        the exported fit curve/residuals) but remain visible in plots. Typical
        uses: trimming beam-stop spillover at low Q or background-dominated
        high-Q points.

        For SESANS data the limits are spin-echo lengths in Å, not Q: the
        range selects the points by their spin-echo length. The transform is
        still computed on the whole grid, so the curve at a kept point does
        not depend on the range.

        Args:
            qmin: Lower Q limit in Å⁻¹. If omitted, the current lower limit
                is reset to the full data range.
            qmax: Upper Q limit in Å⁻¹. If omitted, the current upper limit
                is reset to the full data range.

        Raises:
            ValueError: If no data is loaded, if qmin >= qmax, or if no data
                points remain in the requested range (the previous range is
                kept in that case).
        """
        if self.data is None:
            raise ValueError('No data loaded. Use load_data() first.')
        if qmin is None and qmax is None:
            raise ValueError('Provide qmin, qmax, or both.')
        # An infinite end selects exactly what an open one does. It is recorded
        # as open, so the saved request and the fit context (JSON, which has no
        # infinity) describe the same range and a saved result still restores.
        if qmin is not None and float(qmin) == -np.inf:
            qmin = None
        if qmax is not None and float(qmax) == np.inf:
            qmax = None

        new_qmin, new_qmax = self._resolve_q_request(qmin, qmax)
        if new_qmin >= new_qmax:
            raise ValueError(f'qmin ({new_qmin:g}) must be smaller than qmax ({new_qmax:g}).')

        previous = (self.data.qmin, self.data.qmax)
        self.data.qmin = new_qmin
        self.data.qmax = new_qmax

        index = self._fit_index()
        n_points = int(index.sum())
        text = axis_text(self.data)
        if n_points == 0:
            self.data.qmin, self.data.qmax = previous
            raise ValueError(
                f'No data points in {text.x_name} range [{new_qmin:g}, {new_qmax:g}]. '
                'Range unchanged.'
            )
        self._q_range_request = (
            None
            if qmin is None and qmax is None
            else (None if qmin is None else float(qmin), None if qmax is None else float(qmax))
        )

        logger.info(
            f'{OK} {text.x_name} range for fitting: {new_qmin:.6g} to {new_qmax:.6g} '
            f'{text.x_unit}\n  Points in fit: {n_points} of {len(index)}'
        )

    def reset_q_range(self) -> None:
        """
        Reset the fitting Q range to the full range of the loaded data.

        Raises:
            ValueError: If no data is loaded.
        """
        if self.data is None:
            raise ValueError('No data loaded. Use load_data() first.')

        self.data.qmin, self.data.qmax = self._full_q_range
        self._q_range_request = None
        n_points = int(self._fit_index().sum())
        text = axis_text(self.data)
        logger.info(
            f'{OK} {text.x_name} range reset to {self.data.qmin:.6g} to {self.data.qmax:.6g} '
            f'{text.x_unit}\n  Points in fit: {n_points}'
        )

    def get_q_range(self) -> tuple[float, float] | None:
        """
        Get the Q range currently used for fitting.

        Returns:
            Tuple (qmin, qmax) in Å⁻¹, or None if no data is loaded.
        """
        if self.data is None:
            return None
        return (self.data.qmin, self.data.qmax)

    def _q_cut(self) -> tuple[float | None, float | None] | None:
        """The Q cut to replay on other data, or None when the whole Q extent is used.

        The request when it still describes the range in force, so an end the
        user left open stays open. Otherwise the range in force, compared with
        the data's own Q extent: a range set without ``set_q_range()`` (limits
        carried by an object given to ``set_data()``, MultiFitter's copies) is
        replayed as its two numbers rather than silently dropped. Used by
        ``save_analysis()`` and by ``fit_series()`` for the template.
        """
        if self.data is None:
            return None
        current = self.get_q_range()
        request = self._q_range_request
        if request is not None and self._resolve_q_request(*request) == current:
            return request
        q = q_magnitude(self.data)
        if self._selection is not None:
            q = q[~self._selection.excluded()]
        if current[0] <= np.nanmin(q) and current[1] >= np.nanmax(q):
            return None
        return float(current[0]), float(current[1])

    def _resolve_q_request(self, qmin: float | None, qmax: float | None) -> tuple[float, float]:
        """The range a Q request selects on the loaded data: an open end is the data's own."""
        full_min, full_max = self._full_q_range
        return (
            full_min if qmin is None else float(qmin),
            full_max if qmax is None else float(qmax),
        )

    # =========================================================================
    # 2D to 1D: circular, sector and annular averages
    # =========================================================================

    def _cut_image(self, caller: str) -> averaging.Image:
        """The fitter's image as the averages read it: its pixels and resolution."""
        if self._selection is None:
            raise ValueError(f'{caller}() needs 2D data. Load a 2D detector image first.')
        return averaging.image_for(self.data, self._selection.excluded(), self._resolution)

    def _cut_limits(self) -> tuple[float | None, float | None]:
        """The Q limits of set_q_range(), or (None, None) for the whole image."""
        return self._q_cut() or (None, None)

    def circular_average(self, bins: Any = None, log: bool = False) -> Any:
        """Average the 2D data over the whole detector: I(Q), a fit-ready ``Data1D``.

        Uses exactly the pixels a 2D fit uses (the file mask, the masks set on
        this fitter, the Q range of :meth:`set_q_range`) and carries the
        resolution over: the file's radial width with ``'data'``,
        ``dq_over_q·|Q|`` per pixel with ``'pinhole'``. The result goes into
        ``set_data()``, ``MultiFitter.add()``, ``modelfree`` and
        ``data_ops.subtract()`` as it is.

        For other Q limits or an extra mask on one cut, use
        ``data_ops.circular_average(fitter.data, qmin=..., mask=...)``.

        Args:
            bins: The Q grid. None (default) makes bins as wide as the local
                pixel pitch; an integer, that many equal bins; an array, the
                edges; a curve (an earlier cut, any ``Data1D``), its grid.
                Every cut of one image lands on the same grid by default.
            log: Logarithmic bins; needs an integer *bins*.

        See :func:`iquana.data_ops.circular_average` for the rules.
        """
        qmin, qmax = self._cut_limits()
        image = self._cut_image('circular_average')
        return averaging.radial_average(image, qmin=qmin, qmax=qmax, bins=bins, log=log)

    def sector_average(
        self,
        phi: float | str,
        half_width: float = 10.0,
        mirror: bool = True,
        bins: Any = None,
        log: bool = False,
    ) -> Any:
        """Average the 2D data inside a sector: I(Q) along one direction.

        Same pixels, Q range and resolution as :meth:`circular_average`.

        Args:
            phi: Centre of the sector in degrees anticlockwise from +Qx, or
                ``'horizontal'`` (0) or ``'vertical'`` (90).
            half_width: Half the opening in degrees (default 10, which mixes
                in 1 % of the perpendicular direction on sin² data).
            mirror: Also use the sector on the other side of the beam.
            bins: As :meth:`circular_average`.
            log: As :meth:`circular_average`.

        See :func:`iquana.data_ops.sector_average` for the rules and the
        table of what a sector measures on anisotropic data.
        """
        qmin, qmax = self._cut_limits()
        image = self._cut_image('sector_average')
        return averaging.radial_average(
            image, sector=(phi, half_width, mirror), qmin=qmin, qmax=qmax, bins=bins, log=log
        )

    def annular_average(self, qmin: float, qmax: float, bins: int = 36) -> averaging.AnnularAverage:
        """Average the 2D data inside the ring qmin ≤ |Q| ≤ qmax: I(φ).

        The masks of this fitter apply; its Q range does not, since *qmin*
        and *qmax* are the ring. Returns an :class:`~iquana.AnnularAverage`;
        ``ring.fit_sin2()`` measures the anisotropy.

        Args:
            qmin: Inner edge of the ring, in 1/Å.
            qmax: Outer edge of the ring, in 1/Å.
            bins: Number of angular bins over the full circle (36 = 10°).
        """
        return averaging.angular_average(self._cut_image('annular_average'), qmin, qmax, bins)

    def plot_cuts(self, *cuts: Any, log_scale: bool = True, show: bool | None = None) -> Figure:
        """Draw the regions of *cuts* on the 2D data, next to their curves.

        The answer to "did I cut where I meant to": each sector or ring is
        outlined on the image in the colour of its curve. Excluded pixels are
        transparent. See :func:`iquana.data_ops.plot_cuts`.
        """
        from .plotting2d import plot_cuts

        if self._selection is None:
            raise ValueError('plot_cuts() needs 2D data. Load a 2D detector image first.')
        return plot_cuts(
            self.data, *cuts, excluded=self._selection.excluded(), log_scale=log_scale, show=show
        )

    def set_resolution(
        self,
        mode: str = 'data',
        dq_over_q: float | None = None,
        slit_length: float | None = None,
        slit_width: float | None = None,
        accuracy: str | None = None,
    ) -> None:
        """
        State how instrument resolution is applied when the model is evaluated.

        Resolution smearing changes the fitted parameters, so it is a stated
        choice rather than a property of the input file. The four modes mirror
        SasView's Fit Page (*None* / *Use dQ Data* / *Custom Pinhole* /
        *Custom Slit*)::

            fitter.set_resolution('data')                     # default
            fitter.set_resolution('none')
            fitter.set_resolution('pinhole', dq_over_q=0.10)
            fitter.set_resolution('slit', slit_length=0.05)

        The setting is applied to a **copy** of the dataset made for
        evaluation; ``fitter.data`` is never modified. It reaches
        ``fit(engine='bumps')``, ``fit(engine='lmfit')``, ``fit_bayesian()``
        and the post-fit curve displays alike.

        The mode is fitter state, not data state: it **persists** across
        ``load_data()`` / ``set_data()``, exactly as the model, the parameters
        and the links do. Mode ``'data'`` already means "use *this* dataset's
        columns", so swapping datasets under the default needs no reset; the
        load summary reports the active mode so a custom width cannot be
        applied to a new file unnoticed.

        Args:
            mode: Which resolution to apply.

                - ``'data'`` (default): the dataset's own resolution columns.
                  A dQ (pinhole) column wins over slit columns, as in
                  sasmodels. A dataset carrying only ``dxl``/``dxw`` is smeared
                  with slit geometry. A dataset with no resolution columns
                  warns and is evaluated unsmeared.
                - ``'none'``: perfect resolution; any columns in the file are
                  ignored.
                - ``'pinhole'``: constant relative width, ``dx = dq_over_q·q``.
                - ``'slit'``: constant slit geometry.
            dq_over_q: Relative pinhole width **σ_q/q, a Gaussian 1-σ** — the
                same quantity as the file's dQ column and as
                :func:`iquana.examples.simulate`'s ``dq``. **It is not
                FWHM.** Required by ``'pinhole'``, rejected by other modes.
            slit_length: Slit length along q, an absolute width in Å⁻¹
                (sasmodels' ``dxl``). **Required** by ``'slit'`` — sasmodels
                does not implement smearing from a slit width alone.
            slit_width: Slit width perpendicular to q, an absolute width in
                Å⁻¹ (sasmodels' ``dxw``). Optional under ``'slit'``; omit it
                for the usual long-slit (USANS) geometry.
            accuracy: Oversampling of 2D smearing: ``'low'`` (sasmodels'
                default, 12 evaluations per pixel), ``'med'`` (30), ``'high'``
                (60) or ``'xhigh'`` (200). Accepted at any time and stored with
                the rest of the setting; it has an effect only when 2D data is
                smeared.

        For 2D data, ``'data'`` uses the file's radial and azimuthal widths
        (``dqx_data``/``dqy_data``, which sasmodels reads as parallel and
        perpendicular to q, not as x/y widths); ``'pinhole'`` sets both to
        ``dq_over_q·|Q|``, an isotropic approximation; ``'slit'`` is refused.

        Raises:
            ValueError: If the mode is unknown, an argument does not belong to
                the mode, a required argument is missing, a width is
                non-finite, negative or degenerate (a pinhole or slit length of
                zero), or the mode is not ``'data'`` while SESANS data is
                loaded. Every check runs before any state is touched, so a
                rejected call leaves the fitter exactly as it was.

        Note:
            Per-point custom widths, constant *absolute* σ_q, 2D/oriented
            resolution and fittable resolution parameters are out of scope.
            P(r) inversion is unaffected: it reads ``fitter.data``, which this
            setting deliberately leaves alone.
        """
        setting = validate_resolution(
            mode,
            dq_over_q=dq_over_q,
            slit_length=slit_length,
            slit_width=slit_width,
            accuracy=accuracy,
        )
        if mode == 'slit' and self.is_2d:
            raise ValueError(
                "Resolution mode 'slit' is a 1D geometry and does not apply to the "
                "loaded 2D data. Use 'data', 'none' or 'pinhole'."
            )
        self._check_measurement_setup(resolution=setting)
        self._resolution = setting
        logger.info(f'{OK} Resolution: {self._resolution.describe()}')

    def get_resolution(self) -> dict[str, Any]:
        """
        Return the active resolution setting.

        Works before any data is loaded — the mode is fitter state, and the
        evaluation copy it describes is only built at fit time.

        Returns:
            A fresh dict with all four keys always present, e.g.
            ``{'mode': 'pinhole', 'dq_over_q': 0.1, 'slit_length': None,
            'slit_width': None}``. Mutating it does not affect the fitter.
        """
        return self._resolution.as_dict()

    def set_weighting(self, mode: str = 'dI') -> None:
        """
        Choose which uncertainty divides each residual in the fit.

        Every engine minimises χ² = Σ((I − I_model) / σ)² over the fitted
        points. The four modes choose σ, and mirror SasView's Fit Page
        (*No Weighting* / *Use dI Data* / *Use |sqrt(I Data)|* /
        *Use |I Data|*), with the same formulas::

            fitter.set_weighting('dI')     # default: the dataset's own dI column
            fitter.set_weighting('sqrt')   # σ = √|I|  (counting statistics)
            fitter.set_weighting('abs')    # σ = |I|   (constant relative error)
            fitter.set_weighting('none')   # σ = 1     (unweighted least squares)

        Which one to use:

        ========================================================  ==========
        Your data                                                 Mode
        ========================================================  ==========
        has a real dI column from the reduction                   ``'dI'``
        counts without dI                                         ``'sqrt'``
        no dI, and every decade of I(q) should matter equally     ``'abs'``
        noise-free simulation, or a plain least-squares fit       ``'none'``
        ========================================================  ==========

        The setting is applied to a **copy** of the dataset made for
        evaluation; ``fitter.data`` is never modified, so plots keep drawing
        the file's dI as error bars and ``save_results()`` keeps exporting it.
        It reaches ``fit(engine='bumps')``, ``fit(engine='lmfit')``,
        ``fit_bayesian()`` and the χ² of ``plot_model()``/``calculate()``.

        Like the resolution mode, the choice is fitter state: it **persists**
        across ``load_data()`` / ``set_data()``, and the load summary reports
        it.

        Note:
            Reduced χ² is a goodness-of-fit statistic only under ``'dI'`` with
            correct uncertainties. Under the other modes it compares fits of
            the same data under the same mode, and the reported ``stderr``,
            covariance and credible intervals inherit that caveat: under
            ``'none'`` they scale with the intensity units and are not
            uncertainties. Do not choose the mode that minimises χ².

        Args:
            mode: One of ``'dI'``, ``'sqrt'``, ``'abs'``, ``'none'``. Matching
                is exact and case-sensitive. Calling with no argument resets
                to ``'dI'``.

        Raises:
            ValueError: If the mode is not one of the four, or is not
                ``'dI'`` while SESANS data is loaded. A rejected call leaves
                the fitter unchanged.
        """
        setting = validate_weighting(mode)
        self._check_measurement_setup(weighting=setting)
        self._weighting = setting
        logger.info(f'{OK} Weighting: {self._weighting.describe()}')

    def get_weighting(self) -> dict[str, Any]:
        """
        Return the active weighting setting.

        Works before any data is loaded.

        Returns:
            A fresh dict, e.g. ``{'mode': 'sqrt'}``. Mutating it does not
            affect the fitter.
        """
        return self._weighting.as_dict()

    def _check_measurement_setup(
        self,
        data: Any = None,
        *,
        resolution: ResolutionSetting | None = None,
        weighting: WeightingSetting | None = None,
    ) -> None:
        """Refuse a resolution or weighting that means nothing for SESANS data.

        The one check for every route by which the two can meet: the two
        setters (a new setting, the loaded data), the two data entry routes (a
        new dataset, the settings already chosen, which survive a change of
        data) and every fit. *data* defaults to the loaded dataset, the
        settings to the fitter's own. Called before any state changes, so a
        refused call leaves the fitter as it was.
        """
        if not is_sesans(self.data if data is None else data):
            return
        if (resolution or self._resolution).mode != 'data':
            raise ValueError(
                'Resolution smearing does not apply to SESANS data. The transform uses the '
                "wavelength and acceptance angle carried by the data. Use set_resolution('data')."
            )
        weighting_mode = (weighting or self._weighting).mode
        if weighting_mode != 'dI':
            raise ValueError(
                f"Weighting mode '{weighting_mode}' applies to I(Q) data; SESANS data is always "
                "weighted by its own uncertainties. Use set_weighting('dI')."
            )

    def _resolution_line(self, label: str = 'Resolution') -> str:
        """The resolution as the load summary and the fit log state it.

        SESANS data has no resolution setting; the line names what its
        transform uses instead.
        """
        if self.is_sesans:
            return f'Transform: {describe_transform(self.data)}'
        return f'{label}: {self._resolution.describe()}'

    def _evaluation_data(self, data: Any = None, *, warn: bool = True) -> Any:
        """Return the dataset copy that sasmodels should be handed.

        The single seam through which every calculator built from fitter state
        gets its data. Keeping it single is what lets the engines stay
        untouched: copy once, apply resolution, then weighting.

        Args:
            data: Dataset to base the copy on. Defaults to ``self.data``.
            warn: Whether mode ``'data'`` may warn about missing or shadowed
                resolution columns. Post-fit evaluation paths pass ``False``
                because the fit they follow has already warned.
        """
        evaluation_data = apply_resolution(
            self.data if data is None else data, self._resolution, warn=warn
        )
        if self._selection is not None and is_2d(evaluation_data):
            # The one place sasmodels' exclusion mask is written: on the copy.
            evaluation_data.mask = self._selection.excluded()
            evaluation_data.q_data = q_magnitude(evaluation_data)
        # apply_resolution returned a fresh deep copy nobody else holds, so the
        # weighting is written onto it rather than copying a second time.
        return apply_weighting(evaluation_data, self._weighting, copy=False)

    def set_model(self, model_name: str, platform: str = 'cpu') -> None:
        """
        Set the SANS model to use for fitting.

        Accepts both single models and composite expressions understood by
        sasmodels: ``'dab+peak_lorentz'`` (sum mixture), ``'modelA*modelB'``
        (product mixture), and ``'sphere@hardsphere'`` (form factor with
        structure factor). Every atomic model name in the expression is
        validated against the sasmodels model list before loading, with a
        nearest-match suggestion for unknown names.

        This resets any active structure factor to ensure a clean state.

        Args:
            model_name: Name of the model from SasModels (e.g., 'cylinder',
                'sphere', 'dab+peak_lorentz')
            platform: Computation platform ('cpu' or 'opencl')

        Raises:
            ValueError: If the model name is not valid
        """
        _validate_model_expression(model_name)

        try:
            # Force CPU platform to avoid OpenCL issues
            self.kernel = load_model(model_name, dtype='single', platform='dll')

            # Initialize parameters via ParameterManager. Components are
            # derived from the kernel's composition tree, not the expression
            # string (robust against nested mixture plugins).
            self._param_manager.initialize_from_kernel(self.kernel, model_name)

            logger.info(
                f"{OK} Model '{model_name}' loaded successfully\n"
                f'  Available parameters: {len(self._param_manager.params)}'
            )

        except Exception as e:
            raise ValueError(f"Failed to load model '{model_name}': {str(e)}") from e

    def set_models(
        self,
        *model_names: str,
        operation: str = '+',
        shared: Sequence[str] = (),
        **monikers: str,
    ) -> None:
        """
        Combine multiple models against the current dataset.

        The friendly-name entry point for composite models. Parameters are
        exposed with model-name (or moniker) prefixes instead of sasmodels'
        ``A_``/``B_`` prefixes, e.g. ``dab_cor_length`` instead of
        ``A_cor_length``.

        Args:
            *model_names: Model names, positionally. Each may itself contain
                ``@`` to apply a structure factor to one part (e.g.
                ``'sphere@hardsphere'``).
            operation: How to combine the models: ``'+'`` (sum mixture, the
                default) or ``'*'`` (product mixture).
            shared: Unprefixed parameter names that must exist in at least 2
                components. Each becomes a single unprefixed parameter driving
                every component that has it (e.g. ``shared=['sld']``).
                Polydispersity configuration stays per-component under the
                prefixed names.
            **monikers: Components given as ``moniker=model_name`` keyword
                arguments, for long model names, duplicates, or physics
                labels (e.g. ``small='sphere', large='sphere'``).

        Example:
            >>> fitter.set_models('dab', 'peak_lorentz')
            >>> fitter.set_param('dab_cor_length', value=50, vary=True)
            >>> fitter.set_models(small='sphere', large='sphere', shared=['sld'])

        Raises:
            ValueError: If fewer than 2 models are given, the operation is
                invalid, a moniker is invalid, a shared name is missing from
                enough components or names a global parameter
                (``'scale'``/``'background'``), the generated alias names
                collide or shadow a canonical name, or an
                entry expands to more than one kernel component (e.g. a
                nested ``'+'``/``'*'`` expression) — each entry must be a
                single component so monikers map 1:1; use the raw
                ``set_model('a+b')`` string path for nested expressions.
        """
        if operation not in ('+', '*'):
            raise ValueError(f"Invalid operation '{operation}'. Use '+' or '*'.")

        components: list[tuple[str, str]] = []  # (moniker, model_name)
        for name in model_names:
            # Positional moniker defaults to the model name; for product
            # entries ('sphere@hardsphere') use the form-factor part so the
            # moniker stays a valid identifier.
            moniker = name if name.isidentifier() else name.split('@')[0]
            components.append((moniker, name))
        for moniker, name in monikers.items():
            components.append((moniker, name))

        if len(components) < 2:
            raise ValueError(
                "set_models() requires at least 2 models. For a single model use set_model('name')."
            )

        # The global scale/background are shared by every component natively;
        # letting them through shared= would collapse the per-component
        # scales onto the global entry and silently drop it from the fit.
        conflicting = {'scale', 'background'} & set(shared)
        if conflicting:
            raise ValueError(
                f'Cannot share the global parameter(s) {", ".join(sorted(conflicting))}: '
                "'scale' and 'background' are already shared by every component."
            )

        # Validate monikers: valid identifiers and not reserved names.
        # Positional model names may repeat (they get auto-suffixed below);
        # keyword monikers must be unique among themselves.
        reserved = {'scale', 'background'} | set(shared)
        for moniker, _name in components:
            if not moniker.isidentifier():
                raise ValueError(
                    f"Component name '{moniker}' is not a valid identifier. "
                    'Use keyword monikers for non-identifier model names.'
                )
            if moniker in reserved:
                raise ValueError(
                    f"Component name '{moniker}' is reserved "
                    "(collides with 'scale', 'background', or a shared name)."
                )
        keyword_monikers = [moniker for moniker, _name in components[len(model_names) :]]
        if len(set(keyword_monikers)) != len(keyword_monikers):
            raise ValueError('Duplicate keyword monikers are not allowed.')

        # Duplicate positional model names auto-suffix their monikers
        # (sphere1_, sphere2_); keyword monikers are the recommended spelling
        # for that case.
        positional_counts: dict[str, int] = {}
        for name in model_names:
            positional_counts[name] = positional_counts.get(name, 0) + 1
        duplicate_names = {name for name, count in positional_counts.items() if count > 1}

        resolved: list[tuple[str, str]] = []
        dup_counters: dict[str, int] = {}
        for moniker, name in components:
            if moniker == name and name in duplicate_names:
                dup_counters[name] = dup_counters.get(name, 0) + 1
                resolved.append((f'{name}{dup_counters[name]}', name))
            else:
                resolved.append((moniker, name))
        components = resolved

        # Re-check uniqueness after auto-suffixing (a generated suffix could
        # collide with an explicit moniker).
        all_monikers = [moniker for moniker, _name in components]
        if len(set(all_monikers)) != len(all_monikers):
            raise ValueError(
                'Component names collide after auto-suffixing duplicates: '
                f'{all_monikers}. Use distinct keyword monikers.'
            )

        # Delegate loading/validation to set_model using canonical syntax.
        expression = operation.join(name for _moniker, name in components)
        self.set_model(expression)

        # Register the friendly-name alias layer. register_aliases raises on
        # shared-name or alias-collision problems (detected by building the
        # full alias map, not by ad-hoc string rules).
        self._param_manager.register_aliases(components, list(shared))

        lines = [
            f'{OK} Combined {len(components)} models: {expression}',
            f'  Components: {", ".join(m for m, _n in components)}',
        ]
        if shared:
            lines.append(f'  Shared parameters: {", ".join(shared)}')
        lines.append(f'  Available parameters: {len(self._param_manager.params)}')
        logger.info('\n'.join(lines))

    def link_params(self, name: str, to: str) -> None:
        """
        Create an equality link between two parameters.

        The follower (*name*) is forced to ``vary=False`` and mirrors the
        target's (*to*) value at all times — before, during, and after the
        fit. Links are equality-only; no expressions. Works for any pair of
        parameters, including cross-component ones (``'large_sld'`` following
        ``'small_sld'``) and differently named ones.

        This is the same mechanism as
        ``set_structure_factor(..., radius_effective_mode='link_radius')``,
        which links ``'radius_effective'`` to ``'radius'``; ``get_links()``
        reports both alike.

        Args:
            name: The follower parameter name.
            to: The target parameter name.

        Raises:
            KeyError: If either name does not exist.
            ValueError: On self-links, link chains, or conflicting links.
        """
        self._param_manager.link_params(name, to)
        logger.info(f'{OK} Linked {name} {ARROW} {to}')

    def unlink_params(self, name: str) -> None:
        """
        Remove an equality link, restoring the follower's independence.

        Args:
            name: The follower parameter name.

        Raises:
            KeyError: If the name does not exist.
            ValueError: If the parameter is not linked.
        """
        self._param_manager.unlink_params(name)
        logger.info(f'{OK} Unlinked {name}')

    def get_links(self) -> dict[str, str]:
        """Return the active parameter equality links (follower -> target)."""
        return self._param_manager.get_links()

    def get_components(self) -> list[tuple[str, str, str]]:
        """
        Return the composite-model components.

        Returns:
            List of ``(prefix, moniker, part_model_name)`` triples, e.g.
            ``[('A', 'dab', 'dab'), ('B', 'peak_lorentz', 'peak_lorentz')]``.
            Empty for atomic models.
        """
        return self._param_manager.get_components()

    # =========================================================================
    # Property accessors for backward compatibility
    # =========================================================================

    @property
    def model_name(self) -> str | None:
        """Get the current model name."""
        return self._param_manager.model_name

    @model_name.setter
    def model_name(self, value: str | None) -> None:
        """Set the model name (used internally)."""
        self._param_manager.model_name = value

    @property
    def params(self) -> dict[str, dict[str, Any]]:
        """Get the parameter dictionary."""
        return self._param_manager.params

    @params.setter
    def params(self, value: dict[str, dict[str, Any]]) -> None:
        """Set the parameter dictionary (used internally)."""
        self._param_manager.params = value

    @property
    def _structure_factor_name(self) -> str | None:
        """Get the structure factor name."""
        return self._param_manager.get_structure_factor()

    @property
    def _radius_effective_mode(self) -> str:
        """Get the radius effective mode."""
        return self._param_manager.get_radius_effective_mode()

    def get_params(self) -> None:
        """Display current parameter values and settings in a readable format."""
        self._param_manager.display_params()

    def set_param(
        self,
        name: str,
        value: float | None = None,
        min: float | None = None,
        max: float | None = None,
        vary: bool | None = None,
    ) -> None:
        """
        Configure a model parameter for fitting.

        Args:
            name: Parameter name
            value: Initial value (optional)
            min: Minimum bound (optional)
            max: Maximum bound (optional)
            vary: Whether to vary during fit (optional)

        Raises:
            KeyError: If parameter name doesn't exist for the current model
        """
        self._param_manager.set_param(name, value=value, min=min, max=max, vary=vary)

    def set_structure_factor(
        self, structure_factor_name: str, radius_effective_mode: str = 'unconstrained'
    ) -> None:
        """
        Apply a structure factor to the current model.

        This creates a product model (form_factor * structure_factor) to account
        for inter-particle interactions in concentrated systems.

        Available structure factors are queried from sasmodels at runtime —
        see :func:`get_structure_factors` for the full, up-to-date list
        (e.g. 'hardsphere', 'hayter_msa', 'squarewell', 'stickyhardsphere').

        Args:
            structure_factor_name: Name of the structure factor (e.g., 'hardsphere')
            radius_effective_mode: How to handle the effective radius.
                - 'unconstrained': 'radius_effective' is a separate fitting parameter.
                - 'link_radius': 'radius_effective' is constrained to the form factor's 'radius'.

        Raises:
            ValueError: If no form factor model is set, or if the structure
                factor name or radius_effective_mode is invalid. Every check
                runs before any state is touched, so a rejected call leaves the
                fitter exactly as it was.
        """
        if self.kernel is None or self.model_name is None:
            raise ValueError('No form factor model loaded. Use set_model() first.')

        if self._param_manager.get_components():
            raise ValueError(
                'Cannot apply a structure factor to a composite model. '
                "The expression '(modelA+modelB)@sf' cannot be expressed in "
                'sasmodels, and naive concatenation would be parsed as '
                "'modelA + (modelB@sf)'. Apply the structure factor to one "
                "part instead, e.g. set_models('sphere@hardsphere', 'peak_lorentz')."
            )

        # Validate structure factor name against sasmodels (cached query)
        supported_sf = get_structure_factors()
        if structure_factor_name not in supported_sf:
            raise ValueError(
                f"Unsupported structure factor '{structure_factor_name}'. "
                f'Supported: {", ".join(supported_sf)}'
            )

        # Validate the mode here, before anything is swapped. Leaving it to
        # update_for_product_model would abort *after* self.kernel had become
        # the product model while params still described the form factor — a
        # desynchronized state in which the next fit silently evaluates the
        # product kernel with default structure-factor parameters.
        validate_radius_effective_mode(radius_effective_mode)

        # Create product model name
        full_model_name = f'{self.model_name}@{structure_factor_name}'

        try:
            # Load the product model. Held locally until the parameter manager
            # has accepted it, so a failure cannot desynchronize the two.
            product_kernel = load_model(full_model_name, dtype='single', platform='dll')

            # Delegate parameter management to ParameterManager
            self._param_manager.update_for_product_model(
                product_kernel, structure_factor_name, radius_effective_mode
            )
            self.kernel = product_kernel

            lines = []
            if radius_effective_mode == 'link_radius':
                lines.append("  Note: 'radius_effective' linked to 'radius' value")
            lines.append(
                f"{OK} Structure factor '{structure_factor_name}' applied to '{self.model_name}'"
            )
            lines.append(f'  Product model: {full_model_name}')
            lines.append(f'  Total parameters: {len(self.params)}')
            logger.info('\n'.join(lines))

        except Exception as e:
            raise ValueError(f"Failed to load model '{full_model_name}': {str(e)}") from e

    def remove_structure_factor(self) -> None:
        """
        Remove the current structure factor and revert to the form factor only.

        Raises:
            ValueError: If no structure factor is currently set
        """
        if self._structure_factor_name is None:
            raise ValueError('No structure factor is currently set.')

        # Reload the original form factor model. Held locally until the
        # parameter manager has restored its side, for the same reason as in
        # set_structure_factor: kernel and params must never disagree.
        try:
            form_factor_kernel = load_model(self.model_name, dtype='single', platform='dll')

            # Delegate to ParameterManager - this restores params and PD state
            sf_name = self._param_manager.remove_structure_factor()
            self.kernel = form_factor_kernel

            logger.info(
                f"{OK} Structure factor '{sf_name}' removed\n"
                f'  Reverted to form factor: {self.model_name}'
            )

        except Exception as e:
            raise ValueError(f'Failed to reload form factor model: {str(e)}') from e

    def get_structure_factor(self) -> str | None:
        """
        Get the name of the currently applied structure factor.

        Returns:
            Name of the structure factor, or None if no structure factor is set
        """
        return self._structure_factor_name

    # =========================================================================
    # Polydispersity Methods
    # =========================================================================

    def supports_polydispersity(self) -> bool:
        """
        Check if current model has polydisperse parameters.

        Returns:
            True if model supports polydispersity, False otherwise
        """
        return self._param_manager.has_polydisperse_parameters()

    def get_polydisperse_parameters(self) -> list[str]:
        """
        Get list of polydisperse parameter names.

        Returns:
            List of parameter names that support polydispersity
        """
        return self._param_manager.get_polydisperse_parameters()

    def set_pd_param(
        self,
        param_name: str,
        pd_width: float | None = None,
        pd_n: int | None = None,
        pd_nsigma: float | None = None,
        pd_type: str | None = None,
        vary: bool | None = None,
    ) -> None:
        """
        Configure polydispersity for a parameter.

        Asking for polydispersity (``pd_width > 0`` or ``vary=True``) switches
        it on if it is still off by default. After an explicit
        ``enable_polydispersity(False)`` it stays off and a warning is issued.

        Args:
            param_name: Name of the base parameter (e.g., 'radius')
            pd_width: Polydispersity width (relative, 0.0 = monodisperse)
            pd_n: Number of Gaussian quadrature points (default: 35)
            pd_nsigma: Number of sigmas to include (default: 3.0)
            pd_type: Distribution type ('gaussian', 'rectangle', 'lognormal', 'schulz', 'boltzmann')
            vary: Whether to vary the pd_width during fitting

        Raises:
            KeyError: If param_name is not a polydisperse parameter
            ValueError: If pd_type is not a valid distribution type
        """
        self._param_manager.set_pd_param(
            param_name,
            pd_width=pd_width,
            pd_n=pd_n,
            pd_nsigma=pd_nsigma,
            pd_type=pd_type,
            vary=vary,
        )

    def get_pd_param(self, param_name: str) -> dict[str, Any]:
        """
        Get polydispersity configuration for a parameter.

        Args:
            param_name: Name of the base parameter (e.g., 'radius')

        Returns:
            Dictionary with pd, pd_n, pd_nsigma, pd_type, vary, and active values.
            'active' indicates whether polydispersity is active for this parameter (pd > 0).

        Raises:
            KeyError: If param_name is not a polydisperse parameter
        """
        return self._param_manager.get_pd_param(param_name)

    def enable_polydispersity(self, enabled: bool = True) -> None:
        """
        Enable or disable polydispersity globally.

        When disabled, polydispersity parameters are excluded from fitting
        but their values are preserved for when PD is re-enabled.
        ``set_pd_param()`` enables it automatically, so an explicit call is
        only needed to switch it back on after disabling it.

        Args:
            enabled: Whether to enable polydispersity (default: True)
        """
        self._param_manager.toggle_pd_visibility(enabled)

    def is_polydispersity_enabled(self) -> bool:
        """
        Check if polydispersity is enabled.

        Returns:
            True if polydispersity is globally enabled, False otherwise
        """
        return self._param_manager.is_pd_enabled()

    def get_pd_params(self) -> None:
        """Display polydispersity parameter values and settings."""
        self._param_manager.display_pd_params()

    def get_varying_pd_params(self) -> list[str]:
        """
        Get list of polydispersity parameters that are set to vary.

        Returns:
            List of parameter names (e.g., ['radius_pd']) that will vary during fitting
        """
        # ParameterManager returns base param names, we need to add _pd suffix
        # and translate to user-facing aliases on the set_models path.
        varying_base = self._param_manager.get_varying_pd_params()
        return [
            self._param_manager.to_display_name(f'{param_name}_pd') for param_name in varying_base
        ]

    # =========================================================================
    # Magnetism
    # =========================================================================

    def supports_magnetism(self) -> bool:
        """True when the current model has sasmodels' magnetic parameters.

        Every compiled model with an SLD parameter has them; pure-Python
        models and models with vector SLDs (``sld[n]``) do not.
        """
        return (
            self.kernel is not None and self._param_manager.magnetism_unsupported_reason() is None
        )

    def get_magnetic_parameters(self) -> list[str]:
        """Names of the model's magnetic parameters, whether or not they are exposed."""
        return self._param_manager.magnetic_parameter_names()

    def is_magnetism_enabled(self) -> bool:
        """True while the magnetic parameters are part of the model."""
        return self._param_manager.is_magnetism_enabled()

    def enable_magnetism(
        self,
        enabled: bool = True,
        beam: str | None = None,
        efficiency_in: float = 1.0,
        efficiency_out: float = 1.0,
    ) -> None:
        """
        Add sasmodels' magnetic parameters to the model, or remove them.

        sasmodels evaluates magnetic scattering for **2D data only**, so this
        needs a 2D dataset. The parameters are the polarisation state
        (``up_frac_i``, ``up_frac_f``: spin-up fractions before and after the
        sample; ``up_theta``, ``up_phi``: the polarisation axis) and, for each
        SLD, a magnetisation vector (``<sld>_M0``, ``<sld>_mtheta``,
        ``<sld>_mphi``). Angles are in degrees, θ from the beam (z) axis and φ
        from +x in the detector plane, for the magnetisation and the
        polarisation alike. The defaults point the polarisation along +x and
        the magnetisation along the beam.

        Args:
            enabled: False removes the parameters again. Their values are
                remembered; links that involve them are dropped.
            beam: Set ``up_frac_i``/``up_frac_f`` for a common experiment:
                ``'unpolarised'``, ``'sanspol+'``, ``'sanspol-'`` (polariser,
                no analyser), ``'pa++'``, ``'pa--'``, ``'pa+-'``, ``'pa-+'``
                (full polarisation analysis). Without it the sasmodels
                defaults (0 / 0, spin-down non-spin-flip) apply, and a fit
                warns about them.
            efficiency_in: Polariser efficiency, 0.5 to 1 (``'sanspol+'``
                with 0.95 gives ``up_frac_i = 0.95``). Needs ``beam=``.
            efficiency_out: Analyser efficiency, 0.5 to 1. Needs ``beam=``.

        Raises:
            ValueError: If no model is set, the model has no magnetic
                parameters, no 2D data is loaded, the beam or an efficiency
                is invalid, or an efficiency is given without ``beam=``. A
                rejected call changes nothing.
        """
        if beam is None and (efficiency_in != 1.0 or efficiency_out != 1.0):
            # Without a beam there are no fractions to scale, so the value
            # would be dropped silently.
            raise ValueError(
                'efficiency_in and efficiency_out apply only together with beam=, '
                "e.g. enable_magnetism(beam='sanspol+', efficiency_in=0.95)."
            )
        if not enabled:
            if beam is not None:
                raise ValueError('beam= applies when enabling magnetism.')
            self._param_manager.set_magnetism_enabled(False)
            logger.info(f'{OK} Magnetism disabled (values kept)')
            return

        self._require_model()
        reason = self._param_manager.magnetism_unsupported_reason()
        if reason is not None:
            raise ValueError(f"Model '{self.model_name}' cannot use magnetism: {reason}.")
        if not self.is_2d:
            raise ValueError(
                'Magnetism needs 2D data: sasmodels evaluates magnetic parameters in '
                'its 2D kernel only, so with 1D data (or none) they would have no '
                'effect. Load a 2D dataset first.'
            )
        fractions = None if beam is None else beam_fractions(beam, efficiency_in, efficiency_out)

        self._param_manager.set_magnetism_enabled(True)
        if fractions is not None:
            self._param_manager.set_magnetic_beam(beam, *fractions)
        beam_text = (
            f'beam {beam}: up_frac_i = {fractions[0]:g}, up_frac_f = {fractions[1]:g}'
            if fractions
            else 'polarisation at the sasmodels defaults (up_frac_i = up_frac_f = 0); '
            "pass beam= ('unpolarised', 'sanspol+', ...) to state the experiment"
        )
        logger.info(
            f'{OK} Magnetism enabled: {len(self.get_magnetic_parameters())} parameters\n'
            f'  {beam_text}'
        )

    def _finalize_fit(self, engine_output) -> dict[str, Any]:
        """Apply engine output to fitter state and return legacy-compatible results."""
        self._param_manager.apply_fitted_values(engine_output.fitted_values)
        self._fit_contract = engine_output.contract
        # Record what smeared this fit: the parameter values only mean
        # something alongside the resolution that produced them, and χ² is not
        # comparable across modes.
        self._fit_contract.resolution = self._resolution.as_dict()
        # Likewise the weighting: χ² and the stderr values are only comparable
        # between fits that divided by the same σ.
        self._fit_contract.weighting = self._weighting.as_dict()

        # Translate engine result names (canonical) back to user-facing names
        # so saved results and displays never expose A_/B_ on the set_models
        # path (Boundary 2 of the alias layer).
        to_display = self._param_manager.to_display_name
        translated: dict[str, dict[str, Any]] = {}
        for name, info in self._fit_contract.parameters.items():
            display = to_display(name)
            # A shared parameter's target and its followers (A_sld, B_sld) carry
            # one user-facing name. The follower must not hide the fitted target.
            if display in translated and info.get('linked_to') is not None:
                continue
            translated[display] = dict(info) | {
                'linked_to': to_display(info['linked_to']) if info['linked_to'] else None
            }
        self._fit_contract.parameters = translated

        # Covariance labels are canonical too, and land next to the parameter
        # names in the same translation (Boundary 2 of the alias layer).
        self._fit_contract.cov_labels = [to_display(name) for name in self._fit_contract.cov_labels]

        # Record the configuration and data this result belongs to. No setter
        # clears a fit result, so without this a later save_analysis() could
        # pair the current settings with a chi-squared that a different set
        # produced. Taken after apply_fitted_values, so it describes the fit.
        self._fit_contract.fit_context = build_fit_context(
            self._param_manager.export_config(),
            self._resolution.as_dict(),
            self.get_q_range(),
            self._fit_contract.n_points,
            None if self.data is None else fingerprint_arrays(self.data),
            weighting=self._weighting.as_dict(),
            selection=None if self._selection is None else self._selection.digest(),
        )

        # Attach per-component curves for '+' mixture models (no-op otherwise).
        component_curves = self._compute_component_curves()
        if component_curves:
            self._fit_contract.artifacts.component_curves = component_curves

        self._fit_contract.on_bounds = self._find_parameters_on_bounds()

        self.fit_result = self._fit_contract.to_legacy_dict()
        self._fitted_model = engine_output.runtime_model

        # Built only when it will be shown: rendering the report is not free,
        # and a series fit (or set_verbosity('quiet')) would pay for it N times.
        if logger.isEnabledFor(logging.INFO):
            logger.info(f'\n{OK} Fit completed!\n{self.get_fit_report()}')

        self._warn_about_bounds(self._fit_contract.on_bounds)
        self._warn_if_transform_sensitive()
        if self._fit_contract.converged is False:
            warnings.warn(
                f'{CONVERGENCE_WARNING} {self._fit_contract.message}. '
                'The reported parameters are wherever it stopped; increase the '
                'iteration budget or revisit the starting values.',
                stacklevel=3,
            )

        return self.fit_result

    def _warn_if_transform_sensitive(self) -> None:
        """Warn when a SESANS curve depends on how finely the transform is computed.

        sasmodels takes the largest q of its transform from the first step
        between spin-echo lengths, so structure much smaller than that step is
        cut off. The fitted curve is computed again with one extra point a
        quarter into the first step (a fourfold higher limit) and compared at
        the fitted points. It warns when the curve moves by more than 1 % of
        its depth, or chi-squared by more than 1. Silence is not proof:
        scattering beyond both limits goes unnoticed. A warning, so the fit
        still returns its result and a series records it on the row.
        """
        if not self.is_sesans or len(self.data.x) < 2:
            return
        evaluation_data = self._evaluation_data(warn=False)
        curve, index = self._evaluate(evaluation_data)
        finer, _ = self._evaluate(with_finer_transform(evaluation_data))
        depth = float(np.max(np.abs(curve))) if curve.size else 0.0
        if depth == 0:
            return
        change = float(np.max(np.abs(finer - curve))) / depth
        y, sigma = intensity(evaluation_data)[index], uncertainty(evaluation_data)[index]
        with np.errstate(divide='ignore', invalid='ignore'):
            delta_chisq = float(np.sum(((y - finer) / sigma) ** 2 - ((y - curve) / sigma) ** 2))
        if change <= TRANSFORM_SENSITIVITY and not abs(delta_chisq) > 1:
            return
        step = float(self.data.x[1] - self.data.x[0])
        warnings.warn(
            f'{TRANSFORM_WARNING} a finer first spin-echo step changes it by '
            f'{100 * change:.2g} % of its depth ({CHI_SQUARED} by {delta_chisq:.3g}). '
            f'Structure much smaller than the first step ({step:.4g} {ANGSTROM}) is not '
            'resolved. Treat the fitted values with caution, or measure shorter spin-echo '
            'lengths.',
            stacklevel=4,
        )

    def _find_parameters_on_bounds(self) -> list[tuple[str, str]]:
        """Varied parameters whose fitted value sits on one of their bounds.

        Only the optimizer's own dimensions can hit a wall, so fixed and linked
        parameters are skipped even when their value happens to equal a bound.
        Polydispersity widths are bounded [0, 1] by both engines rather than by
        ``ParameterManager``, so their limits are supplied here.

        Names are user-facing: this runs after the display-name translation.
        """
        hits: list[tuple[str, str]] = []
        for name, info in self._fit_contract.parameters.items():
            if info.get('fixed', False) or info.get('linked_to') is not None:
                continue
            value = info.get('value')
            if value is None:
                continue

            bounds = self._param_manager.params.get(name)
            if bounds is not None:
                lo, hi = bounds.get('min'), bounds.get('max')
            elif name.endswith('_pd'):
                # PD widths are not in the parameter table; both engines bound
                # them to [0, 1] themselves.
                lo, hi = 0.0, 1.0
            else:
                continue
            if lo is not None and at_bound(value, lo):
                hits.append((name, 'min'))
            if hi is not None and at_bound(value, hi):
                hits.append((name, 'max'))
        return hits

    def _warn_about_bounds(self, on_bounds: list[tuple[str, str]]) -> None:
        """Warn once about every fitted parameter resting on a bound.

        A warning rather than a log line, so it survives
        ``set_verbosity('quiet')`` and shows up in a notebook. The wording is
        deliberately neutral: an optimum at a bound can be physically correct (a
        non-negative background at zero), so the claim is that the estimate is
        constrained by the configured domain, not that a better one lies outside it.
        """
        if not on_bounds:
            return
        hits = ', '.join(
            f'{name} = {self._fit_contract.parameters[name]["value"]:.6g} ({side})'
            for name, side in on_bounds
        )
        warnings.warn(
            f'{BOUND_WARNING} {hits}. The estimate may be constrained '
            'by these limits; review or widen the bounds if the boundary was not '
            'intentional. Uncertainties from a symmetric covariance estimate are '
            'unreliable at an active bound.',
            stacklevel=3,
        )

    def get_fit_report(self) -> FitReport:
        """
        Return a :class:`~iquana.report.FitReport` for the last fit.

        The report carries the goodness-of-fit statistics, the parameter table, the
        covariance and correlation matrices, the convergence verdict, any
        parameter resting on a bound, and fit-quality checks
        (``report.checks``): strongly correlated parameters, parameters the data
        do not determine, and structure in the residuals (a runs test on their
        signs in Q order, for 1D and SESANS data). It renders itself as a table in a notebook
        (``_repr_html_``), as plain text (``print(report)``) and as Markdown
        (``report.to_markdown()``), and serializes through ``report.to_dict()``.

        Returns:
            A snapshot of the current fit result. Mutating the fitter afterwards
            does not change a report already returned.

        Raises:
            ValueError: If no fit has been run in this session. A theory preview
                (``plot_model()``) does not produce a fit result.
        """
        if self._fit_contract is None:
            raise ValueError(
                'No fit result available. Run fit() or fit_bayesian() first; '
                'plot_model() previews the theory without fitting.'
            )
        report = FitReport.from_contract(self._fit_contract, self.model_name)
        if self.is_sesans:  # no resolution setting applies; say what the transform used
            report = dataclasses.replace(
                report, resolution=f'SESANS transform, {describe_transform(self.data)}'
            )
        runs = self._residual_runs()
        if runs is not None:
            report = dataclasses.replace(report, residual_runs=runs)
        return report

    def _residual_runs(self) -> dict[str, float] | None:
        """The runs test of the last fit's residuals, taken in order of Q.

        The engines store residuals in data order over the fitted points, and a
        file need not be sorted by Q, so they are sorted here. Not run on 2D
        data, where neighbouring pixels in storage order are not neighbours in
        |Q|, nor when the residuals no longer match the loaded data.
        """
        residuals = self._fit_contract.artifacts.residuals
        if residuals is None or self.data is None or self.is_2d:
            return None
        x = np.asarray(self.data.x, dtype=float)
        try:
            index = resolve_fit_index(self._fit_contract.artifacts.fit_index, x.size)
        except ValueError:
            return None
        residuals = np.asarray(residuals, dtype=float).ravel()
        q = x[index]
        if q.size != residuals.size:
            return None
        return residual_runs(residuals[np.argsort(q, kind='stable')])

    def _compute_component_curves(
        self, canonical_values: dict[str, float] | None = None
    ) -> dict[str, np.ndarray] | None:
        """Compute per-component curves after a fit of a '+' mixture model.

        Each component curve is ``scale · I_part(q, scale=part_scale,
        background=0)`` — matching the mixture kernel's own computation — so
        the component curves plus the background stack onto the total curve.

        Returns None for atomic models and '*' mixtures (where part curves
        would not stack to the total and would mislead when overlaid).
        Evaluation happens on the same masked q-points as the total curve.

        Args:
            canonical_values: Parameter values keyed by canonical sasmodels
                name, overriding this fitter's own. A simultaneous fit resolves
                its values through the constraint graph rather than from each
                child's parameter table, and must be able to say so; the default
                reads this fitter's values and is what the single-fit path uses.
        """
        components = self._param_manager.get_components()
        if not components:
            return None
        # The parts would be evaluated without the global polarisation (up_*)
        # and drawn nowhere: 2D plots have no component maps.
        if is_2d(self.data):
            return None

        # '*' mixtures: part intensities multiply, so additive component
        # curves are meaningless. Documented no-op.
        operation = getattr(self.kernel.info, 'operation', '+')
        if operation != '+':
            return None

        if canonical_values is None:
            canonical_values = self._param_manager.get_canonical_param_values()
        global_scale = canonical_values.get('scale', 1.0)

        # Active polydispersity settings, keyed by canonical base names.
        pd_settings: dict[str, dict[str, Any]] = {}
        if self._param_manager.is_pd_enabled():
            for base_param in self._param_manager.get_polydisperse_parameters():
                pd_config = self._param_manager.polydisperse_params[base_param]
                if pd_is_active(pd_config):
                    pd_settings[base_param] = pd_config

        # Built once and shared by every component: same resolution as the
        # fit, so the parts and the total are smeared alike.
        evaluation_data = self._evaluation_data(warn=False)

        curves: dict[str, np.ndarray] = {}
        for prefix, moniker, part_name in components:
            # Label: moniker, with the model name appended when they differ;
            # on the raw-string path moniker == prefix ('A: dab').
            if moniker == prefix and moniker != part_name:
                label = f'{prefix}: {part_name}'
            elif moniker != part_name:
                label = f'{moniker} ({part_name})'
            else:
                label = moniker

            part_kernel = load_model(part_name, dtype='single', platform='dll')
            # Evaluated through the same resolution as the fit: otherwise a
            # slit or custom-pinhole fit would overlay sharp component curves
            # under a smeared total.
            calculator = select_fit_points(
                DirectModel(evaluation_data, part_kernel), evaluation_data
            )

            # Map fitted values by stripping the component prefix; fold in
            # active PD settings the same way the posterior evaluator does.
            part_pars: dict[str, Any] = {}
            prefix_marker = f'{prefix}_'
            for canonical, value in canonical_values.items():
                if canonical.startswith(prefix_marker):
                    stripped = canonical[len(prefix_marker) :]
                    part_pars[stripped] = value
            # The part's own scale slot gets the component scale; background
            # is excluded from component curves (shown implicitly in total).
            part_scale = canonical_values.get(f'{prefix}_scale', 1.0)
            part_pars['scale'] = part_scale
            part_pars['background'] = 0.0
            for base_param, pd_config in pd_settings.items():
                if base_param.startswith(prefix_marker):
                    stripped = base_param[len(prefix_marker) :]
                    part_pars[f'{stripped}_pd'] = pd_config['pd']
                    part_pars[f'{stripped}_pd_n'] = pd_config['pd_n']
                    part_pars[f'{stripped}_pd_nsigma'] = pd_config['pd_nsigma']
                    part_pars[f'{stripped}_pd_type'] = pd_config['pd_type']

            curves[label] = global_scale * np.asarray(calculator(**part_pars))

        return curves

    def _legacy_quality_block(
        self, fit_result: dict[str, Any], fit_index: np.ndarray
    ) -> dict[str, Any]:
        """Goodness-of-fit fields for a contract rebuilt from a result dictionary.

        A dictionary that already carries ``reduced_chisq`` came from this version
        and is read verbatim. An older one carries a single ``chisq`` whose meaning
        depended on the engine — bumps stored χ²/dof, the scipy engine stored the
        raw sum — so the conversion is determined, not guessed: recover the counts
        from the fit index and the parameter block, then derive whichever of the two
        χ² values the dictionary does not hold.
        """
        if 'reduced_chisq' in fit_result:
            return {
                'chisq': fit_result['chisq'],
                'reduced_chisq': fit_result['reduced_chisq'],
                'n_points': fit_result['n_points'],
                'n_free': fit_result['n_free'],
                'dof': fit_result['dof'],
                'weighting_note': fit_result.get(
                    'weighting_note', self._weighting.note(ascii_only=True)
                ),
                'converged': fit_result.get('converged'),
                'message': fit_result.get('message', ''),
                'cov': fit_result.get('cov'),
                'cov_labels': list(fit_result.get('cov_labels', [])),
                'cov_source': fit_result.get('cov_source'),
                'on_bounds': list(fit_result.get('on_bounds', [])),
            }

        legacy_chisq = float(fit_result['chisq'])
        n_points = int(np.asarray(fit_index, dtype=bool).sum())
        n_free = sum(1 for info in fit_result['parameters'].values() if not info.get('fixed', True))
        dof = n_points - n_free
        if fit_result['engine'] == 'bumps':
            raw = legacy_chisq * dof if dof > 0 else float('nan')
            reduced = legacy_chisq
        else:
            raw = legacy_chisq
            reduced = reduced_chisq(legacy_chisq, dof)
        return {
            'chisq': raw,
            'reduced_chisq': reduced,
            'n_points': n_points,
            'n_free': n_free,
            'dof': dof,
            'weighting_note': self._weighting.note(ascii_only=True),
            'message': 'legacy result adapted from fit_result',
        }

    def _get_active_fit_contract(self) -> FitResultContract | None:
        """Return the active fit contract, adapting legacy runtime state if needed."""
        if self._fit_contract is not None:
            return self._fit_contract

        if self.fit_result is None:
            return None

        if self.fit_result['engine'] == 'bumps':
            fit_index = extract_fit_index(self._fitted_model.active_model)
            curve = np.asarray(self._fitted_model.active_model.theory())
            resolved_index = resolve_fit_index(fit_index, n_points(self.data))
            return FitResultContract(
                engine=self.fit_result['engine'],
                method=self.fit_result['method'],
                parameters=self.fit_result['parameters'],
                artifacts=FitArtifacts(fitted_curve=curve, fit_index=fit_index),
                resolution=self._resolution.as_dict(),
                weighting=self._weighting.as_dict(),
                **self._legacy_quality_block(self.fit_result, resolved_index),
            )

        # Re-evaluating legacy lmfit runtime state: use the same evaluation
        # copy the fit itself used, or the re-plotted/saved curve would be
        # unsmeared while the fit was smeared.
        evaluation_data = self._evaluation_data(warn=False)
        calculator = select_fit_points(DirectModel(evaluation_data, self.kernel), evaluation_data)
        par_dict = {name: info['value'] for name, info in self.fit_result['parameters'].items()}
        fit_index = extract_fit_index(calculator)
        resolved_index = resolve_fit_index(fit_index, n_points(self.data))
        return FitResultContract(
            engine=self.fit_result['engine'],
            method=self.fit_result['method'],
            parameters=self.fit_result['parameters'],
            artifacts=FitArtifacts(
                fitted_curve=np.asarray(calculator(**par_dict)),
                fit_index=fit_index,
            ),
            resolution=self._resolution.as_dict(),
            weighting=self._weighting.as_dict(),
            **self._legacy_quality_block(self.fit_result, resolved_index),
        )

    def fit(
        self,
        engine: Literal['bumps', 'lmfit'] = 'bumps',
        method: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Perform the fit using the specified engine.

        Args:
            engine: Fitting engine ('bumps' or 'lmfit')
            method: Optimization method (engine-specific)
                   - BUMPS: 'amoeba', 'lm', 'newton', 'de' (default: 'amoeba')
                   - LMFit: 'least_squares', 'leastsq', 'differential_evolution', etc.
                     (default: 'least_squares'; 'leastsq' ignores bounds)
            **kwargs: Additional arguments passed to the fitting engine

        Returns:
            Dictionary with ``engine``, ``method``, ``parameters`` and an
            engine-independent goodness-of-fit block: ``chisq`` (the **raw**
            weighted sum of squared residuals), ``reduced_chisq``
            (``chisq / dof``, not a number when ``dof <= 0``), ``n_points``,
            ``n_free``, ``dof``, ``converged`` (``None`` on the bumps engine,
            which reports success unconditionally), ``message``,
            ``weighting_note``, ``cov`` / ``cov_labels`` / ``cov_source``, and
            ``on_bounds``. Call :meth:`get_fit_report` for the same information
            as a self-rendering object.

            The ``parameters`` block is engine-independent too: one entry per
            model parameter, each carrying ``value``, ``stderr``, ``formatted``,
            a ``fixed`` flag (``False`` only for the parameters the optimizer
            varied) and ``linked_to`` (the parameter it follows, or ``None``).
            A follower reports its target's fitted value.

            Changed in 0.4: ``chisq`` from the bumps engine used to be
            χ²/dof. Use ``reduced_chisq`` for that value.

            Changed in 0.5: the LMFit default method is ``'least_squares'``
            (it was ``'leastsq'``, which ignores bounds), and a varying
            parameter that starts outside its bounds is refused before the
            fit.

        Raises:
            ValueError: If data or model not loaded, invalid engine, or a
                varying parameter starts outside its bounds
            NotImplementedError: If a composite model is used with an engine
                other than 'bumps'.
        """
        self._require_data()
        self._require_model()
        self._check_fit_setup(engine, method)
        # Built once: the guard inspects exactly the σ the engine will divide by.
        evaluation_data = self._evaluation_data()
        self._check_fit_uncertainties(engine, evaluation_data)
        self._check_model_for_data(evaluation_data)
        self._log_active_resolution()

        if engine == 'bumps':
            return self._fit_bumps(evaluation_data, method or DEFAULT_BUMPS_METHOD, **kwargs)
        return self._fit_lmfit(evaluation_data, method or 'least_squares', **kwargs)

    def _check_fit_setup(self, engine: str, method: str | None = None) -> None:
        """The checks of :meth:`fit` that do not need data.

        Shared with :meth:`fit_series`, which runs them once on the template
        before any dataset is touched, so a mistake in the setup costs no fits
        and the two entry points cannot drift apart.

        Raises:
            ValueError: Unknown engine or method, scipy missing for ``'lmfit'``,
                nothing free to fit, or a start value outside its bounds.
            NotImplementedError: A composite model with an engine other than
                ``'bumps'``.
        """
        if engine not in ('bumps', 'lmfit'):
            raise ValueError(f"Unknown engine '{engine}'. Use 'bumps' or 'lmfit'.")
        if engine == 'lmfit' and not LMFIT_AVAILABLE:
            raise ValueError("scipy is not installed. Use 'bumps' engine or install scipy.")
        known = BUMPS_METHODS if engine == 'bumps' else SCIPY_METHODS
        if method is not None and method not in known:
            raise ValueError(
                f"Unknown method {method!r} for engine '{engine}'. Use one of: {', '.join(known)}."
            )
        self._check_composite_engine_support(engine)
        self._check_free_parameters()
        self._check_start_values()
        self._check_scale_degeneracy()

    def _check_free_parameters(self) -> None:
        """Refuse a fit with nothing to vary.

        Counts what the engines count: varied parameters that are not link
        followers, plus active polydispersity widths. Without this an all-fixed
        model fails inside bumps with ``max() iterable argument is empty``.
        """
        if not self._param_manager.free_parameter_names():
            raise ValueError(
                'No parameter is free to vary, so there is nothing to fit. Set '
                'vary=True on at least one: set_param(name, vary=True), or '
                'set_pd_param(name, ..., vary=True) for a polydispersity width.'
            )

    def _log_active_resolution(self) -> None:
        """Report the resolution and weighting a fit is about to use.

        Before, not after: the engine's own "Initial χ²" line is already a
        smeared, weighted number, so the reader needs to know what produced it
        first.
        """
        logger.info(f'{self._resolution_line()}\nWeighting: {self._weighting.describe()}')

    def _check_composite_engine_support(self, engine: str) -> None:
        """Gate composite models to the bumps engine.

        The scipy path would probably work for composites (DirectModel accepts
        prefixed kwargs) but it is untested; failing loudly beats silently
        unvalidated results. Parameter links are *not* gated: both engines apply
        them on every model evaluation. shared= needs no gate of its own — it
        only exists on composite models, which this check already covers.
        """
        if engine == 'bumps':
            return
        snapshot = self._param_manager.snapshot_fit_state()
        if snapshot.components:
            raise NotImplementedError(
                "Composite models are currently supported by the 'bumps' engine only."
            )

    def _check_start_values(self) -> None:
        """Refuse a fit no engine can start from the current bounds.

        Two cases, reported together: a varying parameter whose bounds meet
        or cross, and a varying start value outside its bounds.

        Raises:
            ValueError: Naming every offending parameter, with its bounds and
                what to change.
        """
        messages = []
        no_range = self._param_manager.varying_params_without_range()
        if no_range:
            messages.append(f'Bounds leave no room to fit: {"; ".join(no_range)}.')
        outside = self._param_manager.start_values_outside_bounds()
        if outside:
            messages.append(
                f'Starting value outside its bounds: {"; ".join(outside)}. '
                'Move the value inside the bounds (set_param(name, value=...)) '
                'or widen the bounds.'
            )
        if messages:
            raise ValueError(' '.join(messages))

    def _check_scale_degeneracy(self) -> None:
        """Warn when the global scale and a component scale are both free.

        Under a mixture, the total intensity is scale · Σ(part_scale · I_part);
        varying both the global scale and any component scale is degenerate —
        only their product is fitted.
        """
        varying = self._param_manager.get_varying_params()
        if 'scale' not in varying:
            return
        # Atomic models can expose their own *_scale parameters (broad_peak,
        # gel_fit, ...) that are not mixture component scales.
        if not self._param_manager.get_components():
            return
        component_scales = [name for name in varying if name.endswith('_scale') and name != 'scale']
        if component_scales:
            warnings.warn(
                "Both the global 'scale' and component scale(s) "
                f'{", ".join(component_scales)} are varying. Their product is '
                'what the fit sees, so the split between them is degenerate. '
                'Fix one of them.',
                stacklevel=3,
            )

    def _check_fit_uncertainties(self, engine: str, evaluation_data: Any) -> None:
        """Validate the per-point σ a fit is about to divide by.

        Inspects the **evaluation copy** — the σ the engine will actually see
        under the active weighting mode — rather than ``self.data``. Zero σ
        (including a missing ``dI``, which arrives zero-filled) makes the bumps
        χ² infinite for every parameter set, so the bumps engine and the DREAM
        sampler cannot proceed; the scipy/lmfit
        engine falls back to unit weights for the affected points (with a
        warning from the engine itself).

        Args:
            engine: ``'bumps'``, ``'lmfit'`` or ``'dream'`` (``fit_bayesian``).
                ``'dream'`` raises like ``'bumps'``, but its message does not
                offer ``engine='lmfit'``, which is no exit from sampling.
            evaluation_data: The copy built by :meth:`_evaluation_data` that
                will be handed to the engine.

        Raises:
            ValueError: On zero σ under bumps or DREAM.
        """
        mode = self._weighting.mode
        index = get_fit_index(evaluation_data)
        # apply_weighting zero-fills a missing or empty dI, so dy is always a
        # full column here.
        dy_fit = uncertainty(evaluation_data)[index]
        n_zero = int(np.sum(np.nan_to_num(dy_fit) == 0))
        if n_zero == 0:
            return

        n_fit = int(index.sum())
        if mode == 'dI':
            detail = (
                'Data has no intensity uncertainties (dI)'
                if n_zero == n_fit
                else f'Data has {n_zero} of {n_fit} fitted points with zero intensity '
                'uncertainty (dI)'
            )
            if is_sesans(evaluation_data):
                # The usual exit, another weighting mode, is refused for SESANS.
                exits = (
                    'Provide the errors (error= of data_ops.sesans()), or exclude the '
                    'points with set_q_range()'
                )
            elif n_zero == n_fit and self._data_source.is_computed_curve():
                exits = (
                    'It is a computed curve (SincCity) with no uncertainties: use '
                    "set_weighting('abs') for equal relative weight across decades, or "
                    "set_weighting('sqrt'), and set_resolution('none'), since the curve "
                    'is unsmeared'
                )
            else:
                exits = (
                    'Provide dI values, exclude the points (mask or set_q_range'
                    + (', or mask_invalid() for 2D data' if is_2d(evaluation_data) else '')
                    + "), choose another weighting (set_weighting('sqrt') or "
                    "set_weighting('none'))"
                )
        else:
            note = self._weighting.note()
            detail = (
                f"Weighting mode '{mode}' ({SIGMA} = {note}) gives {n_zero} of {n_fit} "
                f'fitted points a zero {SIGMA}, because their intensity is exactly zero'
            )
            exits = "Exclude the points (mask or set_q_range), choose set_weighting('none')"

        if engine in ('bumps', 'dream'):
            who = 'The bumps engine' if engine == 'bumps' else 'The DREAM sampler'
            lmfit_exit = (
                ", or use engine='lmfit', which treats them as unweighted"
                if engine == 'bumps'
                else ''
            )
            raise ValueError(
                f'{detail}. {who} cannot weight such points ({CHI_SQUARED} becomes infinite). '
                f'{exits}{lmfit_exit}.'
            )
        warnings.warn(
            f'{detail}. Affected residuals will be unweighted ({SIGMA} treated as 1.0), '
            f'so these points may dominate {CHI_SQUARED} relative to points with small errors.',
            stacklevel=2,
        )

    def _check_model_for_data(self, evaluation_data: Any) -> None:
        """Checks that depend on the data's dimension, run before every fit.

        Raises:
            ValueError: For an empty selection, the 2D beta approximation, a
                polarisation channel whose magnetisation can reach zero (see
                :meth:`_check_magnetism`), or a SESANS setup that cannot apply
                (see :meth:`_check_sesans_setup`).
        """
        # Both engines would "fit" an empty selection and report chi-squared = 0.
        if not get_fit_index(evaluation_data).any():
            raise ValueError(
                'Every pixel is excluded; reset_mask() or widen set_q_range().'
                if is_2d(evaluation_data)
                else 'No data points are selected for the fit: every point is masked, '
                f'invalid or outside the {axis_text(evaluation_data).x_name} range.'
            )
        if is_sesans(evaluation_data):
            self._check_sesans_setup(evaluation_data)
        snapshot = self._param_manager.snapshot_fit_state()
        if not is_2d(evaluation_data):
            orientation = {
                p.name
                for p in self.kernel.info.parameters.kernel_parameters
                if p.type == 'orientation'
            }
            varied = sorted(orientation & set(snapshot.varying_params))
            if varied:
                warnings.warn(
                    f'Orientation parameter(s) {", ".join(varied)} vary, but they do not '
                    'affect 1D intensities (sasmodels averages over orientation). Fix them, '
                    'or fit 2D data.',
                    stacklevel=3,
                )
            return
        mode = snapshot.params.get('structure_factor_mode', {}).get('value', 0)
        if mode == 1:
            raise ValueError(
                'structure_factor_mode = 1 (the beta approximation) is not supported by '
                'sasmodels for 2D data. Set it to 0.'
            )
        self._check_magnetism(evaluation_data)

    def _check_sesans_setup(self, data: Any) -> None:
        """Refuse what a SESANS fit cannot use: the settings, and a free background.

        sasmodels sets ``background`` to zero for SESANS data, so a free one
        never moves and makes the covariance singular. A parameter linked to
        follow it gives it an effect, so that case is let through. Shared with
        :meth:`fit_series`, which runs it once the series' data kind is known.
        """
        self._check_measurement_setup(data)
        snapshot = self._param_manager.snapshot_fit_state()
        if 'background' in snapshot.varying_params and (
            'background' not in snapshot.linked_params.values()
        ):
            raise ValueError(
                "'background' is not used for SESANS data: sasmodels sets it to zero. "
                "Fix it with set_param('background', vary=False)."
            )

    def _check_magnetism(self, evaluation_data: Any) -> None:
        """Refuse or warn about magnetic setups sasmodels evaluates surprisingly.

        At zero magnetisation sasmodels switches to its non-magnetic kernel,
        which ignores the polarisation. The two kernels agree only where the
        channel factor (:func:`~iquana.modeling.magnetism.channel_factor`) is
        1, so in the other channels (spin flip, imperfect analysers) the model
        jumps when every ``*_M0`` reaches zero. Such fits are refused. Varied
        magnetic parameters the model does not respond to (``mphi`` with M
        along the beam, ``up_theta`` with an unpolarised beam, ...) are
        reported, because the fit cannot determine them.
        """
        manager = self._param_manager
        if not manager.is_magnetism_enabled():
            return
        params, links = self.params, self.get_links()
        magnetic = [name for name in manager.magnetic_parameter_names() if name not in links]
        up_i, up_f = params['up_frac_i']['value'], params['up_frac_f']['value']
        if manager.magnetic_beam() is None:
            warnings.warn(
                'The polarisation is at the sasmodels defaults (up_frac_i = up_frac_f = 0, '
                'spin-down non-spin-flip). Pass beam= to enable_magnetism() or set '
                'up_frac_i/up_frac_f to describe the experiment.',
                stacklevel=4,
            )

        # A linked amplitude takes its target's value, so judge it by the target
        # rather than leaving it out: with every *_M0 linked, an empty dict
        # would make both all() checks below vacuously True.
        amplitudes = {
            name: params[links.get(name, name)]
            for name in manager.magnetic_parameter_names()
            if name.endswith('_M0') and links.get(name, name) in params
        }
        all_zero = bool(amplitudes) and all(
            info['value'] == 0 and not info['vary'] for info in amplitudes.values()
        )
        can_vanish = bool(amplitudes) and all(
            (info['value'] == 0 and not info['vary'])
            or (info['vary'] and info['min'] <= 0 <= info['max'])
            for info in amplitudes.values()
        )
        factor = channel_factor(up_i, up_f)
        if can_vanish and abs(factor - 1) > 1e-9:
            raise ValueError(
                f'With up_frac_i = {up_i:g} and up_frac_f = {up_f:g} the magnetisation '
                'must not be able to reach zero: there sasmodels switches to its '
                'non-magnetic kernel, which ignores the polarisation and weights the '
                f'nuclear term 1 instead of {factor:.3g}, so the model jumps. Give a '
                f'varied amplitude ({", ".join(amplitudes)}) a range that excludes 0, '
                'or fix one at a non-zero value.'
            )
        if all_zero:
            warnings.warn(
                'Every magnetic amplitude (*_M0) is fixed at zero, so the model is the '
                'nuclear intensity whatever the polarisation settings say.',
                stacklevel=4,
            )
            return

        # The sensitivity probe costs 1 + N full model evaluations; spend them
        # only when there is a varied magnetic parameter to probe.
        varied = [name for name in magnetic if params[name]['vary']]
        if not varied:
            return
        base, _ = self._evaluate(evaluation_data)
        scale = np.maximum(np.abs(base), np.finfo(np.float32).tiny)
        for name in varied:
            info = params[name]
            if name.endswith('_M0'):
                step = 0.1 * max(abs(info['value']), 1.0)
            elif name.startswith('up_frac'):
                step = 0.1
            else:
                step = 15.0
            trial = (
                info['value'] + step
                if info['value'] + step <= info['max']
                else info['value'] - step
            )
            curve, _ = self._evaluate(evaluation_data, manager.canonical_overrides({name: trial}))
            if np.nanmax(np.abs(curve - base) / scale) < 1e-5:
                warnings.warn(
                    f"'{name}' varies but the model does not change with it at the current "
                    'values (for example an azimuth with the magnetisation along the beam, '
                    'or the polarisation axis with an unpolarised beam), so the fit cannot '
                    'determine it. Fix it, or change the parameters it depends on.',
                    stacklevel=4,
                )

    def _fit_bumps(
        self, data: Any, method: str = DEFAULT_BUMPS_METHOD, **kwargs: Any
    ) -> dict[str, Any]:
        """Fit *data* (the evaluation copy) using the BUMPS engine."""
        engine_output = fit_bumps(
            data=data,
            kernel=self.kernel,
            fit_state=self._param_manager.snapshot_fit_state(),
            method=method,
            weighting_note=self._weighting.note(ascii_only=True),
            **kwargs,
        )
        return self._finalize_fit(engine_output)

    def _fit_lmfit(self, data: Any, method: str = 'least_squares', **kwargs: Any) -> dict[str, Any]:
        """Fit *data* (the evaluation copy) using the scipy.optimize engine."""
        engine_output = fit_scipy(
            data=data,
            kernel=self.kernel,
            fit_state=self._param_manager.snapshot_fit_state(),
            method=method,
            weighting_note=self._weighting.note(ascii_only=True),
            **kwargs,
        )
        return self._finalize_fit(engine_output)

    def fit_bayesian(
        self,
        method: str = 'dream',
        samples: int = DEFAULT_DREAM_SAMPLES,
        burn: int = DEFAULT_DREAM_BURN,
        thin: int = DEFAULT_DREAM_THIN,
        pop: int = DEFAULT_DREAM_POP,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Perform a Bayesian (MCMC) fit using bumps' DREAM sampler.

        Samples the posterior distribution of the varying parameters and
        stores the chain alongside the usual point-estimate results, enabling
        the posterior displays: plot_posterior_pairs(),
        plot_param_distribution(), plot_posterior_predictive(),
        plot_param_correlations(), and plot_trace().

        The reported parameter values are the best (maximum-likelihood)
        posterior sample; the reported stderr is the posterior 68% credible
        half-width.

        Args:
            method: Sampler method (default 'dream').
            samples: Number of posterior samples to draw.
            burn: Number of burn-in generations to discard (DREAM's native
                unit: each generation advances every chain by one step).
            thin: Keep every nth sample.
            pop: Population (chain) scale factor per varying parameter.
            **kwargs: Additional arguments passed to bumps.fitters.fit.

        Returns:
            The same dictionary shape as :meth:`fit`, including the
            goodness-of-fit block. ``cov`` here is the sample covariance of the
            posterior draw rather than a Jacobian estimate, and ``converged`` is
            None — a sampler has no optimizer verdict, so the ``message``
            carries the sampler settings and the largest R-hat instead. The
            posterior itself is available via get_posterior(), and
            get_fit_report() renders everything as a table.

        Raises:
            ValueError: If data or model is not loaded, or no parameter varies.
            NotImplementedError: If a composite model is used — the DREAM path
                does not support them yet.
        """
        self._require_data()
        self._require_model()

        snapshot = self._param_manager.snapshot_fit_state()
        if snapshot.components:
            raise NotImplementedError(
                "Composite models are currently supported by the 'bumps' "
                "point-estimate engine only (fit(engine='bumps'))."
            )
        self._check_start_values()
        self._check_scale_degeneracy()
        # Built once and checked before any sampling starts: without the guard,
        # data with no dI failed deep inside bumps with a message naming
        # nothing the user had set.
        evaluation_data = self._evaluation_data()
        self._check_fit_uncertainties('dream', evaluation_data)
        self._check_model_for_data(evaluation_data)
        self._log_active_resolution()
        if self._weighting.mode == 'none':
            warnings.warn(
                "Weighting mode 'none' divides every residual by 1, so the "
                'posterior widths and credible intervals scale with the intensity '
                'units and are not uncertainties. Use them to compare fits under '
                'the same mode only.',
                stacklevel=2,
            )

        engine_output = fit_bumps_dream(
            data=evaluation_data,
            kernel=self.kernel,
            fit_state=self._param_manager.snapshot_fit_state(),
            method=method,
            samples=samples,
            burn=burn,
            thin=thin,
            pop=pop,
            weighting_note=self._weighting.note(ascii_only=True),
            # The predictive plot shows the file's dI, not the weighting σ
            # the evaluation copy carries.
            plot_data=self.data,
            **kwargs,
        )
        return self._finalize_fit(engine_output)

    def get_posterior(self) -> PosteriorSummary:
        """
        Return the posterior summary from the last Bayesian fit.

        Raises:
            ValueError: If no fit has been run or the last fit was not Bayesian.
        """
        contract = self._get_active_fit_contract()
        if contract is None:
            raise ValueError('No fit results available. Run fit_bayesian() first.')
        return contract.require_posterior()

    def plot_posterior_pairs(
        self,
        params: list[str] | None = None,
        show_contours: bool = True,
        show: bool | None = None,
    ) -> Figure:
        """
        Corner plot of the posterior: marginal densities and pairwise clouds.

        Args:
            params: Optional subset of parameter names (default: all sampled).
            show_contours: Overlay density contours on the pairwise panels.
            show: Same display convention as plot_results().

        Raises:
            ValueError: If the last fit was not Bayesian.
        """
        return plotting.plot_posterior_pairs(
            self.get_posterior(), params=params, show_contours=show_contours, show=show
        )

    def plot_param_distribution(
        self,
        param: str,
        bins: int = 50,
        show: bool | None = None,
    ) -> Figure:
        """
        Marginal posterior distribution for one parameter.

        Args:
            param: Name of a sampled (varying) parameter.
            bins: Number of histogram bins.
            show: Same display convention as plot_results().

        Raises:
            ValueError: If the last fit was not Bayesian.
            KeyError: If the parameter was not sampled.
        """
        return plotting.plot_param_distribution(self.get_posterior(), param, bins=bins, show=show)

    def plot_posterior_predictive(
        self,
        style: str = 'band',
        n_draws: int = DEFAULT_POSTERIOR_PREDICTIVE_DRAWS,
        log_scale: bool | None = None,
        show: bool | None = None,
    ) -> Figure:
        """
        Posterior predictive check: credible band and/or draws over the data.

        Args:
            style: 'band' (95% credible interval), 'draws' (sampled curves),
                or 'band+draws'.
            n_draws: Number of posterior samples to evaluate through the
                model. Each draw costs one sasmodels evaluation, so large
                values can be slow (especially with polydispersity).
            log_scale: Use log axes. The default (None) follows the data: log
                for I(Q), linear for SESANS, where log axes are refused.
            show: Same display convention as plot_results().

        Raises:
            ValueError: If the last fit was not Bayesian or no data is loaded.
            NotImplementedError: For 2D data, which has no 1D predictive band.
        """
        if self.is_2d:
            raise NotImplementedError(
                'The posterior predictive band is a 1D display. For 2D data use '
                'plot_results(), which shows the best posterior sample.'
            )
        contract = self._get_active_fit_contract()
        if contract is None:
            raise ValueError('No fit results available. Run fit_bayesian() first.')
        posterior = contract.require_posterior()
        posterior_data = contract.artifacts.posterior_data
        model_eval = contract.artifacts.posterior_model_eval
        if posterior_data is None or model_eval is None:
            raise ValueError('Bayesian fit does not include posterior predictive artifacts.')

        return plotting.plot_posterior_predictive(
            data=posterior_data,
            posterior=posterior,
            model_eval=model_eval,
            style=style,
            n_draws=n_draws,
            fit_index=contract.artifacts.fit_index,
            log_scale=log_scale,
            show=show,
        )

    def plot_param_correlations(
        self,
        threshold: float = 0.0,
        show: bool | None = None,
    ) -> Figure:
        """
        Heatmap of the posterior parameter correlation matrix.

        Args:
            threshold: Hide cells with |correlation| below this value.
            show: Same display convention as plot_results().

        Raises:
            ValueError: If the last fit was not Bayesian.
        """
        return plotting.plot_param_correlations(
            self.get_posterior(), threshold=threshold, show=show
        )

    def plot_trace(
        self,
        params: list[str] | None = None,
        show: bool | None = None,
    ) -> Figure:
        """
        Trace plot of the MCMC chains for each sampled parameter.

        Falls back to the combined chain when per-chain data is unavailable.

        Args:
            params: Optional subset of parameter names (default: all sampled).
            show: Same display convention as plot_results().

        Raises:
            ValueError: If the last fit was not Bayesian.
        """
        return plotting.plot_trace(self.get_posterior(), params=params, show=show)

    # =========================================================================
    # Theory preview (model evaluation without fitting)
    # =========================================================================

    def _copy_setup(self) -> 'IQuana':
        """A new fitter with this one's setup and current values: no data, no result.

        The kernel is shared, deliberately: a sasmodels KernelModel is a
        compiled model definition, not evaluation state (see
        ``MultiFitter.add_fitter``). The resolution and weighting settings are
        frozen dataclasses and are shared too. The parameter manager is copied,
        so a fit on the copy cannot move this fitter's values.
        """
        twin = IQuana()
        twin.kernel = self.kernel
        twin._param_manager = copy.deepcopy(self._param_manager)
        twin._resolution = self._resolution
        twin._weighting = self._weighting
        return twin

    def _copy_data_setup(self) -> 'IQuana':
        """A new fitter with a deep copy of this one's data and how it is read: no model.

        Carries the 2D mask convention and selection, the Q range, the
        resolution and weighting settings and the data source.
        """
        twin = IQuana()
        if self.is_2d:
            # The source's mask convention, not a re-guessed one, and its user
            # mask, which set_data() alone would not carry over.
            twin.set_data(copy.deepcopy(self.data), mask_convention=self._selection.convention)
            twin._selection = copy.deepcopy(self._selection)
        else:
            twin.set_data(copy.deepcopy(self.data))
        q_range = self.get_q_range()
        if q_range is not None:
            twin.data.qmin, twin.data.qmax = q_range
        # The copied data carries the cut in qmin/qmax, so set_data() took it as
        # the full range; without these reset_q_range() would do nothing and an
        # open end would be saved as a number.
        twin._full_q_range = self._full_q_range
        twin._q_range_request = self._q_range_request
        twin._resolution = self._resolution
        twin._weighting = self._weighting
        twin._data_source = copy.deepcopy(self._data_source)
        return twin

    def _require_data(self) -> None:
        if self.data is None:
            raise ValueError('No data loaded. Use load_data() first.')

    def _require_model(self) -> None:
        if self.kernel is None:
            raise ValueError('No model loaded. Use set_model() first.')

    def _theory_target(
        self,
        q: np.ndarray | None,
        dq: float | None,
        qx: np.ndarray | None = None,
        qy: np.ndarray | None = None,
    ) -> Any:
        """The dataset to evaluate on: an empty one on *q* or *qx*/*qy*, else the data."""
        if qx is not None or qy is not None:
            if qx is None or qy is None:
                raise ValueError('Give qx and qy together.')
            if q is not None:
                raise ValueError('Give either q (1D) or qx/qy (2D), not both.')
            return theory_data_2d(qx, qy, dq, accuracy=self._resolution.accuracy or 'low')
        if q is not None and self.is_sesans:
            raise ValueError(
                'SESANS data is evaluated on its own spin-echo lengths only: the transform '
                'needs a wavelength for each point. Leave q out.'
            )
        if q is not None:
            if self.is_magnetism_enabled():
                raise ValueError(
                    "A 1D q grid gives sasmodels' orientation-averaged nuclear curve, not "
                    'the magnetic model: magnetism is evaluated in 2D only. Use qx/qy, '
                    'or enable_magnetism(False) for the nuclear curve.'
                )
            return theory_data(q, dq)
        if dq is not None:
            raise ValueError(
                "dq applies to an explicit q grid only; the loaded data's own "
                'resolution columns are used when q is omitted.'
            )
        self._require_data()
        # The same copy a fit is handed, so a preview under set_resolution('none' |
        # 'pinhole' | 'slit') is smeared exactly like the fit that follows it. Without
        # this the preview would apply the file's own columns and its chi-squared would
        # not match the "Initial chi-squared" a bumps fit prints. warn=False: the fit
        # itself warns about missing or shadowed columns.
        return self._evaluation_data(warn=False)

    def _evaluate(
        self, data: Any, overrides: dict[str, float] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the model on *data* at the current parameters (+ overrides)."""
        self._require_model()
        pars = build_model_parameters(self._param_manager.snapshot_fit_state(), overrides)
        return evaluate_theory(data, self.kernel, pars)

    def calculate(
        self,
        q: np.ndarray | None = None,
        dq: float | None = None,
        qx: np.ndarray | None = None,
        qy: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Evaluate the model at the current parameter values, without fitting.

        Args:
            q: Q values in Å⁻¹ to evaluate on. When omitted, the loaded
                dataset's Q values are used and its resolution (dQ or slit
                columns) is applied, exactly as during a fit.
            dq: Relative resolution width ΔQ/Q applied to the *q* grid (or
                isotropically to *qx*/*qy*). Only valid with an explicit grid;
                the dataset carries its own resolution.
            qx: 2D detector x coordinates in Å⁻¹, paired point by point with
                *qy* and of the same shape; the result has that shape. Build a
                Cartesian grid with ``np.meshgrid``. Pixels at |Q| = 0 come
                back NaN.
            qy: 2D detector y coordinates in Å⁻¹, paired with *qx*.

        Returns:
            Intensities as a float64 array. On the data grid the result has
            one entry per data point, with NaN where a point is excluded from
            the fit (outside the Q range, masked, or NaN), so it can be
            plotted directly against ``fitter.data.x``.

        Raises:
            ValueError: If no model is loaded, if no data is loaded and *q* is
                omitted, if *dq* is given without *q*, or if *q*/*dq* are
                invalid.
        """
        curve, fit_index = self._evaluate(self._theory_target(q, dq, qx, qy))
        full = scatter_to_full_length(curve, fit_index)
        return full if qx is None else full.reshape(np.shape(qx))

    def plot_model(
        self,
        show_residuals: bool = True,
        log_scale: bool | None = None,
        show: bool | None = None,
        show_components: bool = False,
    ) -> Figure:
        """
        Plot the data and the model at the current parameters, without fitting.

        The notebook equivalent of watching SasView redraw the theory as you
        change a parameter: it answers "are my starting values sane?" before
        committing to a fit. Fit results are untouched — ``plot_results()``
        keeps showing the last real fit.

        The reported goodness of fit is χ²/dof — the same convention every
        engine reports as ``result['reduced_chisq']``, and the same number the
        bumps engine prints as "Initial χ²" at the start of a fit. The model is
        evaluated through the active resolution mode, exactly as a fit would,
        so the preview and the fit that follows it are directly comparable. The
        value is reported as not available when the data carries no intensity
        uncertainties, and when the free parameters outnumber the fitted points.

        Args:
            show_residuals: If True, show residuals in a separate panel.
            log_scale: Use log axes. The default (None) follows the data: log
                for I(Q), linear for SESANS, where log axes are refused.
            show: Same display convention as plot_results().
            show_components: If True and the model is a '+' mixture, overlay
                one dashed curve per component.

        Returns:
            Plotly Figure object

        Raises:
            ValueError: If no data or no model is loaded.
        """
        self._require_data()
        evaluation_data = self._evaluation_data(warn=False)
        curve, fit_index = self._evaluate(evaluation_data)

        fit_state = self._param_manager.snapshot_fit_state()
        n_free = len(fit_state.varying_params) + len(fit_state.varying_pd_params)
        quality = preview_quality(evaluation_data, curve, fit_index, n_free)

        # Current values only: nothing was estimated, so there is no stderr.
        contract = FitResultContract(
            engine=PREVIEW_ENGINE,
            method=PREVIEW_ENGINE,
            chisq=quality.chisq,
            reduced_chisq=quality.reduced_chisq,
            n_points=quality.n_points,
            n_free=quality.n_free,
            dof=quality.dof,
            weighting_note=self._weighting.note(ascii_only=True),
            parameters={
                self._param_manager.to_display_name(name): {'value': info['value']}
                for name, info in fit_state.params.items()
            },
            resolution=self._resolution.as_dict(),
            weighting=self._weighting.as_dict(),
            artifacts=FitArtifacts(
                fitted_curve=curve,
                fit_index=fit_index,
                residuals=quality.residuals,
                component_curves=self._compute_component_curves() if show_components else None,
            ),
        )

        logger.info(
            f'{OK} Model preview: {self.model_name} — '
            f'{format_reduced_chisq(quality.reduced_chisq, quality.dof, CHI_SQUARED)} at current '
            f'parameters ({quality.n_points} points, {n_free} free)'
        )

        return plot_fit(
            data=self.data,
            fit_result=contract,
            model_name=self.model_name,
            show_residuals=show_residuals,
            log_scale=log_scale,
            show=show,
            show_components=show_components,
            evaluation_data=evaluation_data,
            weighting_mode=self._weighting.mode,
        )

    def compare(
        self,
        cases: dict[str, dict[str, float]] | None = None,
        q: np.ndarray | None = None,
        dq: float | None = None,
        log_scale: bool | None = None,
        show: bool | None = None,
        show_data: bool = True,
        **sweep: Sequence[float],
    ) -> Figure:
        """
        Overlay theory curves for several parameter sets on one plot.

        Each case starts from the current parameters and applies its own
        overrides; the fitter's own parameters are never changed.

        Args:
            cases: Label -> parameter overrides, e.g.
                ``{'thin': {'radius': 20}, 'thick': {'radius': 40}}``. An
                empty override dict means the current parameters. Override
                names accept aliases, canonical names, shared names and
                polydispersity widths (``radius_pd``).
            q: Q values to evaluate on. When omitted, the loaded dataset's Q
                values and resolution are used.
            dq: Relative resolution width ΔQ/Q for the *q* grid.
            log_scale: Use log axes. The default (None) follows the data: log
                for I(Q), linear for SESANS, where log axes are refused.
            show: Same display convention as plot_results().
            show_data: If True and data is loaded, draw the measured points.
                With an explicit *q*, the data keeps its own Q grid.
            **sweep: One parameter name mapped to a sequence of values, as an
                alternative to *cases*: ``compare(radius=[20, 30, 40])``.

        Returns:
            Plotly Figure object

        Raises:
            ValueError: If no model is loaded, if neither or both spellings
                are used, if more than one sweep parameter is given, or if
                data is required but not loaded.
            KeyError: If an override names an unknown parameter.
        """
        self._require_model()
        if self.is_2d:
            raise NotImplementedError(
                'compare() overlays 1D curves. For 2D data use plot_model() at each '
                'parameter set, or calculate(qx=..., qy=...).'
            )

        if cases and sweep:
            raise ValueError('Pass either cases or a parameter sweep, not both.')
        if sweep:
            if len(sweep) > 1:
                raise ValueError(
                    f'Only one parameter can be swept at a time (got {", ".join(sweep)}). '
                    'Use the cases= form to vary several parameters.'
                )
            name, values = next(iter(sweep.items()))
            cases = {f'{name} = {value:g}': {name: value} for value in values}
        if not cases:
            raise ValueError(
                "Nothing to compare. Pass cases={'label': {...}} or a sweep such as "
                'radius=[20, 30, 40].'
            )

        target = self._theory_target(q, dq)
        curves: dict[str, np.ndarray] = {}
        for label, overrides in cases.items():
            curve, fit_index = self._evaluate(
                target, self._param_manager.canonical_overrides(overrides)
            )
            curves[label] = scatter_to_full_length(curve, fit_index)

        return plotting.plot_model_comparison(
            x=np.asarray(target.x),
            curves=curves,
            data=self.data if (show_data and self.data is not None) else None,
            model_name=self.model_name,
            log_scale=log_scale,
            show=show,
            axes=axis_text(target),
        )

    def plot_results(
        self,
        show_residuals: bool = True,
        log_scale: bool | None = None,
        show: bool | None = None,
        show_components: bool = False,
    ) -> Figure:
        """
        Plot experimental data and fitted model.

        Args:
            show_residuals: If True, show residuals in a separate panel
            log_scale: Use log axes. The default (None) follows the data: log
                for I(Q), linear for SESANS, where log axes are refused.
            show: If True, display the figure via fig.show(); if False, only
                return it. The default (None) displays the figure except in
                Jupyter notebooks, where the returned figure is rendered by
                the notebook itself (avoids showing the plot twice).
            show_components: If True and the fitted model is a '+' mixture,
                overlay one dashed curve per component (labelled by moniker).
                A documented no-op for atomic models and '*' mixtures.

        Returns:
            Plotly Figure object
        """
        contract = self._get_active_fit_contract()
        # The residual axis describes the σ the plotted fit divided by, which
        # is the fit's recorded weighting even if the mode changed since.
        weighting_mode = self._weighting.mode
        if contract is not None and contract.weighting:
            weighting_mode = contract.weighting.get('mode', weighting_mode)
        # Error bars stay on the file's dI; the evaluation copy only supplies
        # the σ for residuals a contract does not carry itself.
        return plot_fit(
            data=self.data,
            fit_result=contract,
            model_name=self.model_name,
            show_residuals=show_residuals,
            log_scale=log_scale,
            show=show,
            show_components=show_components,
            evaluation_data=None if self.data is None else self._evaluation_data(warn=False),
            weighting_mode=weighting_mode,
        )

    def fit_series(
        self,
        data: Any,
        *,
        values: Sequence[float] | str | None = None,
        variable: str | None = None,
        order: Literal['value', 'name'] | None = None,
        start: Literal['previous', 'template'] = 'previous',
        engine: Literal['bumps', 'lmfit'] = 'bumps',
        method: str | None = None,
        **kwargs: Any,
    ) -> 'SeriesResult':
        """
        Fit many datasets with this fitter's setup, one independent fit each.

        This fitter is the template: model, parameters, bounds, links,
        polydispersity, structure factor, resolution, weighting and Q cut reach
        every dataset, because each one is fitted by :meth:`fit` on a fresh copy
        of it. This fitter itself is not changed. Set it up, and usually fit one
        dataset first, then::

            series = fitter.fit_series('scan/T_{temperature}K.dat')
            series.plot('radius')
            series.flagged()

        See ``docs/series.md`` for the whole workflow.

        Args:
            data: Which datasets. An existing file path (one row); a pattern
                with ``*`` and at most one ``{name}`` placeholder that reads a
                number from each file name (``?`` and ``[`` are literal); or a
                list of paths and in-memory datasets, fitted in the order given.
            values: The series value of each dataset, when the file name does
                not hold it: a list of numbers (only with a list of datasets),
                or a dotted metadata path read from each file, such as
                ``'sample.temperature'``. Without any value the variable is
                ``index``.
            variable: Name of the series variable, overriding the derived one
                (the placeholder name, the last segment of a metadata path,
                ``'value'`` for a list). It names a table column, so it must be
                a Python identifier.
            order: Pattern only. ``'value'`` sorts by the series value (the
                default when there is one); ``'name'`` is natural file-name
                order, which a hysteresis loop or a cool-then-heat scan needs.
            start: ``'previous'`` starts each fit from the last usable row's
                fitted values; ``'template'`` starts every fit from this
                fitter's values. Bounds and vary flags always come from here.
            engine: As for :meth:`fit`.
            method: As for :meth:`fit`.
            **kwargs: Passed to :meth:`fit` for every dataset.

        Returns:
            A :class:`~iquana.series_results.SeriesResult`: the table of parameters
            against the variable, with flags, plots, drill-down into any row
            and save/load.

        Raises:
            ValueError: Before any fit, for a mistake in the call or the setup:
                no model, nothing free to fit, an unknown engine or method, no
                dataset found, a bad placeholder match, values of the wrong
                length or from two sources, duplicate labels, an invalid
                variable name, or 2D template data. A problem with one dataset
                never raises; it becomes a failed row. The exception is a file
                that cannot be read for a metadata value: without its value it
                has no place in the series.
        """
        from .series import fit_series

        return fit_series(
            self,
            data,
            values=values,
            variable=variable,
            order=order,
            start=start,
            engine=engine,
            method=method,
            **kwargs,
        )

    def suggest_models(self, candidates: Sequence[str] | None = None) -> 'ModelSuggestions':
        """
        Fit a short list of models to the loaded 1D data and rank them.

        Use it when you do not know which model to start with. Ten dilute,
        single-contrast models (sphere, ellipsoid, cylinder, lamellar, polymer
        coils, empirical laws) are fitted from starting values taken from a
        Guinier fit, and ranked by the Bayesian information criterion. This fitter's Q range, mask,
        resolution and weighting apply; the fitter itself is not changed::

            suggestions = fitter.suggest_models()
            suggestions.plot()
            best = suggestions.best.fitter      # a fitted IQuana

        The answer can be wrong: a core-shell particle or an interacting system
        is not among the candidates, and one of them may still fit well. Read
        ``verdict`` and look at the plot.

        Args:
            candidates: Model names to restrict the list to. The default fits
                all of ``iquana.suggest.CANDIDATES``.

        Returns:
            A :class:`~iquana.suggest.ModelSuggestions`: the ranked candidates,
            each with its own fitted ``IQuana``, and a verdict.

        Raises:
            ValueError: If no data is loaded, fewer than 20 points are fitted,
                or *candidates* is empty, repeats a name or holds an unknown
                one.
            TypeError: If *candidates* is a single string, not a list of names.
            NotImplementedError: For 2D and SESANS data.
        """
        self._require_data()
        if self.is_2d or self.is_sesans:
            kind = '2D' if self.is_2d else 'SESANS'
            raise NotImplementedError(
                f'suggest_models() works on 1D I(Q) data; this is {kind} data.'
            )
        n_points = int(self._fit_index().sum())
        if n_points < RESIDUAL_RUNS_MIN_POINTS:
            raise ValueError(
                f'suggest_models() needs at least {RESIDUAL_RUNS_MIN_POINTS} fitted points, '
                f'got {n_points}.'
            )
        from .suggest import suggest_models

        return suggest_models(self, candidates)

    def save_results(self, filename: str) -> None:
        """
        Save fit results to a file.

        Args:
            filename: Output file path (CSV format)
        """
        if self.fit_result is None:
            raise ValueError('No fit results to save. Run fit() first.')

        fit_contract = self._get_active_fit_contract()
        if fit_contract is None:
            raise ValueError('No fit results to save. Run fit() first.')

        save_fit_result(
            filename=filename,
            model_name=self.model_name,
            data=self.data,
            fit_result=fit_contract,
        )

        logger.info(f'{OK} Results saved to {filename}')

    # =========================================================================
    # Persistence and reporting
    # =========================================================================

    def save_analysis(self, filename: str, include_result: bool = True) -> None:
        """
        Save the complete analysis setup, and the last fit result, as JSON.

        What ``save_results()`` writes is the *outcome* of a fit. This writes
        how the fit was set up: the model expression and its component names,
        every parameter value, bound and vary flag, polydispersity, links, the
        structure factor, the resolution mode and the Q range. A dataset given
        with :meth:`set_data` has no file to point to, so its arrays are written
        too and the analysis reloads without ``data=`` (1D only: an in-memory
        2D dataset is not embedded and needs ``data=``). Reload it with
        :meth:`load_analysis`.

        JSON rather than pickle, so the file is readable, diffable, reviewable
        in a pull request, and safe to accept from a collaborator.

        **The result is only saved while it still describes the setup.** No
        setter clears a fit result, so a fitter can hold one produced by
        settings that have since changed (a parameter edited, the Q range
        restricted, the resolution switched, the data replaced). Saving the
        two together would pair a chi-squared with a configuration that never
        produced it. When they disagree, the setup is written, the result is
        left out, and the log line says which facet moved. Fit before you save,
        or save before you experiment.

        Args:
            filename: Output path for the JSON analysis file.
            include_result: When False, write the setup alone. Useful as a
                template: a configured model with no sample-specific outcome,
                ready to apply to the next dataset.

        Raises:
            AnalysisFileError: If no model is set, or the target directory
                does not exist. A subclass of ValueError.
        """
        document = write_analysis(self, filename, include_result=include_result)

        lines = [f'{OK} Analysis saved to {filename}']
        if document['result'] is not None:
            lines.append('  Fit result included')
        elif document['result_omitted'] is not None:
            lines.append(f'  Fit result NOT included: {document["result_omitted"]}')
        elif include_result:
            lines.append('  No fit result to include')
        else:
            lines.append('  Setup only (include_result=False)')
        logger.info('\n'.join(lines))

    @classmethod
    def load_analysis(
        cls,
        filename: str,
        data: Any = None,
        allow_custom_models: bool = False,
    ) -> 'IQuana':
        """
        Rebuild a fitter from a file written by :meth:`save_analysis`.

        The data file is looked for next to the analysis file first (by the
        relative path recorded when it was saved) and then at its original
        absolute path, so an analysis that travelled together with its data
        loads on another machine.

        Args:
            filename: Path to the JSON analysis file.
            data: Dataset to use instead of the recorded one: a path, an
                in-memory dataset, or a computed
                :class:`~iquana.structure.ScatteringProfile`. An analysis
                saved from ``set_data()`` with 1D data carries its dataset's
                arrays and reloads without it; a 2D one, or a file written
                before schema version 3, does not, and needs it. An explicit value that cannot be used
                is an error rather than a silent fall back to the recorded
                sample.
            allow_custom_models: Permit a model expression that is not built
                into sasmodels. Off by default: loading such an expression
                imports a plugin module named by the file, so it is code
                execution chosen by whoever wrote the file, not by you.

        Returns:
            A configured fitter. When the saved result still describes the
            restored setup and the same data, it is attached too, so
            ``plot_results()``, ``save_results()`` and ``get_fit_report()``
            work without refitting.

        Raises:
            AnalysisFileError: If the file is missing, malformed, written by a
                newer schema, describes a different model, or its data cannot
                be found. A subclass of ValueError.
        """
        return read_analysis(cls, filename, data=data, allow_custom_models=allow_custom_models)

    def report(
        self,
        filename: str | None = None,
        fmt: str | None = None,
        offline: bool = False,
    ) -> Report:
        """
        Render a shareable report: settings, result tables and the fit plot.

        One document holding everything a colleague needs to judge the fit: the
        model and data it used, how it was smeared and weighted, the Q range,
        the goodness-of-fit and parameter tables from
        :meth:`get_fit_report`, and the plot. After ``fit_bayesian()`` the
        posterior summary comes along with it.

        Before any fit this produces a configuration report instead of raising:
        the settings and the current parameter values, with a theory preview in
        place of the fit plot. That is also what an analysis loaded with
        ``include_result=False`` renders.

        **HTML needs nothing beyond the standard dependencies; Markdown needs
        an image renderer.** A Markdown report references a sidecar PNG, named
        after the report file so two reports in one directory cannot overwrite
        each other's figure. With no usable renderer the figure is left out and
        a warning says how to install one. HTML embeds the interactive plot
        either way.

        Args:
            filename: Where to write. The extension chooses the format
                (``.html``/``.htm`` or ``.md``/``.markdown``). When omitted,
                nothing is written and the report is only returned.
            fmt: Format override, ``'html'`` or ``'markdown'``. Required to
                pick a format when *filename* is omitted; defaults to HTML.
            offline: Embed the Plotly library in the HTML instead of loading it
                from a CDN. Produces a much larger file that needs no network.

        Returns:
            A Report. ``str()`` gives the Markdown, ``to_html()`` the HTML, and
            a notebook renders it directly.

        Raises:
            ValueError: If the extension does not name a supported format, or
                the target directory does not exist.
        """
        resolved = fmt or (format_for(filename) if filename else 'html')
        if resolved not in ('html', 'markdown'):
            raise ValueError(f"Unknown report format '{resolved}'. Use 'html' or 'markdown'.")

        stem = os.path.splitext(os.path.basename(filename))[0] if filename else 'report'
        report = render_report(self, offline=offline, asset_stem=stem)

        if resolved == 'markdown' and filename is None and report.assets:
            # Nowhere to put the sidecar, so the figure cannot be referenced.
            report = render_report(self, offline=offline, asset_stem=stem, include_figure=False)

        warn_if_no_image(report, resolved)
        if filename is not None:
            report.write(filename, fmt=resolved)
            logger.info(f'{OK} Report written to {filename}')
        return report
