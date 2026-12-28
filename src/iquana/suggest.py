"""Suggest a model for a 1D I(Q) dataset by fitting a short list of candidates.

:meth:`iquana.IQuana.suggest_models` is the public entry point. Every model in
:data:`CANDIDATES` is fitted from starting values derived from the data, and
the fits are ranked by the Bayesian information criterion. The same data and
settings give the same answer.

The candidates are dilute, single-contrast shapes and empirical laws. SLDs stay
at the sasmodels defaults, because for these models the contrast only multiplies
the intensity and the amplitude absorbs it. Core-shell models are left out for
the same reason: their curve shape depends on SLD ratios that the data alone
cannot supply.
"""

import math
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from plotly.graph_objects import Figure

from .console import logger, raised_level
from .data.loader import has_real_data
from .fitter import IQuana
from .modelfree import guinier
from .plotting import plot_model_comparison
from .report import _format_number, json_safe

#: ΔBIC from which the better model has "strong evidence" (Kass and Raftery 1995).
STRONG_EVIDENCE = 6.0

CAVEAT = (
    'Candidates are dilute, single-contrast shapes and empirical laws; '
    'a model outside the list can fit better.'
)


@dataclass(frozen=True)
class _Candidate:
    """How to start one model.

    ``starts`` holds one set of lengths per start, as multiples of the starting
    Rg; ``others`` maps the remaining varied parameters to (start, min, max).
    """

    amplitude: str = 'scale'
    starts: tuple[dict[str, float], ...] = ({},)
    others: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    pd_widths: dict[str, float] = field(default_factory=dict)


# Each factor makes the start reproduce the starting Rg. Lamellae have no Rg,
# so three thicknesses are tried.
CANDIDATES: dict[str, _Candidate] = {
    # Rg² = 3R²/5
    'sphere': _Candidate(starts=({'radius': math.sqrt(5 / 3)},), pd_widths={'radius': 0.03}),
    # Rg² = (2Re² + Rp²)/5, prolate Rp = 2Re and oblate Rp = Re/2
    'ellipsoid': _Candidate(
        starts=(
            {'radius_equatorial': math.sqrt(5 / 6), 'radius_polar': 2 * math.sqrt(5 / 6)},
            {'radius_equatorial': 1 / math.sqrt(0.45), 'radius_polar': 0.5 / math.sqrt(0.45)},
        )
    ),
    # Rg² = R²/2 + L²/12, rod L = 10R and disc L = 0.2R
    'cylinder': _Candidate(
        starts=(
            {'radius': 1 / 2.972, 'length': 10 / 2.972},
            {'radius': 1 / 0.7095, 'length': 0.2 / 0.7095},
        )
    ),
    'lamellar': _Candidate(starts=({'thickness': 0.3}, {'thickness': 1.0}, {'thickness': 3.0})),
    'mono_gauss_coil': _Candidate(amplitude='i_zero', starts=({'rg': 1.0},)),
    'polymer_excl_volume': _Candidate(starts=({'rg': 1.0},), others={'porod_exp': (2.0, 1.0, 4.0)}),
    'power_law': _Candidate(others={'power': (3.0, 0.0, 6.0)}),
    # I ∝ (1 + q²ξ²)⁻² gives Rg² = 6ξ²
    'dab': _Candidate(starts=({'cor_length': 1 / math.sqrt(6)},)),
    # I ∝ (1 + q²ξ²)⁻¹ gives Rg² = 3ξ²
    'lorentz': _Candidate(starts=({'cor_length': 1 / math.sqrt(3)},)),
    'guinier_porod': _Candidate(
        starts=({'rg': 1.0},), others={'s': (0.5, 0.0, 2.9), 'porod_exp': (3.5, 3.0, 6.0)}
    ),
}


@dataclass
class ModelSuggestion:
    """One candidate model and its fit.

    ``fitter`` is a fitted :class:`~iquana.IQuana`, independent of the one that
    was asked, ready for ``plot_results()`` or a further fit. A candidate that
    could not be fitted has ``fitter`` None, ``error`` set and NaN statistics.

    ``flags`` holds the codes of ``fitter.get_fit_report().checks``
    (``correlated``, ``undetermined``, ``residual_structure``), then
    ``on_bounds``, ``not_converged`` and ``chisq_high`` (a reduced chi-squared
    more than three standard deviations above 1, on data with real dI).
    """

    model: str
    rank: int
    fitter: IQuana | None
    chisq: float
    reduced_chisq: float
    bic: float
    delta_bic: float
    n_free: int
    flags: list[str]
    error: str | None = None

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        """The varied parameters, as in the result of ``fit()``; empty if the fit failed."""
        if self.fitter is None:
            return {}
        parameters = self.fitter.fit_result['parameters']
        return {name: info for name, info in parameters.items() if not info['fixed']}


@dataclass
class ModelSuggestions:
    """The ranked result of :meth:`iquana.IQuana.suggest_models`.

    ``verdict`` is ``'single'`` (one model fits best), ``'ambiguous'`` (the data
    cannot tell the leading models apart), ``'none_describes'`` (even the best
    one leaves structure in the residuals) or ``'none_fitted'``; ``headline``
    says the same in a sentence. ``rg`` is the radius of gyration the starting
    values came from, and ``rg_source`` says whether it is a Guinier fit
    (``'guinier'``) or only 1.3 / q_min (``'q-range'``).

    Index it by position or by model name: ``result[0]``, ``result['sphere']``.
    """

    candidates: list[ModelSuggestion]
    verdict: str
    headline: str
    rg: float
    rg_source: str
    n_points: int

    @property
    def best(self) -> ModelSuggestion | None:
        """The first candidate, or None when no candidate could be fitted."""
        return None if self.verdict == 'none_fitted' else self.candidates[0]

    def __len__(self) -> int:
        return len(self.candidates)

    def __iter__(self) -> Iterator[ModelSuggestion]:
        return iter(self.candidates)

    def __getitem__(self, key: int | str) -> ModelSuggestion:
        if not isinstance(key, str):
            return self.candidates[key]
        for candidate in self.candidates:
            if candidate.model == key:
                return candidate
        raise KeyError(key)

    def format_summary(self) -> str:
        """Return the headline and the ranked candidates as plain text."""
        rows = [('rank', 'model', 'chi2r', 'dBIC', 'free', 'flags')]
        rows += [
            (
                str(c.rank),
                c.model,
                _format_number(c.reduced_chisq),
                _format_number(c.delta_bic),
                str(c.n_free),
                ', '.join(c.flags) if c.error is None else f'failed: {c.error}',
            )
            for c in self.candidates
        ]
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        table = [
            '  '.join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
            for row in rows
        ]
        start = f'Starting Rg {_format_number(self.rg)} A ({self.rg_source})'
        return '\n'.join([self.headline, f'{start}, {self.n_points} points', *table, CAVEAT])

    def __str__(self) -> str:
        return self.format_summary()

    def to_dict(self) -> dict[str, Any]:
        """Return the result as JSON-ready data, without the fitters."""
        payload = {f.name: getattr(self, f.name) for f in fields(self) if f.name != 'candidates'}
        payload['candidates'] = [
            {f.name: getattr(c, f.name) for f in fields(c) if f.name != 'fitter'}
            | {'parameters': c.parameters}
            for c in self.candidates
        ]
        return json_safe(payload)

    def plot(self, top: int = 3, show: bool | None = None) -> Figure:
        """Overlay the data and the fits of the first *top* candidates.

        Args:
            top: How many candidates to draw; failed ones are skipped.
            show: Same display convention as ``IQuana.plot_results()``.

        Raises:
            ValueError: If no candidate could be fitted.
        """
        if self.best is None:
            raise ValueError('Nothing to plot: no candidate could be fitted.')
        data = self.best.fitter.data
        return plot_model_comparison(
            x=data.x,
            curves={
                f'{c.model} (chi2r {_format_number(c.reduced_chisq)})': c.fitter.calculate()
                for c in self.candidates[:top]
                if c.fitter is not None
            },
            data=data,
            model_name='suggested models',
            show=show,
        )


@dataclass(frozen=True)
class _Guess:
    """Starting values read off the fitted points."""

    level: float  # intensity of the high-Q tail
    rg: float
    rg_source: str
    length_bounds: tuple[float, float]


def suggest_models(source: IQuana, candidates: Sequence[str] | None = None) -> ModelSuggestions:
    """Fit the candidates to *source*'s data and rank them.

    The implementation of :meth:`iquana.IQuana.suggest_models`, which checks
    the data first.
    """
    models = _select(candidates)
    with raised_level(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        guess = _starting_guess(source)
        ranked = _rank([_fit_candidate(source, model, guess) for model in models])
    verdict, headline = _judge(ranked)
    result = ModelSuggestions(
        candidates=ranked,
        verdict=verdict,
        headline=headline,
        rg=guess.rg,
        rg_source=guess.rg_source,
        n_points=int(source._fit_index().sum()),
    )
    logger.info(result.format_summary())
    return result


def _select(candidates: Sequence[str] | None) -> list[str]:
    """The models to fit, in table order."""
    if candidates is None:
        return list(CANDIDATES)
    unknown = [name for name in candidates if name not in CANDIDATES]
    if unknown:
        raise ValueError(
            f'Unknown candidate {", ".join(map(repr, unknown))}. '
            f'Supported candidates: {", ".join(CANDIDATES)}.'
        )
    if not candidates:
        raise ValueError('candidates is empty. Leave it out to fit all of them.')
    if len(set(candidates)) != len(candidates):
        raise ValueError('candidates names a model more than once.')
    return [name for name in CANDIDATES if name in candidates]


def _starting_guess(source: IQuana) -> _Guess:
    index = source._fit_index()
    q, intensity = np.asarray(source.data.x)[index], np.asarray(source.data.y)[index]
    order = np.argsort(q)
    q, intensity = q[order], intensity[order]
    level = float(np.median(intensity[-max(5, len(q) // 10) :]))
    try:
        rg, rg_source = float(guinier(source.data, background=level / 2).rg), 'guinier'
    except ValueError:  # no Guinier region, too few points, slit-smeared data
        rg, rg_source = float(1.3 / q[0]), 'q-range'
    return _Guess(level, rg, rg_source, (float(0.1 / q[-1]), float(100 / q[0])))


def _fit_candidate(source: IQuana, model: str, guess: _Guess) -> ModelSuggestion:
    """Fit one model from each of its starts and keep the lowest chi-squared.

    BIC is taken for errors of unknown common scale (Schwarz 1978), so the
    ranking does not depend on whether dI is correctly scaled.
    """
    best, error = None, None
    for start in CANDIDATES[model].starts:
        try:
            fitter = _fit_start(source, model, start, guess)
        except Exception as exc:  # noqa: BLE001 - one bad start must not stop the others
            error = f'{type(exc).__name__}: {exc}'
            continue
        chisq = fitter.fit_result['chisq']
        if not math.isfinite(chisq):
            error = 'chi-squared is not finite'
        elif best is None or chisq < best.fit_result['chisq']:
            best = fitter
    if best is None:
        nan = math.nan
        return ModelSuggestion(model, 0, None, nan, nan, nan, nan, 0, [], error)

    fit = best.fit_result
    n, k = fit['n_points'], fit['n_free']
    return ModelSuggestion(
        model=model,
        rank=0,
        fitter=best,
        chisq=fit['chisq'],
        reduced_chisq=fit['reduced_chisq'],
        bic=n * math.log(max(fit['chisq'], 1e-300) / n) + k * math.log(n),
        delta_bic=math.nan,
        n_free=k,
        flags=_flags(best),
    )


def _fit_start(source: IQuana, model: str, start: dict[str, float], guess: _Guess) -> IQuana:
    """Fit *model* to a copy of the data from one set of starting lengths."""
    candidate, level = CANDIDATES[model], guess.level
    background = level / 2
    low, high = guess.length_bounds

    fitter = source._copy_data_setup()
    fitter.set_model(model)
    for name, factor in start.items():
        value = min(max(factor * guess.rg, low), high)
        fitter.set_param(name, value=value, min=low, max=high, vary=True)
    for name, (value, lower, upper) in candidate.others.items():
        fitter.set_param(name, value=value, min=lower, max=upper, vary=True)
    for name, width in candidate.pd_widths.items():
        fitter.set_pd_param(name, pd_width=width, pd_type='gaussian', vary=True)
    fitter.set_param('scale', value=1.0, vary=False)

    # The amplitude is linear, so its start is the least-squares one for the
    # curve of unit amplitude.
    fitter.set_param(candidate.amplitude, value=1.0)
    fitter.set_param('background', value=0.0)
    index = fitter._fit_index()
    curve = fitter.calculate()[index]
    signal = np.asarray(fitter.data.y)[index] - background
    amplitude = np.sum(curve * signal) / np.sum(curve**2)
    if not (np.isfinite(amplitude) and amplitude > 0):
        amplitude = np.max(signal) / np.max(curve)
    if not (np.isfinite(amplitude) and amplitude > 0):
        amplitude = 1.0
    fitter.set_param(candidate.amplitude, value=float(amplitude), min=0, max=math.inf, vary=True)
    fitter.set_param(
        'background',
        value=background,
        min=min(0.0, 2 * level),
        max=max(0.0, 2 * level),
        vary=level != 0,
    )
    fitter.fit(engine='lmfit', method='least_squares')
    return fitter


def _flags(fitter: IQuana) -> list[str]:
    fit = fitter.fit_result
    flags = [code for code, _ in fitter.get_fit_report().checks]
    if fit['on_bounds']:
        flags.append('on_bounds')
    if fit['converged'] is False:
        flags.append('not_converged')
    if (
        fitter.get_weighting()['mode'] == 'dI'
        and has_real_data(fitter.data.dy)
        and fit['dof'] > 0
        and fit['reduced_chisq'] > 1 + 3 * math.sqrt(2 / fit['dof'])
    ):
        flags.append('chisq_high')
    return flags


def _rank(candidates: list[ModelSuggestion]) -> list[ModelSuggestion]:
    """Order by BIC, ties and failures in table order, and fill in rank and delta_bic."""
    ranked = sorted(candidates, key=lambda c: math.inf if c.fitter is None else c.bic)
    for position, candidate in enumerate(ranked, start=1):
        candidate.rank = position
        candidate.delta_bic = candidate.bic - ranked[0].bic
    return ranked


def _judge(ranked: list[ModelSuggestion]) -> tuple[str, str]:
    """The verdict code and its sentence, in plain ASCII."""
    fitted = [c for c in ranked if c.fitter is not None]
    if not fitted:
        return 'none_fitted', 'No candidate could be fitted.'
    best, others = fitted[0], fitted[1:]
    if 'residual_structure' in best.flags:
        return 'none_describes', (
            f'None of the candidates describes the data: the best one, {best.model}, '
            'leaves structure in the residuals.'
        )
    rivals = [
        c.model
        for c in others
        if c.delta_bic < STRONG_EVIDENCE and 'residual_structure' not in c.flags
    ]
    if rivals:
        verdict = 'ambiguous'
        names = ', '.join([best.model, *rivals[:-1]])
        headline = (
            f'{names} and {rivals[-1]} fit equally well: these data cannot tell them apart '
            f'(dBIC < {STRONG_EVIDENCE:g}).'
        )
    else:
        verdict = 'single'
        runner_up = (
            f' (next: {others[0].model}, dBIC = {_format_number(others[0].delta_bic)})'
            if others
            else ''
        )
        headline = f'{best.model} fits best{runner_up}.'
    if 'chisq_high' in best.flags:
        headline += (
            f' Its reduced chi-squared, {_format_number(best.reduced_chisq)}, is above what the '
            'error bars allow: the uncertainties are too small or the model is incomplete.'
        )
    return verdict, headline
