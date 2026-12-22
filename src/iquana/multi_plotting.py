"""Figure assembly for a simultaneous fit: one panel per dataset, on one figure.

The default is a stack rather than an overlay. Datasets in a joint fit routinely
differ by orders of magnitude in intensity and cover different Q ranges — that is
usually *why* they are being fitted together — so a single pair of axes would
compress the interesting one into a line. Each dataset gets its own axes, with
its residual panel tied to it, and the figure grows downwards.

Overlaying comparable curves is still useful and available through
``overlay=True``; it is offered as a second view rather than the only one.

A 2D dataset gets one row of three maps instead (data, model, residuals), with
colour axes of its own. A figure holding any 2D dataset has three columns, and
each 1D dataset's rows span all three.
"""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .data.view import SANS_AXES, AxisText, intensity, is_2d, q_magnitude, uncertainty
from .plotting import (
    COMPONENT_CURVE_COLORS,
    error_bars,
    resolve_log_scale,
    resolve_show,
    subset,
)
from .plotting2d import (
    INTENSITY_COLORSCALE,
    RESIDUAL_COLORSCALE,
    _intensity_panel,
    _log_limits,
    build_grid,
)

__all__ = ['DatasetPanel', 'plot_multi']

#: Vertical pixels each dataset's panel (plus residuals) gets. Fixed per panel
#: rather than shared out of a fixed total, so five datasets produce a taller
#: figure instead of five unreadable strips.
PANEL_HEIGHT_PIXELS = 420
RESIDUAL_HEIGHT_PIXELS = 140
FIGURE_WIDTH_PIXELS = 900
#: Width of a figure holding a 2D dataset: three maps side by side.
FIGURE_WIDTH_2D_PIXELS = 420 * 3 + 120


@dataclass(slots=True)
class DatasetPanel:
    """One dataset's contribution to a multi-panel figure.

    Carries the observation arrays themselves rather than a dataset object, so a
    panel built from a fit result cannot silently pick up observations that
    belong to a different one. :meth:`from_dataset` is the convenience for the
    preview path, where "current data" is exactly what is wanted.

    A panel with a ``grid`` is 2D: ``q`` then holds |Q| per pixel and the maps
    are drawn on that grid.
    """

    name: str
    model: str
    #: Full-length measured arrays.
    q: np.ndarray
    intensity: np.ndarray
    uncertainty: np.ndarray | None
    dq: np.ndarray | None
    #: Model intensities at the fitted points only.
    fitted_curve: np.ndarray
    #: Boolean selection of fitted points, or None when every point was used.
    fit_index: np.ndarray | None
    #: Residuals at the fitted points, or None when the data carries no dI.
    residuals: np.ndarray | None
    weight: float = 1.0
    #: Per-component curves on the fitted points, for a '+' mixture model.
    component_curves: dict[str, np.ndarray] | None = None
    #: The display grid of a 2D dataset (:func:`iquana.plotting2d.build_grid`).
    grid: Any = None

    @classmethod
    def from_dataset(
        cls,
        name: str,
        model: str,
        data: Any,
        fitted_curve: np.ndarray,
        fit_index: np.ndarray | None,
        residuals: np.ndarray | None,
        weight: float = 1.0,
        component_curves: dict[str, np.ndarray] | None = None,
    ) -> 'DatasetPanel':
        """Build a panel from a live ``Data1D`` or ``Data2D``, for previews."""
        two_d = is_2d(data)
        dq = None if two_d else getattr(data, 'dx', None)
        return cls(
            name=name,
            model=model,
            q=q_magnitude(data),
            intensity=intensity(data),
            uncertainty=uncertainty(data),
            dq=None if dq is None else np.asarray(dq),
            fitted_curve=fitted_curve,
            fit_index=fit_index,
            residuals=residuals,
            weight=weight,
            component_curves=component_curves,
            grid=build_grid(data) if two_d else None,
        )

    def selection(self) -> np.ndarray:
        if self.fit_index is None:
            return np.ones(len(np.asarray(self.q)), dtype=bool)
        return np.asarray(self.fit_index, dtype=bool)


def plot_multi(
    panels: list[DatasetPanel],
    title: str,
    show_residuals: bool = True,
    log_scale: bool | None = None,
    show: bool | None = None,
    preview: bool = False,
    residual_label: str = 'Residuals (σ)',
    overlay: bool = False,
    show_components: bool = False,
    axes: AxisText = SANS_AXES,
) -> go.Figure:
    """Build the figure for a preview or a completed simultaneous fit.

    Args:
        panels: One entry per dataset, in the order they should appear.
        title: Figure title, normally carrying the joint goodness of fit.
        show_residuals: Give each dataset a residual panel beneath its curve.
        log_scale: Log axes, as for a single fit; None follows *axes*.
        show: ``True`` to call ``fig.show()``, ``False`` to only return the
            figure. The default follows the single-fit convention: show, except
            in a notebook where the returned figure is rendered anyway.
        preview: Label the curves as a model preview rather than a fit.
        residual_label: Y-axis label for the residual panels. The caller sets
            this so residuals in sigma units and objective residuals cannot be
            mistaken for each other.
        overlay: Draw every dataset on one pair of axes instead of stacking.
            Not available when a panel is 2D.
        show_components: For a '+' mixture model, overlay one dashed curve per
            component beneath the total. A no-op where no component curves were
            computed.
        axes: What the panels hold: I(Q) unless every panel is SESANS data.

    Raises:
        ValueError: If there is nothing to plot, a fitted curve does not match
            the number of fitted points in its dataset, or *overlay* is asked
            for with a 2D panel.
    """
    if not panels:
        raise ValueError('Nothing to plot: the analysis has no datasets.')
    two_d = any(panel.grid is not None for panel in panels)
    if overlay and two_d:
        raise ValueError(
            'overlay=True draws curves on one pair of axes and cannot show a 2D dataset.'
        )
    log_scale = resolve_log_scale(log_scale, axes)

    for panel in panels:
        expected = int(panel.selection().sum())
        if len(np.asarray(panel.fitted_curve)) != expected:
            raise ValueError(
                f"Dataset '{panel.name}': the model curve has "
                f'{len(np.asarray(panel.fitted_curve))} points but {expected} were fitted.'
            )

    if overlay:
        figure = _overlay_figure(panels, log_scale, preview, axes)
    elif two_d:
        figure = _mixed_figure(
            panels, show_residuals, log_scale, preview, residual_label, show_components, axes
        )
    else:
        figure = _stacked_figure(
            panels, show_residuals, log_scale, preview, residual_label, show_components, axes
        )

    width = FIGURE_WIDTH_2D_PIXELS if two_d else FIGURE_WIDTH_PIXELS
    figure.update_layout(title=title, template='plotly_white', width=width)
    if resolve_show(show):
        figure.show()
    return figure


def _stacked_figure(
    panels: list[DatasetPanel],
    show_residuals: bool,
    log_scale: bool,
    preview: bool,
    residual_label: str,
    show_components: bool,
    axes: AxisText,
) -> go.Figure:
    rows_per_panel = 2 if show_residuals else 1
    rows = len(panels) * rows_per_panel
    heights: list[float] = []
    for _ in panels:
        heights.append(PANEL_HEIGHT_PIXELS)
        if show_residuals:
            heights.append(RESIDUAL_HEIGHT_PIXELS)
    total = float(sum(heights))

    # One title per row; the residual rows under each panel get a blank so the
    # dataset name sits above its curve rather than above its residuals.
    titles: list[str] = []
    for panel in panels:
        weight = f' (weight {panel.weight:g})' if panel.weight != 1.0 else ''
        titles.append(f'{panel.name} — {panel.model}{weight}')
        titles.extend([''] * (rows_per_panel - 1))

    figure = make_subplots(
        rows=rows,
        cols=1,
        row_heights=[height / total for height in heights],
        # Deliberately not shared: Q ranges differ between datasets, and a
        # shared axis would force the widest range onto every panel.
        shared_xaxes=False,
        vertical_spacing=min(0.04, 0.5 / max(rows - 1, 1)),
        subplot_titles=titles,
    )

    for position, panel in enumerate(panels):
        data_row = position * rows_per_panel + 1
        _add_curve_rows(
            figure,
            panel,
            data_row,
            show_residuals,
            log_scale,
            preview,
            residual_label,
            show_components,
            axes,
            legend=position == 0,
        )

    figure.update_layout(height=int(total) + 80 * len(panels))
    return figure


def _add_curve_rows(
    figure: go.Figure,
    panel: DatasetPanel,
    data_row: int,
    show_residuals: bool,
    log_scale: bool,
    preview: bool,
    residual_label: str,
    show_components: bool,
    axes: AxisText,
    legend: bool,
) -> None:
    """Draw a 1D panel's curve in *data_row* and its residuals in the row below."""
    axis_type = 'log' if log_scale else 'linear'
    for trace in _panel_traces(panel, preview, legend, show_components):
        figure.add_trace(trace, row=data_row, col=1)
    figure.update_yaxes(title_text=axes.y_title, type=axis_type, row=data_row, col=1)
    figure.update_xaxes(type=axis_type, row=data_row, col=1)

    if not show_residuals:
        figure.update_xaxes(title_text=axes.x_title, row=data_row, col=1)
        return

    residual_row = data_row + 1
    if panel.residuals is not None:
        figure.add_trace(
            go.Scatter(
                x=subset(panel.q, panel.selection()),
                y=np.asarray(panel.residuals, dtype=float),
                mode='markers',
                name=f'{panel.name} residuals',
                marker={'size': 5},
                opacity=0.6,
                showlegend=False,
            ),
            row=residual_row,
            col=1,
        )
    figure.add_hline(y=0, line_dash='dash', line_color='gray', row=residual_row, col=1)
    figure.update_yaxes(
        title_text=residual_label if panel.residuals is not None else 'Residuals (no dI)',
        row=residual_row,
        col=1,
    )
    figure.update_xaxes(
        title_text=axes.x_title,
        type=axis_type,
        # Tie the residuals to the curve above them, so zooming one dataset
        # keeps its two panels aligned without dragging the others along. Read
        # from the figure: a 2D row above takes three axis numbers.
        matches=_axis_name(figure, data_row, 1),
        row=residual_row,
        col=1,
    )


def _axis_name(figure: go.Figure, row: int, col: int) -> str:
    """Plotly's reference for the x axis of a subplot: 'x', 'x4', ..."""
    return figure.get_subplot(row, col).xaxis.plotly_name.replace('xaxis', 'x')


def _mixed_figure(
    panels: list[DatasetPanel],
    show_residuals: bool,
    log_scale: bool,
    preview: bool,
    residual_label: str,
    show_components: bool,
    axes: AxisText,
) -> go.Figure:
    """Three columns: a 2D panel is one row of maps, a 1D panel spans the columns."""
    specs: list[list[dict | None]] = []
    heights: list[float] = []
    titles: list[str] = []
    first_rows: list[int] = []
    for panel in panels:
        first_rows.append(len(specs) + 1)
        weight = f' (weight {panel.weight:g})' if panel.weight != 1.0 else ''
        label = f'{panel.name} — {panel.model}{weight}'
        if panel.grid is None:
            specs.append([{'colspan': 3}, None, None])
            heights.append(PANEL_HEIGHT_PIXELS)
            titles.append(label)
            if show_residuals:
                specs.append([{'colspan': 3}, None, None])
                heights.append(RESIDUAL_HEIGHT_PIXELS)
                titles.append('')
            continue
        maps = _has_residual_map(panel, show_residuals)
        specs.append([{}, {}, {} if maps else None])
        heights.append(PANEL_HEIGHT_PIXELS)
        titles.extend([f'{label}: data', 'model'] + (['residuals'] if maps else []))
    total = float(sum(heights))

    figure = make_subplots(
        rows=len(specs),
        cols=3,
        specs=specs,
        row_heights=[height / total for height in heights],
        vertical_spacing=min(0.04, 0.5 / max(len(specs) - 1, 1)),
        horizontal_spacing=0.08,
        subplot_titles=titles,
    )

    legend_drawn = False
    colour_axes = 0
    for panel, row in zip(panels, first_rows, strict=True):
        if panel.grid is None:
            _add_curve_rows(
                figure,
                panel,
                row,
                show_residuals,
                log_scale,
                preview,
                residual_label,
                show_components,
                axes,
                legend=not legend_drawn,
            )
            legend_drawn = True
            continue
        _add_maps(figure, panel, row, show_residuals, log_scale, residual_label, colour_axes)
        colour_axes += 2

    figure.update_layout(height=int(total) + 80 * len(panels))
    return figure


def _has_residual_map(panel: DatasetPanel, show_residuals: bool) -> bool:
    return show_residuals and panel.residuals is not None


def _add_maps(
    figure: go.Figure,
    panel: DatasetPanel,
    row: int,
    show_residuals: bool,
    log_scale: bool,
    residual_label: str,
    colour_axes: int,
) -> None:
    """Draw a 2D panel's data, model and residual maps in *row*.

    The data and model maps share one colour axis and the residual map has a
    second, both this panel's own (numbers *colour_axes* + 1 and + 2), so two
    datasets never share a colour range.
    """
    grid = panel.grid
    index = panel.selection()
    observed = np.where(index, np.asarray(panel.intensity, dtype=float), np.nan)
    sigma = (
        None
        if panel.uncertainty is None
        else np.where(index, np.asarray(panel.uncertainty, dtype=float), np.nan)
    )
    limits = _log_limits(observed, sigma)
    model = np.full(observed.size, np.nan)
    model[index] = np.asarray(panel.fitted_curve, dtype=float)
    maps = [
        ('data', _intensity_panel(grid.image(observed), log_scale, limits), 1),
        ('model', _intensity_panel(grid.image(model), log_scale, limits), 1),
    ]
    if _has_residual_map(panel, show_residuals):
        full = np.full(observed.size, np.nan)
        full[index] = np.asarray(panel.residuals, dtype=float)
        image = grid.image(full)
        maps.append(('residuals', {'z': image, 'customdata': image}, 2))

    intensity_axis = _colour_axis_name(colour_axes + 1)
    residual_axis = _colour_axis_name(colour_axes + 2)
    for column, (name, values, which) in enumerate(maps, start=1):
        label = 'residual' if which == 2 else 'I'
        figure.add_trace(
            go.Heatmap(
                x=grid.qx,
                y=grid.qy,
                z=values['z'],
                customdata=values['customdata'],
                coloraxis=intensity_axis if which == 1 else residual_axis,
                hovertemplate=(
                    f'qx=%{{x:.4g}}<br>qy=%{{y:.4g}}<br>{label}=%{{customdata:.4g}}'
                    f'<extra>{panel.name} {name}</extra>'
                ),
            ),
            row=row,
            col=column,
        )
        figure.update_xaxes(title_text='Qx (Å⁻¹)', row=row, col=column)
        figure.update_yaxes(
            scaleanchor=_axis_name(figure, row, column), scaleratio=1, row=row, col=column
        )
    figure.update_yaxes(title_text='Qy (Å⁻¹)', row=row, col=1)

    low, high = figure.get_subplot(row, 1).yaxis.domain
    placement = {'y': (low + high) / 2, 'len': high - low}
    residual_map = len(maps) == 3
    layout = {
        intensity_axis: {
            'colorscale': INTENSITY_COLORSCALE,
            'cmin': limits[0] if log_scale else None,
            'cmax': limits[1] if log_scale else None,
            'colorbar': {
                'title': 'log₁₀ I' if log_scale else 'I',
                'x': 0.64 if residual_map else 1.0,
                **placement,
            },
        },
    }
    if residual_map:
        residual_image = maps[2][1]['z']
        span = (
            float(np.nanmax(np.abs(residual_image))) if np.isfinite(residual_image).any() else 1.0
        )
        layout[residual_axis] = {
            'colorscale': RESIDUAL_COLORSCALE,
            'cmin': -span,
            'cmax': span,
            'colorbar': {'title': residual_label, 'x': 1.02, **placement},
        }
    figure.update_layout(**layout)


def _colour_axis_name(number: int) -> str:
    return 'coloraxis' if number == 1 else f'coloraxis{number}'


def _panel_traces(
    panel: DatasetPanel, preview: bool, legend: bool, show_components: bool = False
) -> list[go.Scatter]:
    index = panel.selection()
    excluded = ~index
    traces = [
        go.Scatter(
            x=subset(panel.q, index),
            y=subset(panel.intensity, index),
            error_y=error_bars(subset(panel.uncertainty, index)),
            error_x=error_bars(subset(panel.dq, index)),
            mode='markers',
            name='Experimental Data',
            legendgroup='data',
            showlegend=legend,
            opacity=0.6,
            marker={'size': 5, 'color': '#636efa'},
        )
    ]
    if excluded.any():
        traces.append(
            go.Scatter(
                x=subset(panel.q, excluded),
                y=subset(panel.intensity, excluded),
                mode='markers',
                name='Excluded Data',
                legendgroup='excluded',
                showlegend=legend,
                opacity=0.4,
                marker={'size': 5, 'color': 'lightgray'},
            )
        )
    traces.append(
        go.Scatter(
            x=subset(panel.q, index),
            y=np.asarray(panel.fitted_curve, dtype=float),
            mode='lines',
            name='Model (current parameters)' if preview else 'Joint fit',
            legendgroup='model',
            showlegend=legend,
            line={'color': 'red', 'width': 2},
        )
    )

    if show_components and panel.component_curves:
        q = subset(panel.q, index)
        for position, (label, curve) in enumerate(panel.component_curves.items()):
            values = np.asarray(curve, dtype=float)
            if len(values) != len(q):
                warnings.warn(
                    f"Component curve '{label}' of dataset '{panel.name}' has "
                    f'{len(values)} points but {len(q)} were fitted; omitting it.',
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            traces.append(
                go.Scatter(
                    x=q,
                    y=values,
                    mode='lines',
                    name=f'{panel.name}: {label}',
                    line={
                        'dash': 'dash',
                        'width': 1.5,
                        'color': COMPONENT_CURVE_COLORS[position % len(COMPONENT_CURVE_COLORS)],
                    },
                )
            )
    return traces


def _overlay_figure(
    panels: list[DatasetPanel], log_scale: bool, preview: bool, axes: AxisText
) -> go.Figure:
    """Every dataset on one pair of axes, colour-coded by dataset."""
    figure = go.Figure()
    for position, panel in enumerate(panels):
        colour = COMPONENT_CURVE_COLORS[position % len(COMPONENT_CURVE_COLORS)]
        index = panel.selection()
        figure.add_trace(
            go.Scatter(
                x=subset(panel.q, index),
                y=subset(panel.intensity, index),
                error_y=error_bars(subset(panel.uncertainty, index)),
                mode='markers',
                name=panel.name,
                legendgroup=panel.name,
                opacity=0.5,
                marker={'size': 5, 'color': colour},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=subset(panel.q, index),
                y=np.asarray(panel.fitted_curve, dtype=float),
                mode='lines',
                name=f'{panel.name} {"model" if preview else "fit"}',
                legendgroup=panel.name,
                line={'color': colour, 'width': 2},
            )
        )
    axis_type = 'log' if log_scale else 'linear'
    figure.update_xaxes(title_text=axes.x_title, type=axis_type)
    figure.update_yaxes(title_text=axes.y_title, type=axis_type)
    figure.update_layout(height=600)
    return figure
