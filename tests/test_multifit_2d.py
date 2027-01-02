"""Joint fits of 2D and polarised data (issue #35).

Two spin channels of one sample are two datasets of one ``MultiFitter``, each
with its own beam preset and mask, sharing the nuclear and magnetic physics.
Images are small simulated ones, so every fit here is fast.
"""

import copy
import os
import warnings

import numpy as np
import pytest
import sasdata

from iquana import IQuana, MultiFitter, examples, multi_plotting, set_verbosity
from iquana.modeling.constraints import ConstraintError

SES_FILE = os.path.join(
    os.path.dirname(sasdata.__file__), 'example_data', 'sesans_data', 'sphere2micron.ses'
)

#: The magnetisation along the polarisation axis (+x, in the detector plane),
#: where the + and - channels differ; along the beam they would be identical.
TRUTH = {
    'radius': 50.0,
    'scale': 0.05,
    'background': 0.01,
    'sld': 4.0,
    'sld_solvent': 1.0,
    'sld_M0': 1.0,
    'sld_mtheta': 90.0,
    'sld_mphi': 0.0,
}


@pytest.fixture(autouse=True)
def quiet():
    set_verbosity('quiet')
    yield
    set_verbosity('info')


def channel(beam, seed=1, npixels=32):
    return examples.simulate_2d('sphere', qmax=0.15, npixels=npixels, beam=beam, seed=seed, **TRUTH)


def add_channel(fit, name, beam, seed=1, data=None):
    """A magnetic sphere entry with radius, scale and sld_M0 free."""
    entry = fit.add(name, channel(beam, seed) if data is None else data, model='sphere')
    entry.set_resolution('none')
    entry.mask_ring(qmax=0.01)
    entry.enable_magnetism(beam=beam)
    for key, value in TRUTH.items():
        entry.set_param(key, value=value)
    entry.set_param('radius', value=45, min=10, max=200, vary=True)
    entry.set_param('scale', value=0.03, min=1e-4, max=1, vary=True)
    entry.set_param('sld_M0', value=0.5, min=0.05, max=5, vary=True)
    return entry


def sanspol_fit():
    fit = MultiFitter()
    add_channel(fit, 'plus', 'sanspol+', seed=1)
    add_channel(fit, 'minus', 'sanspol-', seed=2)
    fit.share('radius', 'scale', 'sld_M0')
    return fit


def run(fit, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fit.fit(method='lm', **kwargs)


@pytest.fixture(scope='module')
def fitted():
    """A fitted two-channel analysis, shared by the read-only tests."""
    set_verbosity('quiet')
    fit = sanspol_fit()
    run(fit)
    set_verbosity('info')
    return fit


def one_d_sphere(seed=3):
    return examples.simulate(
        'sphere', radius=TRUTH['radius'], scale=0.05, background=0.01, noise=0.02, seed=seed
    )


def read_curve(path):
    lines = [
        line
        for line in path.read_text(encoding='utf-8').splitlines()
        if line and not line.startswith('#')
    ]
    columns = lines[0].split(',')
    values = np.array([[float(cell) for cell in line.split(',')] for line in lines[1:]])
    return dict(zip(columns, values.T, strict=True))


# =============================================================================
# Adding 2D data (behaviours 1, 2)
# =============================================================================


def test_add_accepts_2d_object_and_file():
    fit = MultiFitter()
    assert fit.add('image', channel('sanspol+'), model='sphere').is_2d
    assert fit.add('file', examples.example_path('p123_2d'), model='sphere').is_2d
    assert not fit.add('curve', one_d_sphere(), model='sphere').is_2d


def test_sesans_still_refused():
    with pytest.raises(ValueError, match='not supported by MultiFitter'):
        MultiFitter().add('ses', SES_FILE, model='sphere')


def test_add_fitter_keeps_mask_convention_range_and_magnetism():
    source = IQuana()
    source.set_data(channel('sanspol+'), mask_convention='include')
    source.set_model('sphere')
    source.mask_ring(qmax=0.01)
    source.mask_box(qx=(-0.002, 0.002))
    source.set_q_range(qmax=0.12)
    source.enable_magnetism(beam='sanspol+')

    fit = MultiFitter()
    fit.add_fitter('a', source)
    entry = fit._entries['a'].fitter
    np.testing.assert_array_equal(entry._selection.user_excluded, source._selection.user_excluded)
    assert entry._selection.operations == source._selection.operations
    assert entry._selection.convention == 'include'
    assert entry.get_q_range() == source.get_q_range()
    assert fit['a'].is_magnetism_enabled()
    assert entry._param_manager.magnetic_beam() == 'sanspol+'

    before = fit['a'].get_mask()['fitted']
    source.mask_ring(qmax=0.05)
    assert fit['a'].get_mask()['fitted'] == before


# =============================================================================
# Handle: masks and magnetism (behaviours 3, 4, 5)
# =============================================================================


def test_handle_masks_match_single_fitter():
    image = channel('sanspol+')
    single = IQuana()
    single.set_data(image)
    fit = MultiFitter()
    handle = fit.add('a', image, model='sphere')
    for target in (single, handle):
        target.mask_ring(qmax=0.01)
        target.mask_box(qy=(0.1, 0.2))
        target.mask_invalid()
    assert handle.get_mask()['fitted'] == single.get_mask()['fitted']
    np.testing.assert_array_equal(handle.get_mask()['excluded'], single.get_mask()['excluded'])

    mask = np.zeros(len(image.qx_data), dtype=bool)
    mask[:100] = True
    single.set_mask(mask)
    handle.set_mask(mask)
    assert handle.get_mask()['fitted'] == single.get_mask()['fitted']
    handle.reset_mask()
    assert handle.get_mask()['user'] == 0


def test_handle_masks_refuse_1d():
    handle = MultiFitter().add('a', one_d_sphere(), model='sphere')
    with pytest.raises(ValueError, match='Pixel masks apply to 2D data'):
        handle.mask_ring(qmax=0.01)


def test_enable_magnetism_per_entry():
    fit = MultiFitter()
    fit.add('a', channel('sanspol+'), model='sphere')
    fit.add('b', channel('sanspol-'), model='sphere')
    fit['a'].enable_magnetism(beam='sanspol+')
    assert fit['a'].is_magnetism_enabled()
    assert not fit['b'].is_magnetism_enabled()
    rows = {row['parameter'] for row in fit.get_parameter_table()}
    assert 'a.sld_M0' in rows
    assert 'b.sld_M0' not in rows
    fit['b'].enable_magnetism(beam='sanspol-')
    fit.share('sld_M0')
    assert any(group['root'].endswith('sld_M0') for group in fit.get_sharing())


def test_enable_magnetism_refuses_1d_entry():
    handle = MultiFitter().add('a', one_d_sphere(), model='sphere')
    with pytest.raises(ValueError, match='Magnetism needs 2D data'):
        handle.enable_magnetism(beam='sanspol+')


def test_disabling_magnetism_under_a_relationship_rolls_back():
    fit = sanspol_fit()
    with pytest.raises(ConstraintError):
        fit['plus'].enable_magnetism(False)
    assert fit['plus'].is_magnetism_enabled()


def test_beam_preset_refused_under_a_relationship():
    fit = sanspol_fit()
    fit.share('up_frac_f')
    before = fit['plus'].params['up_frac_i']['value']
    with pytest.raises(ValueError, match='part of a relationship'):
        fit['plus'].enable_magnetism(beam='sanspol-')
    assert fit['plus'].params['up_frac_i']['value'] == before
    assert fit._entries['plus'].fitter._param_manager.magnetic_beam() == 'sanspol+'


def test_setting_a_spin_fraction_marks_the_beam_custom(capsys):
    fit = sanspol_fit()
    fit.set_param('plus.up_frac_i', value=0.9)
    fit.describe()
    lines = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line.strip()}
    assert 'magnetism: custom' in lines['plus']
    assert 'magnetism: sanspol-' in lines['minus']


def test_fit_keeps_the_preset_name_of_a_fixed_fraction():
    fit = sanspol_fit()
    run(fit)
    assert fit._entries['plus'].fitter._param_manager.magnetic_beam() == 'sanspol+'


# =============================================================================
# Fitting (behaviours 6, 7, 8, 9)
# =============================================================================


def test_joint_sanspol_fit_recovers_truth(fitted):
    result = fitted.result
    assert result.n_free == 3
    expected_points = sum(fitted[name].get_mask()['fitted'] for name in fitted.names)
    assert result.n_points == expected_points
    for name in ('radius', 'scale', 'sld_M0'):
        parameter = result.parameters[f'plus.{name}']
        assert abs(parameter.value - TRUTH[name]) < 5 * parameter.stderr, name
    plus, minus = result.datasets['plus'], result.datasets['minus']
    assert not np.allclose(plus.fitted_curve, minus.fitted_curve)
    assert result.parameters['plus.up_frac_i'].value == 1.0
    assert result.parameters['minus.up_frac_i'].value == 0.0


def test_single_2d_entry_matches_iquana():
    image = channel('sanspol+')
    single = IQuana()
    single.set_data(image)
    single.set_model('sphere')
    single.set_resolution('none')
    single.mask_ring(qmax=0.01)
    single.enable_magnetism(beam='sanspol+')
    for key, value in TRUTH.items():
        single.set_param(key, value=value)
    single.set_param('radius', value=45, min=10, max=200, vary=True)
    single.set_param('scale', value=0.03, min=1e-4, max=1, vary=True)
    single.set_param('sld_M0', value=0.5, min=0.05, max=5, vary=True)

    fit = MultiFitter()
    fit.add_fitter('a', single)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        alone = single.fit(engine='bumps', method='lm')
    joint = run(fit)

    assert joint.chisq == pytest.approx(alone['chisq'], rel=1e-6)
    for name in ('radius', 'scale', 'sld_M0'):
        assert joint.parameters[f'a.{name}'].value == pytest.approx(
            alone['parameters'][name]['value'], rel=1e-6
        )
        assert joint.parameters[f'a.{name}'].stderr == pytest.approx(
            alone['parameters'][name]['stderr'], rel=1e-6
        )


def test_mixed_1d_and_2d_entries_fit_together(tmp_path):
    fit = MultiFitter()
    fit.add('image', channel('unpolarised'), model='sphere')
    fit.add('curve', one_d_sphere(), model='sphere')
    for name in fit.names:
        fit[name].set_resolution('none')
        fit[name].set_param('radius', value=45, min=10, max=200, vary=True)
        fit[name].set_param('scale', value=0.03, min=1e-4, max=1, vary=True)
    fit['image'].mask_ring(qmax=0.01)
    fit.share('radius')
    result = run(fit)
    assert result.datasets['image'].is_2d
    assert not result.datasets['curve'].is_2d

    fit.save_results(str(tmp_path))
    assert list(read_curve(tmp_path / 'image_curve.csv'))[:2] == ['Qx', 'Qy']
    assert list(read_curve(tmp_path / 'curve_curve.csv'))[0] == 'Q'


def test_2d_dataset_result_shapes_and_copies(fitted):
    entry = fitted.result.datasets['plus']
    pixels = fitted['plus'].get_mask()['pixels']
    assert len(entry.fitted_curve) == entry.n_points
    assert len(entry.residuals) == entry.n_points
    assert len(entry.objective_residuals) == entry.n_points
    assert int(entry.selection().sum()) == entry.n_points
    for array in (entry.observed_qx, entry.observed_qy, entry.observed_intensity):
        assert len(array) == pixels
    assert entry.to_dict()['dimension'] == 2

    snapshot = fitted.result.datasets['plus'].observed_intensity.copy()
    data = fitted._entries['plus'].fitter.data
    original = np.array(data.data, copy=True)
    data.data[:] = 0.0
    try:
        np.testing.assert_array_equal(entry.observed_intensity, snapshot)
    finally:
        data.data[:] = original


# =============================================================================
# Describe and preflight (behaviours 10, 11, 12, 13)
# =============================================================================


def test_describe_counts_fitted_pixels_and_names_beam(capsys):
    fit = sanspol_fit()
    fit.describe()
    out = capsys.readouterr().out
    line = next(line for line in out.splitlines() if line.strip().startswith('plus '))
    assert f'{fit["plus"].get_mask()["fitted"]} pts' in line
    assert 'magnetism: sanspol+' in line


def test_fit_refuses_empty_selection():
    fit = sanspol_fit()
    fit['plus'].set_mask(np.ones(fit['plus'].get_mask()['pixels'], dtype=bool))
    with pytest.raises(ValueError, match="Dataset 'plus' has no points"):
        run(fit)


def test_fit_refuses_zero_di_pixels():
    image = channel('sanspol+')
    image.err_data = np.array(image.err_data, dtype=float)
    image.err_data[700] = 0.0
    fit = MultiFitter()
    add_channel(fit, 'a', 'sanspol+', data=image)
    with pytest.raises(ValueError, match=r"Dataset 'a'.*mask_invalid\(\)"):
        run(fit)
    fit['a'].mask_invalid()
    run(fit)


def test_fit_refuses_beta_approximation_2d():
    fit = MultiFitter()
    entry = fit.add('a', channel('unpolarised'), model='sphere')
    entry.set_structure_factor('hardsphere')
    entry.set_param('structure_factor_mode', value=1)
    entry.set_param('radius', value=45, min=10, max=200, vary=True)
    with pytest.raises(ValueError, match="^Dataset 'a':.*beta approximation"):
        run(fit)


def test_fit_refuses_vanishing_magnetisation_shared_across_entries():
    fit = MultiFitter()
    add_channel(fit, 'a', 'pa++', seed=1)
    add_channel(fit, 'b', 'pa+-', seed=2)
    fit['a'].set_param('sld_M0', min=0.0)  # the range that reaches 0 is set on a
    # b alone would pass (fixed, non-zero); share() intersects the bounds, so b's
    # own range must not exclude 0 either.
    fit['b'].set_param('sld_M0', value=1.0, min=-10.0, max=10.0, vary=False)
    fit.share('sld_M0', source='a')
    with pytest.raises(ValueError, match="^Dataset 'b':.*must not be able to reach zero"):
        run(fit)


def test_fit_refuses_vanishing_derived_magnetisation():
    fit = MultiFitter()
    add_channel(fit, 'a', 'pa++', seed=1)
    add_channel(fit, 'b', 'pa+-', seed=2)
    fit['a'].set_param('sld_M0', min=-1.0, max=5.0)
    # constrain() narrows a's range to keep b inside b's own bounds, so those
    # must allow 0 for the derived value to reach it.
    fit['b'].set_param('sld_M0', min=-10.0, max=10.0)
    fit.constrain('b.sld_M0', '0.5 * a.sld_M0')
    with pytest.raises(ValueError, match="^Dataset 'b':.*must not be able to reach zero"):
        run(fit)


def test_fit_warns_about_insensitive_magnetic_parameter():
    fit = MultiFitter()
    entry = add_channel(fit, 'a', 'sanspol+')
    entry.set_param('sld_mtheta', value=0.0)
    entry.set_param('sld_mphi', min=-180, max=180, vary=True)
    with pytest.warns(UserWarning, match="Dataset 'a': 'sld_mphi' varies but"):
        fit.fit(method='lm')


def test_fit_warns_about_default_polarisation():
    fit = MultiFitter()
    entry = fit.add('a', channel('unpolarised'), model='sphere')
    entry.enable_magnetism()
    entry.set_param('sld_M0', value=1.0)
    entry.set_param('sld_mtheta', value=90.0)
    entry.set_param('radius', value=45, min=10, max=200, vary=True)
    with pytest.warns(UserWarning, match="Dataset 'a': The polarisation is at the sasmodels"):
        fit.fit(method='lm')


# =============================================================================
# State (behaviours 14, 15, 16)
# =============================================================================


def test_mask_change_makes_result_stale(tmp_path):
    fit = sanspol_fit()
    run(fit)
    fit['plus'].mask_ring(qmax=0.03)
    with pytest.warns(UserWarning, match='configuration has changed'):
        fit.plot_results(show=False)
    with pytest.warns(UserWarning, match='configuration has changed'):
        fit.save_results(str(tmp_path))


def test_failed_handle_call_rolls_back_mask_and_range():
    fit = sanspol_fit()
    handle = fit['plus']
    mask, q_range = handle.get_mask(), handle.get_q_range()
    params = copy.deepcopy(handle.params)
    with pytest.raises(ValueError):
        handle.set_resolution('slit', slit_length=0.1)
    with pytest.raises(ValueError):
        handle.set_mask(np.zeros(3, dtype=bool))
    np.testing.assert_array_equal(handle.get_mask()['excluded'], mask['excluded'])
    assert handle.get_q_range() == q_range
    assert handle.params == params


def test_calculate_2d_full_length_with_nan():
    fit = sanspol_fit()
    curves = fit.calculate()
    mask = fit['plus'].get_mask()
    assert len(curves['plus']) == mask['pixels']
    assert np.isnan(curves['plus'][mask['excluded']]).all()
    assert np.isfinite(curves['plus'][~mask['excluded']]).all()


def test_calculate_refuses_q_grid_for_2d():
    fit = sanspol_fit()
    with pytest.raises(ValueError, match="Dataset 'plus' is 2D"):
        fit.calculate(q={'plus': np.linspace(0.01, 0.1, 20)})


# =============================================================================
# Plots and export (behaviours 17, 18)
# =============================================================================


def colour_axes(figure, traces):
    return {trace.coloraxis for trace in traces}


def test_plot_results_2d_heatmaps_and_colour_axes(fitted):
    figure = fitted.plot_results(show=False)
    maps = [trace for trace in figure.data if trace.type == 'heatmap']
    assert len(maps) == 6
    plus, minus = maps[:3], maps[3:]
    assert colour_axes(figure, plus).isdisjoint(colour_axes(figure, minus))
    assert len(colour_axes(figure, plus)) == 2
    assert np.isnan(np.asarray(plus[1].z, dtype=float)).any()  # the masked beam stop
    assert figure.layout.width == multi_plotting.FIGURE_WIDTH_2D_PIXELS


def test_plot_without_residuals_2d(fitted):
    figure = fitted.plot_results(show=False, show_residuals=False)
    assert [trace.type for trace in figure.data] == ['heatmap'] * 4


def test_plot_1d_only_figure_unchanged():
    fit = MultiFitter()
    for name, seed in (('a', 3), ('b', 4)):
        fit.add(name, one_d_sphere(seed), model='sphere')
        fit[name].set_param('radius', value=45, min=10, max=200, vary=True)
    run(fit)
    figure = fit.plot_results(show=False)
    assert {trace.type for trace in figure.data} == {'scatter'}
    names = [trace.name for trace in figure.data]
    assert names == [
        'Experimental Data',
        'Joint fit',
        'a residuals',
        'Experimental Data',
        'Joint fit',
        'b residuals',
    ]
    layout = figure.layout.to_plotly_json()
    assert len([key for key in layout if key.startswith('xaxis')]) == 4
    assert len([key for key in layout if key.startswith('yaxis')]) == 4
    assert figure.layout.width == multi_plotting.FIGURE_WIDTH_PIXELS


def test_overlay_refuses_2d():
    data = channel('sanspol+')
    fitter = IQuana()
    fitter.set_data(data)
    fitter.set_model('sphere')
    index = fitter._fit_index()
    panel = multi_plotting.DatasetPanel.from_dataset(
        name='a',
        model='sphere',
        data=fitter.data,
        fitted_curve=np.ones(int(index.sum())),
        fit_index=index,
        residuals=None,
    )
    with pytest.raises(ValueError, match='cannot show a 2D dataset'):
        multi_plotting.plot_multi([panel], title='', overlay=True, show=False)


def test_plot_mixed_1d_and_2d_figure():
    fit = MultiFitter()
    fit.add('image', channel('unpolarised'), model='sphere')
    fit.add('curve', one_d_sphere(), model='sphere')
    for name in fit.names:
        fit[name].set_param('radius', value=45, min=10, max=200, vary=True)
    fit['image'].mask_ring(qmax=0.01)
    run(fit)
    figure = fit.plot_results(show=False)
    assert [trace.type for trace in figure.data[:3]] == ['heatmap'] * 3
    assert {trace.type for trace in figure.data[3:]} == {'scatter'}
    curve = next(trace for trace in figure.data if trace.name == 'Joint fit')
    residuals = next(trace for trace in figure.data if trace.name == 'curve residuals')
    axis = figure.layout['xaxis' + residuals.xaxis[1:]]
    assert axis.matches == curve.xaxis


def test_plot_model_2d_preview():
    figure = sanspol_fit().plot_model(show=False)
    assert [trace.type for trace in figure.data] == ['heatmap'] * 6


def test_save_results_2d_curve_file_reconstructs_chisq(fitted, tmp_path):
    fitted.save_results(str(tmp_path))
    curve = read_curve(tmp_path / 'plus_curve.csv')
    assert list(curve) == [
        'Qx',
        'Qy',
        'I_exp',
        'dI_exp',
        'I_fit',
        'Residual',
        'Objective_residual',
    ]
    entry = fitted.result.datasets['plus']
    assert len(curve['Qx']) == entry.n_points
    assert float(np.sum(curve['Residual'] ** 2)) == pytest.approx(entry.chisq, rel=1e-6)
