"""Saving and reloading a joint analysis (issue #35).

The file-based round trips use the data files sasdata ships (through
``examples.example_path``): the S50 SANSPOL pair for 2D with masks and
magnetism, and Ludox silica plus this repository's simulated curve for 1D.
"""

import copy
import json
import os
import warnings

import numpy as np
import pytest

from iquana import IQuana, MultiFitter, examples, set_verbosity
from iquana.persistence import MULTI_VERSION, AnalysisFileError

SIMULATED_CSV = os.path.join(os.path.dirname(__file__), 'data', 'simulated_sans_data.csv')


@pytest.fixture(autouse=True)
def quiet():
    set_verbosity('quiet')
    yield
    set_verbosity('info')


def run(fit):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fit.fit(method='lm')


def load(path, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return MultiFitter.load_analysis(str(path), **kwargs)


def rewrite(path, mutate):
    document = json.loads(path.read_text(encoding='utf-8'))
    mutate(document)
    path.write_text(json.dumps(document), encoding='utf-8')


def one_d_fit():
    """Two 1D files: the simulated curve and Ludox silica, radius shared."""
    fit = MultiFitter()
    fit.add('sim', SIMULATED_CSV, model='sphere')
    fit.add('ludox', examples.example_path('silica_spheres'), model='sphere')
    for name in fit.names:
        fit[name].set_param('radius', value=60, min=10, max=300, vary=True)
        fit[name].set_param('scale', value=0.01, min=1e-5, max=1, vary=True)
        fit[name].set_param('background', value=0.01, min=0, max=10, vary=True)
    fit.share('radius')
    return fit


def two_d_fit():
    """The S50 SANSPOL pair from files: masks, a Q cut and magnetism per channel."""
    fit = MultiFitter()
    for name, beam in (('plus', 'sanspol+'), ('minus', 'sanspol-')):
        entry = fit.add(name, examples.example_path(f'sanspol_{name}'), model='sphere')
        entry.set_resolution('none')
        entry.mask_ring(qmax=0.008)
        entry.mask_invalid()
        entry.set_q_range(qmax=0.04)
        entry.enable_magnetism(beam=beam)
        entry.set_param('sld', value=6.0)
        entry.set_param('sld_mtheta', value=90.0)
        entry.set_param('radius', value=70, min=10, max=200, vary=True)
        entry.set_param('scale', value=0.002, min=1e-6, max=1, vary=True)
        entry.set_param('background', value=0.1, min=0, max=5, vary=True)
        entry.set_param('sld_M0', value=1.0, min=0.01, max=5, vary=True)
    fit.share('radius', 'scale', 'sld_M0')
    return fit


def simulated_2d(seed):
    return examples.simulate_2d(
        'sphere', qmax=0.15, npixels=24, seed=seed, radius=50.0, scale=0.05, background=0.01
    )


def in_memory_fit(two_d=False):
    fit = MultiFitter()
    for name, seed in (('a', 1), ('b', 2)):
        data = (
            simulated_2d(seed)
            if two_d
            else examples.simulate('sphere', radius=50, noise=0.02, seed=seed)
        )
        entry = fit.add(name, data, model='sphere')
        entry.set_resolution('none')
        entry.set_param('radius', value=45, min=10, max=200, vary=True)
        entry.set_param('scale', value=0.03, min=1e-4, max=1, vary=True)
    fit.share('radius')
    return fit


def assert_same_analysis(before, after):
    assert after.names == before.names
    for name in before.names:
        assert after[name].weight == before[name].weight
        assert after[name].model_name == before[name].model_name
        assert after[name].get_q_range() == before[name].get_q_range()
        if before[name].is_2d:
            np.testing.assert_array_equal(
                after[name].get_mask()['excluded'], before[name].get_mask()['excluded']
            )
    assert after.get_parameter_table() == before.get_parameter_table()
    assert after.get_constraints() == before.get_constraints()
    assert after.get_sharing() == before.get_sharing()


def assert_same_result(before, after):
    a, b = before.result, after.result
    assert b is not None
    for key in ('chisq', 'reduced_chisq', 'objective', 'n_points', 'n_free', 'dof'):
        assert getattr(b, key) == getattr(a, key), key
    for name, parameter in a.parameters.items():
        assert b.parameters[name].value == parameter.value
        assert b.parameters[name].stderr == parameter.stderr
    np.testing.assert_allclose(b.cov, a.cov)
    assert b.on_bounds == a.on_bounds
    for name, entry in a.datasets.items():
        np.testing.assert_allclose(b.datasets[name].fitted_curve, entry.fitted_curve, rtol=1e-9)


def assert_not_stale(fit, tmp_path):
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*configuration has changed')
        fit.plot_results(show=False)
        fit.save_results(str(tmp_path / 'export'))


# =============================================================================
# Round trips (behaviours 19, 20)
# =============================================================================


def test_round_trip_files_1d(tmp_path):
    fit = one_d_fit()
    fit.set_dataset_weight('ludox', 0.5)
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    loaded = load(path)
    assert_same_analysis(fit, loaded)
    assert_same_result(fit, loaded)
    assert_not_stale(loaded, tmp_path)


def test_round_trip_files_2d_masks_magnetism(tmp_path):
    fit = two_d_fit()
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    loaded = load(path)
    assert_same_analysis(fit, loaded)
    assert_same_result(fit, loaded)
    assert loaded['plus'].is_magnetism_enabled()
    assert loaded._entries['minus'].fitter._param_manager.magnetic_beam() == 'sanspol-'
    assert_not_stale(loaded, tmp_path)


def test_round_trip_with_a_local_link_restores_the_result(tmp_path):
    fit = MultiFitter()
    entry = fit.add('a', SIMULATED_CSV, model='sphere')
    entry.set_structure_factor('hardsphere', 'link_radius')
    entry.set_param('radius', value=60, min=10, max=300, vary=True)
    entry.set_param('scale', value=0.01, min=1e-5, max=1, vary=True)
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    loaded = load(path)
    assert_same_result(fit, loaded)


def test_open_q_range_end_stays_open_after_reload(tmp_path):
    fit = one_d_fit()
    fit['sim'].set_q_range(qmin=0.03)
    full = copy.deepcopy(fit)
    full['sim'].reset_q_range()
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    loaded = load(path)

    again = tmp_path / 'again.json'
    loaded.save_analysis(str(again))
    document = json.loads(again.read_text(encoding='utf-8'))
    assert document['datasets'][0]['analysis']['fit_range'] == {'qmin': 0.03, 'qmax': None}

    loaded['sim'].reset_q_range()
    assert loaded['sim'].get_q_range() == full['sim'].get_q_range()


def test_add_fitter_keeps_the_full_q_range_of_a_1d_source():
    source = IQuana()
    source.load_data(SIMULATED_CSV)
    source.set_model('sphere')
    full = source.get_q_range()
    source.set_q_range(qmin=0.03)
    fit = MultiFitter()
    fit.add_fitter('a', source)
    fit['a'].reset_q_range()
    assert fit['a'].get_q_range() == full


def test_in_memory_1d_embedded(tmp_path):
    fit = in_memory_fit()
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    loaded = load(path)
    assert_same_result(fit, loaded)


def test_in_memory_2d_needs_data(tmp_path):
    fit = in_memory_fit(two_d=True)
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    with pytest.raises(AnalysisFileError, match=r"Dataset 'a'.*data=\{'a': \.\.\.\}"):
        load(path)
    loaded = load(path, data={'a': simulated_2d(1), 'b': simulated_2d(2)})
    assert_same_result(fit, loaded)


# =============================================================================
# What is restored, and when (behaviours 21, 22, 23, 24)
# =============================================================================


def test_data_override_drops_result_and_warns(tmp_path):
    fit = in_memory_fit()
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    other = examples.simulate('sphere', radius=50, noise=0.02, seed=99)
    with pytest.warns(UserWarning, match='not the one this analysis was saved from'):
        loaded = MultiFitter.load_analysis(str(path), data={'a': other})
    assert loaded.result is None
    assert loaded.get_sharing() == fit.get_sharing()


def test_unknown_data_key(tmp_path):
    fit = in_memory_fit()
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    with pytest.raises(AnalysisFileError, match="'c'.*Its datasets are: a, b"):
        load(path, data={'c': object()})


@pytest.mark.parametrize(
    'change',
    [
        lambda fit: fit.set_param('a.background', value=0.02),
        lambda fit: fit.set_dataset_weight('b', 2.0),
        lambda fit: fit.constrain('b.background', 'a.background'),
    ],
)
def test_stale_result_not_saved(tmp_path, change, caplog):
    fit = in_memory_fit()
    run(fit)
    change(fit)
    path = tmp_path / 'joint.json'
    set_verbosity('info')
    with caplog.at_level('INFO', logger='iquana'):
        fit.save_analysis(str(path))
    assert 'Fit result NOT included: the configuration changed after the fit' in caplog.text
    document = json.loads(path.read_text(encoding='utf-8'))
    assert document['result'] is None
    assert document['result_omitted'] == 'the configuration changed after the fit'


def test_stale_result_after_a_mask_change_not_saved(tmp_path):
    fit = in_memory_fit(two_d=True)
    run(fit)
    fit['a'].mask_ring(qmax=0.03)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    assert json.loads(path.read_text(encoding='utf-8'))['result'] is None


def test_template_has_no_result_or_arrays(tmp_path):
    fit = in_memory_fit()
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path), include_result=False)
    document = json.loads(path.read_text(encoding='utf-8'))
    assert document['result'] is None
    assert document['result_omitted'] is None
    assert all('arrays' not in item['analysis']['data'] for item in document['datasets'])


def relationship_fit():
    fit = MultiFitter()
    for name, seed in (('a', 1), ('b', 2), ('c', 3)):
        entry = fit.add(
            name, examples.simulate('sphere', radius=50, noise=0.02, seed=seed), model='sphere'
        )
        entry.set_param('radius', value=40 + seed, min=10, max=200, vary=True)
        entry.set_param('scale', value=0.03, min=1e-4, max=1, vary=True)
        entry.set_param('background', value=0.001, min=0, max=1, vary=True)
    fit.share('radius', source='b')  # the members hold different raw values
    fit.constrain('a.sld', 6.3412345678)
    fit.constrain('c.scale', '0.5 * a.scale')
    fit.link_params('c.background', to='a.background')
    return fit


def test_relationships_round_trip(tmp_path):
    fit = relationship_fit()
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    assert_same_analysis(fit, load(path))


def test_unconstrain_after_load_restores_vary(tmp_path):
    fit = relationship_fit()
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    loaded = load(path)
    loaded.unconstrain('c.scale')
    assert loaded['c'].params['scale']['vary'] is True


def test_constant_constraint_precision(tmp_path):
    fit = relationship_fit()
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    rows = {row['parameter']: row for row in load(path).get_parameter_table()}
    assert rows['a.sld']['value'] == 6.3412345678


# =============================================================================
# Refusals (behaviours 25 to 29)
# =============================================================================


def test_wrong_loader_messages(tmp_path):
    fit = in_memory_fit()
    joint = tmp_path / 'joint.json'
    fit.save_analysis(str(joint))
    with pytest.raises(AnalysisFileError, match=r'joint analysis file\. Use MultiFitter'):
        IQuana.load_analysis(str(joint))

    single = IQuana()
    single.set_data(examples.simulate('sphere', radius=50, noise=0.02, seed=1))
    single.set_model('sphere')
    path = tmp_path / 'single.json'
    single.save_analysis(str(path))
    with pytest.raises(AnalysisFileError, match=r'single analysis file\. Use IQuana'):
        load(path)

    series = tmp_path / 'series.json'
    series.write_text(
        json.dumps({'schema': {'format': 'iquana-series', 'version': 1}}), encoding='utf-8'
    )
    with pytest.raises(AnalysisFileError, match=r'series file\. Use SeriesResult'):
        load(series)


def test_newer_schema_refused(tmp_path):
    path = tmp_path / 'joint.json'
    in_memory_fit().save_analysis(str(path))
    rewrite(path, lambda d: d['schema'].update(version=MULTI_VERSION + 1))
    with pytest.raises(AnalysisFileError, match='newer'):
        load(path)


def _drop(key):
    return lambda d: d.pop(key)


@pytest.mark.parametrize(
    'mutate, where',
    [
        (_drop('datasets'), 'datasets'),
        (lambda d: d.update(datasets=[]), 'datasets'),
        (lambda d: d['datasets'][0].pop('analysis'), r'datasets\[0\]\.analysis'),
        (
            lambda d: d['sharing'][0].update(members=['a.radius', 'zz.radius']),
            'sharing',
        ),
        (lambda d: d['sharing'][0].update(members=['a.radius', 'b.nope']), 'sharing'),
        (lambda d: d['sharing'][0].update(members=None), r'sharing\[0\]\.members'),
        (lambda d: d['constraints'][1].update(kind='constant'), r'constraints\[1\]\.value'),
        (lambda d: d['constraints'][1].update(kind='equality'), r'constraints\[1\]\.kind'),
        (lambda d: d['constraints'][0].update(value=None), r'constraints\[0\]\.value'),
        (lambda d: d['result'].update(cov=[[1.0]]), r'result\.cov'),
        (lambda d: d['result'].update(chisq='abc'), r'result\.chisq'),
        (lambda d: d['result'].update(fit_context=None), r'result\.fit_context'),
        (lambda d: d['result'].pop('parameters'), r'result\.parameters'),
        (lambda d: next(iter(d['result']['parameters'].values())).pop('value'), 'result'),
    ],
)
def test_malformed_files(tmp_path, mutate, where):
    fit = relationship_fit()
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    rewrite(path, mutate)
    with pytest.raises(AnalysisFileError, match=where):
        load(path)


def test_custom_model_needs_opt_in(tmp_path):
    path = tmp_path / 'joint.json'
    in_memory_fit().save_analysis(str(path))
    rewrite(
        path,
        lambda d: d['datasets'][1]['analysis']['configuration'].update(
            model_name='custom.evil_plugin'
        ),
    )
    with pytest.raises(AnalysisFileError, match="Dataset 'b'.*not built into"):
        load(path)
    with pytest.raises(ValueError) as excinfo:
        load(path, allow_custom_models=True)
    assert 'not built into' not in str(excinfo.value)


@pytest.mark.parametrize('where', ['dataset', 'total'])
def test_tampered_chisq_drops_result(tmp_path, where, caplog):
    fit = in_memory_fit()
    run(fit)
    path = tmp_path / 'joint.json'
    fit.save_analysis(str(path))
    if where == 'dataset':
        rewrite(path, lambda d: d['result']['datasets']['a'].update(chisq=1.0))
    else:
        rewrite(path, lambda d: d['result'].update(chisq=1.0))
    set_verbosity('info')
    with caplog.at_level('INFO', logger='iquana'):
        loaded = load(path)
    assert loaded.result is None
    assert 'Fit result not restored' in caplog.text
    assert loaded.get_sharing() == fit.get_sharing()


def test_save_refuses_unready_fitter(tmp_path):
    with pytest.raises(AnalysisFileError, match='Cannot save: No datasets'):
        MultiFitter().save_analysis(str(tmp_path / 'a.json'))
    fit = MultiFitter()
    fit.add('a', examples.simulate('sphere', radius=50, noise=0.02, seed=1))
    with pytest.raises(AnalysisFileError, match="Cannot save: Dataset 'a' has no model"):
        fit.save_analysis(str(tmp_path / 'a.json'))
    with pytest.raises(AnalysisFileError, match='Directory does not exist'):
        in_memory_fit().save_analysis(str(tmp_path / 'missing' / 'a.json'))


def test_save_keeps_existing_file_on_error(tmp_path):
    path = tmp_path / 'joint.json'
    in_memory_fit().save_analysis(str(path))
    before = path.read_text(encoding='utf-8')
    fit = MultiFitter()
    fit.add('a', examples.simulate('sphere', radius=50, noise=0.02, seed=1))
    with pytest.raises(AnalysisFileError):
        fit.save_analysis(str(path))
    assert path.read_text(encoding='utf-8') == before
