"""Model suggestion: candidate fits, ranking, verdicts and the result object."""

import copy
import json
import math

import numpy as np
import pytest

import iquana
from iquana import IQuana, data_ops, examples
from iquana.console import logger
from iquana.suggest import CANDIDATES, ModelSuggestion, _judge

SPHERE = {'radius': 60, 'radius_pd': 0.1, 'scale': 0.01, 'background': 0.01}


def make_fitter(model='sphere', **parameters):
    """A fitter holding simulated data, with resolution off as in the design's cases."""
    data = examples.simulate(model, noise=0.02, seed=3, npoints=120, **(parameters or SPHERE))
    fitter = IQuana()
    fitter.set_data(data)
    fitter.set_resolution('none')
    return fitter


@pytest.fixture(scope='module')
def asked():
    """A fitter with its own model, Q range and weighting, before and after one call."""
    fitter = make_fitter()
    fitter.set_model('cylinder')
    fitter.set_param('radius', value=33, min=1, max=99, vary=True)
    fitter.set_q_range(0.006, 0.4)
    fitter.set_weighting('sqrt')
    before = (fitter.data, copy.deepcopy(fitter.params))
    return fitter, before, fitter.suggest_models()


@pytest.fixture(scope='module')
def result(asked):
    return asked[2]


@pytest.fixture
def failing_fit(monkeypatch):
    """Make ``fit()`` raise for the given models, or for all of them."""
    original = IQuana.fit

    def install(*models):
        def fit(self, *args, **kwargs):
            if not models or self.model_name in models:
                raise RuntimeError('no luck')
            return original(self, *args, **kwargs)

        monkeypatch.setattr(IQuana, 'fit', fit)

    return install


class TestPreconditions:
    def test_requires_data(self):
        with pytest.raises(ValueError, match='No data loaded'):
            IQuana().suggest_models()

    @pytest.mark.parametrize('kind', ['2D', 'SESANS'])
    def test_refuses_2d_and_sesans(self, kind):
        if kind == '2D':
            data = examples.simulate_2d('sphere', radius=60, npixels=16)
        else:
            z = np.linspace(100, 3000, 30)
            data = data_ops.sesans(
                z,
                depolarisation=-1e-3 * z / 3000,
                error=np.full(30, 1e-5),
                wavelength=2.11,
                acceptance=0.0168,
            )
        fitter = IQuana()
        fitter.set_data(data)
        with pytest.raises(NotImplementedError, match=rf'1D I\(Q\) data; this is {kind}'):
            fitter.suggest_models()

    def test_requires_twenty_points(self):
        fitter = make_fitter()
        q = np.sort(fitter.data.x)
        fitter.set_q_range(qmax=float(q[18]))
        with pytest.raises(ValueError, match='at least 20 fitted points, got 19'):
            fitter.suggest_models()
        fitter.set_q_range(qmax=float(q[19]))
        assert fitter.suggest_models(['power_law']).n_points == 20

    def test_candidates_argument(self):
        fitter = make_fitter()
        with pytest.raises(ValueError, match="'cube'") as caught:
            fitter.suggest_models(['sphere', 'cube'])
        assert all(name in str(caught.value) for name in CANDIDATES)
        with pytest.raises(ValueError, match='empty'):
            fitter.suggest_models([])
        with pytest.raises(ValueError, match='more than once'):
            fitter.suggest_models(['sphere', 'dab', 'sphere'])

        subset = fitter.suggest_models(['dab', 'sphere'])
        assert [c.model for c in subset] == ['sphere', 'dab']
        assert subset.verdict == 'single'
        assert subset.headline.startswith('sphere fits best (next: dab, dBIC = ')
        assert fitter.suggest_models(['sphere']).headline == 'sphere fits best.'

    def test_candidates_must_not_be_one_string(self):
        fitter = make_fitter()
        with pytest.raises(TypeError, match=r"such as \['sphere'\], not a string"):
            fitter.suggest_models('sphere')
        names = (name for name in ('dab', 'sphere'))
        assert [c.model for c in fitter.suggest_models(names)] == ['sphere', 'dab']


CASES = [
    ('sphere', SPHERE, ('radius', 'radius_pd')),
    (
        'ellipsoid',
        {'radius_polar': 150, 'radius_equatorial': 30, 'scale': 0.01, 'background': 0.01},
        ('radius_polar', 'radius_equatorial'),
    ),
    (
        'ellipsoid',
        {'radius_polar': 20, 'radius_equatorial': 100, 'scale': 0.01, 'background': 0.01},
        ('radius_polar', 'radius_equatorial'),
    ),
    (
        'cylinder',
        {'radius': 20, 'length': 400, 'scale': 0.01, 'background': 0.01},
        ('radius', 'length'),
    ),
    (
        'cylinder',
        {'radius': 150, 'length': 20, 'scale': 0.01, 'background': 0.01},
        ('radius', 'length'),
    ),
    ('lamellar', {'thickness': 40, 'scale': 0.01, 'background': 0.01}, ('thickness',)),
    ('mono_gauss_coil', {'rg': 60, 'i_zero': 50, 'background': 0.05}, ('rg',)),
    (
        'polymer_excl_volume',
        {'rg': 60, 'porod_exp': 1.7, 'scale': 50, 'background': 0.05},
        ('rg', 'porod_exp'),
    ),
    ('power_law', {'power': 3, 'scale': 1e-6, 'background': 0.05}, ('power',)),
    ('dab', {'cor_length': 40, 'scale': 50, 'background': 0.05}, ('cor_length',)),
    ('lorentz', {'cor_length': 40, 'scale': 50, 'background': 0.05}, ('cor_length',)),
    # A Porod exponent below 3, which the first version could not reach.
    (
        'guinier_porod',
        {'rg': 60, 's': 0.5, 'porod_exp': 2.5, 'scale': 50, 'background': 0.05},
        ('rg', 's', 'porod_exp'),
    ),
]
CASE_IDS = [
    'sphere',
    'ellipsoid-prolate',
    'ellipsoid-oblate',
    'cylinder-rod',
    'cylinder-disc',
    *(case[0] for case in CASES[5:]),
]


class TestRanking:
    @pytest.mark.parametrize(('model', 'truth', 'checked'), CASES, ids=CASE_IDS)
    def test_generating_model_ranks_first(self, model, truth, checked):
        suggestions = make_fitter(model, **truth).suggest_models()
        assert suggestions.best.model == model
        assert suggestions.verdict in ('single', 'ambiguous')
        for name in checked:
            value = suggestions.best.parameters[name]['value']
            assert value == pytest.approx(truth[name], rel=0.05), name

    def test_monodisperse_sphere_is_ambiguous(self):
        suggestions = make_fitter(radius=60, scale=0.01, background=0.01).suggest_models()
        assert {c.model for c in suggestions.candidates[:2]} == {'sphere', 'ellipsoid'}
        assert suggestions.verdict == 'ambiguous'
        assert 'cannot tell them apart (dBIC < 6)' in suggestions.headline

    def test_interacting_spheres_are_not_described(self):
        suggestions = make_fitter(
            'sphere@hardsphere',
            radius=60,
            radius_pd=0.1,
            volfraction=0.25,
            scale=0.25,
            background=0.01,
        ).suggest_models()
        assert suggestions.verdict == 'none_describes'
        assert 'residual_structure' in suggestions.best.flags
        assert suggestions.best.model in suggestions.headline

    def test_deterministic(self, asked, result):
        assert asked[0].suggest_models().to_dict() == result.to_dict()

    @pytest.mark.parametrize('kind', ['power law', 'slit'])
    def test_guinier_fallback(self, kind):
        if kind == 'slit':
            data = examples.simulate('sphere', noise=0.02, seed=3, npoints=120, **SPHERE)
            data.dxl = np.full(120, 0.02)
            data.dxw = np.zeros(120)
            fitter = IQuana()
            fitter.set_data(data)
        else:
            fitter = make_fitter('power_law', power=3, scale=1e-6, background=0.05)
        suggestions = fitter.suggest_models()
        assert suggestions.rg_source == 'q-range'
        assert suggestions.rg == pytest.approx(1.3 / 0.005)
        assert suggestions.best is not None

    def test_guinier_follows_the_resolution_setting(self):
        fitter = make_fitter()
        fitter.set_resolution('slit', slit_length=0.02)
        assert fitter.suggest_models(['sphere']).rg_source == 'q-range'

        data = examples.simulate('sphere', noise=0.02, seed=3, npoints=120, **SPHERE)
        data.dxl = np.full(120, 0.02)
        data.dxw = np.zeros(120)
        fitter = IQuana()
        fitter.set_data(data)
        fitter.set_resolution('none')
        assert fitter.suggest_models(['sphere']).rg_source == 'guinier'

    @pytest.mark.parametrize(
        ('model', 'truth'),
        [
            ('power_law', {'power': 3, 'scale': 1e-6, 'background': 0.05}),
            ('sphere', {'radius': 60, 'scale': 0.01, 'background': 0.01}),
        ],
    )
    def test_exact_fit_is_not_rejected(self, model, truth):
        fitter = IQuana()
        fitter.set_data(examples.simulate(model, noise=0, seed=3, npoints=120, **truth))
        fitter.set_resolution('none')
        fitter.set_weighting('none')
        suggestions = fitter.suggest_models()
        assert suggestions.verdict != 'none_describes'
        assert 'residual_structure' not in suggestions.best.flags

    def test_background_can_take_either_sign(self):
        # Over-subtracted data: the true background is -0.003.
        data = examples.simulate('sphere', noise=0.02, seed=3, npoints=120, **SPHERE)
        data.y = data.y - 0.013
        fitter = IQuana()
        fitter.set_data(data)
        fitter.set_resolution('none')
        best = fitter.suggest_models(['sphere']).best
        assert best.parameters['background']['value'] == pytest.approx(-0.003, abs=0.001)
        assert best.parameters['radius']['value'] == pytest.approx(60, rel=0.05)

        # A tail above zero still leaves room below it, and the reverse.
        for shift in (0.0, -0.013):
            data = examples.simulate('sphere', noise=0.02, seed=3, npoints=120, **SPHERE)
            data.y = data.y + shift
            fitter = IQuana()
            fitter.set_data(data)
            background = fitter.suggest_models(['dab']).best.fitter.params['background']
            assert background['min'] < 0 < background['max']
            assert background['vary']


def ranked(*rows):
    """Fitted candidates for ``_judge``, from (model, delta_bic, flags) rows."""
    return [
        ModelSuggestion(model, rank, object(), 1.0, 2.5, delta, delta, 3, list(flags))
        for rank, (model, delta, flags) in enumerate(rows, start=1)
    ]


class TestVerdict:
    def test_three_rivals_are_listed(self):
        verdict, headline = _judge(ranked(('a', 0, ()), ('b', 1, ()), ('c', 2, ()), ('d', 9, ())))
        assert verdict == 'ambiguous'
        assert headline.startswith('a, b and c fit equally well')

    def test_structure_in_the_best_fit_with_a_clean_rival(self):
        rows = (('a', 0, ['residual_structure']), ('b', 2, ()), ('c', 3, ()), ('d', 4, ['x']))
        verdict, headline = _judge(ranked(*rows))
        assert verdict == 'ambiguous'
        assert headline == (
            'a has the lowest BIC but leaves structure in the residuals; '
            'b, c and d fit within dBIC < 6 without it.'
        )
        verdict, headline = _judge(ranked(*rows[:2]))
        assert 'b fits within dBIC < 6 without it.' in headline

    def test_structure_everywhere_close_means_none_describes(self):
        flagged = ['residual_structure']
        verdict, headline = _judge(ranked(('a', 0, flagged), ('b', 2, flagged), ('c', 40, ())))
        assert verdict == 'none_describes'
        assert 'the best one, a, leaves structure' in headline

    def test_close_runner_up_with_structure_is_explained(self):
        verdict, headline = _judge(ranked(('a', 0, ()), ('b', 2.1, ['residual_structure'])))
        assert verdict == 'single'
        assert headline == 'a fits best (next: b, dBIC = 2.1, with structure in the residuals).'

    def test_notes_name_the_model(self):
        rows = (('a', 0, ['chisq_high', 'not_converged']), ('b', 1, ()))
        verdict, headline = _judge(ranked(*rows))
        assert verdict == 'ambiguous'
        assert 'a and b fit equally well' in headline
        assert 'The reduced chi-squared of a, 2.5, is above what the error bars allow' in headline
        assert headline.endswith('The fit of a did not converge, so the ranking may change.')
        assert 'Its' not in headline


class TestFlagsAndFailures:
    def test_failed_candidate_is_listed_last(self, failing_fit):
        failing_fit('sphere')
        suggestions = make_fitter().suggest_models(['sphere', 'ellipsoid', 'dab'])
        assert [c.model for c in suggestions] == ['ellipsoid', 'dab', 'sphere']
        failed = suggestions['sphere']
        assert failed.error == 'RuntimeError: no luck'
        assert failed.rank == 3
        assert failed.fitter is None
        assert failed.parameters == {}
        assert failed.n_free == 0
        assert all(
            math.isnan(value)
            for value in (failed.chisq, failed.reduced_chisq, failed.bic, failed.delta_bic)
        )
        assert suggestions.best.error is None
        assert 'failed: RuntimeError: no luck' in str(suggestions)
        entry = json.loads(json.dumps(suggestions.to_dict(), allow_nan=False))['candidates'][2]
        assert entry['chisq'] is None and entry['parameters'] == {}
        figure = suggestions.plot(top=3, show=False)
        assert len(figure.data) == 3  # the data and the two fitted candidates

    def test_all_failed(self, failing_fit):
        failing_fit()
        suggestions = make_fitter().suggest_models(['sphere', 'dab'])
        assert suggestions.verdict == 'none_fitted'
        assert suggestions.headline == 'No candidate could be fitted.'
        assert suggestions.best is None
        assert [c.model for c in suggestions] == ['sphere', 'dab']
        with pytest.raises(ValueError, match='no candidate could be fitted'):
            suggestions.plot(show=False)

    @pytest.mark.parametrize('chisq', [math.nan, math.inf])
    def test_non_finite_chisq_discards_the_fit(self, monkeypatch, chisq):
        original = IQuana.fit

        def fit(self, *args, **kwargs):
            original(self, *args, **kwargs)
            self.fit_result['chisq'] = chisq

        monkeypatch.setattr(IQuana, 'fit', fit)
        suggestions = make_fitter().suggest_models(['dab'])
        assert suggestions['dab'].error == 'chi-squared is not finite'

    def test_not_converged_is_flagged(self, monkeypatch):
        original = IQuana.fit

        def fit(self, *args, **kwargs):
            original(self, *args, **kwargs)
            self.fit_result['converged'] = False

        monkeypatch.setattr(IQuana, 'fit', fit)
        suggestions = make_fitter().suggest_models(['sphere'])
        assert 'not_converged' in suggestions.best.flags
        assert suggestions.headline.endswith('did not converge, so the ranking may change.')

    def test_converged_start_is_preferred(self, monkeypatch):
        original = IQuana.fit
        starts = []

        def fit(self, *args, **kwargs):
            original(self, *args, **kwargs)
            starts.append(self)
            if len(starts) == 1:  # the first start stops early, with the lower chi-squared
                self.fit_result['converged'] = False
                self.fit_result['chisq'] = 0.0

        monkeypatch.setattr(IQuana, 'fit', fit)
        best = make_fitter().suggest_models(['ellipsoid']).best
        assert len(starts) == 2
        assert best.fitter is starts[1]
        assert 'not_converged' not in best.flags

    def test_chisq_high_ignores_uncertainties_outside_the_fit(self):
        data = examples.simulate(
            'sphere', noise=0.02, seed=3, npoints=120, radius=60, scale=10, background=10
        )
        data.dy[1:] = 0
        fitter = IQuana()
        fitter.set_data(data)
        fitter.set_resolution('none')
        fitter.set_q_range(qmin=float(data.x[1]))
        suggestions = fitter.suggest_models(['sphere', 'dab'])
        assert suggestions.best.reduced_chisq > 10
        assert all('chisq_high' not in c.flags for c in suggestions)
        assert 'error bars' not in suggestions.headline

    def test_chisq_high_needs_real_uncertainties(self):
        fitter = make_fitter()
        fitter.data.dy = fitter.data.dy / 3
        suggestions = fitter.suggest_models(['sphere'])
        assert 'chisq_high' in suggestions.best.flags
        assert 'above what the error bars allow' in suggestions.headline

        fitter.set_weighting('sqrt')
        assert 'chisq_high' not in fitter.suggest_models(['dab']).best.flags

        # Scaled up so that unit weights still leave a large chi-squared.
        data = examples.simulate('sphere', noise=0.02, seed=3, npoints=120, **SPHERE)
        data.y = data.y * 1e3
        data.dy = None
        fitter = IQuana()
        fitter.set_data(data)
        best = fitter.suggest_models(['dab']).best
        assert best.reduced_chisq > 10
        assert 'chisq_high' not in best.flags


class TestResult:
    def test_caller_fitter_is_untouched(self, asked):
        fitter, (data, params), _ = asked
        assert fitter.data is data
        assert fitter.model_name == 'cylinder'
        assert fitter.params == params
        assert fitter.fit_result is None

    def test_candidates_use_the_fitters_settings(self, asked):
        fitter, _, suggestions = asked
        assert suggestions.n_points == fitter._fit_index().sum() < 120
        for candidate in suggestions:
            assert candidate.fitter.get_q_range() == fitter.get_q_range()
            assert candidate.fitter.get_resolution() == fitter.get_resolution()
            assert candidate.fitter.get_weighting() == fitter.get_weighting()
            assert candidate.fitter.fit_result['n_points'] == suggestions.n_points

    def test_mask_reaches_the_candidates(self):
        data = examples.simulate('sphere', noise=0.02, seed=3, npoints=120, **SPHERE)
        data.mask = np.zeros(120, dtype=int)
        data.mask[10:20] = 1
        fitter = IQuana()
        fitter.set_data(data)
        suggestions = fitter.suggest_models(['sphere'])
        assert suggestions.n_points == 110
        assert suggestions.best.fitter.fit_result['n_points'] == 110

    def test_container_protocol(self, result):
        assert len(result) == len(CANDIDATES)
        assert [c.rank for c in result] == list(range(1, 11))
        bics = [c.bic for c in result]
        assert bics == sorted(bics)
        assert result.best is result[0]
        assert result[-1] is result.candidates[-1]
        assert result['dab'].model == 'dab'
        with pytest.raises(KeyError):
            result['cube']

    def test_to_dict_is_json_ready(self, result):
        payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        assert payload['verdict'] == result.verdict
        assert payload['rg_source'] == 'guinier'
        for entry, candidate in zip(payload['candidates'], result, strict=True):
            assert 'fitter' not in entry
            assert set(entry['parameters']) == set(candidate.parameters)
            assert len(entry['parameters']) == candidate.n_free

    def test_plot(self, result):
        figure = result.plot(top=2, show=False)
        assert [trace.name.split(' (')[0] for trace in figure.data] == [
            'Experimental Data',
            result[0].model,
            result[1].model,
        ]
        assert 'None' not in figure.layout.title.text
        for top in (0, -1):
            with pytest.raises(ValueError, match='top must be at least 1'):
                result.plot(top=top, show=False)

    def test_result_is_a_record_of_the_ranking(self):
        suggestions = make_fitter().suggest_models(['sphere', 'ellipsoid'])
        before = suggestions.to_dict()
        curves = [np.array(trace.y) for trace in suggestions.plot(show=False).data]

        fitter = suggestions['sphere'].fitter
        fitter.set_param('radius', value=30, vary=False)
        fitter.fit(engine='lmfit')
        suggestions['sphere'].parameters.clear()

        assert fitter.fit_result['n_free'] == 3
        assert suggestions.to_dict() == before
        assert len(suggestions['sphere'].parameters) == suggestions['sphere'].n_free == 4
        after = [np.array(trace.y) for trace in suggestions.plot(show=False).data]
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(curves, after, strict=True))

    def test_summary_text(self, result):
        text = result.format_summary()
        assert str(result) == text
        assert text.isascii()
        lines = text.splitlines()
        assert lines[0] == result.headline
        assert lines[1].startswith('Starting Rg ')
        assert lines[1].endswith(f'(guinier), {result.n_points} points')
        assert lines[2].split() == ['rank', 'model', 'chi2r', 'dBIC', 'free', 'flags']
        assert [line.split()[1] for line in lines[3:-1]] == [c.model for c in result]
        assert lines[-1].endswith('a model outside the list can fit better.')

    def test_logging(self, capsys):
        fitter = make_fitter()
        capsys.readouterr()
        previous = logger.level
        try:
            suggestions = fitter.suggest_models(['sphere', 'dab'])
            assert capsys.readouterr().out == f'{suggestions}\n'
            iquana.set_verbosity('quiet')
            fitter.suggest_models(['sphere', 'dab'])
            assert capsys.readouterr().out == ''
        finally:
            logger.setLevel(previous)
