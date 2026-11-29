"""Tests for iquana.sld_calc: the SLD calculator and contrast helper.

Oracles are reference values computed with periodictable 2.0.2 (natural
abundances), listed in MD/SLD_CALCULATOR_DESIGN.md, not the implementation's
own formulas.
"""

import itertools
import json
import warnings

import numpy as np
import periodictable as pt
import pytest

from iquana import (
    IQuana,
    SldError,
    contrast,
    contrast_match,
    examples,
    modelfree,
    sld,
    sld_info,
    solvent_sld,
)

S_H2O = -0.5599535970812743
S_D2O = 6.363093206402001
S_SDS = 0.336110162153701
S_QUARTZ = 4.1855187791662125


@pytest.fixture(autouse=True)
def quiet():
    """The lookups warn by design; tests that check a warning read the record."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


# ---------------------------------------------------------------------------
# 1. Reference values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'material,kwargs,expected',
    [
        ('H2O', {}, S_H2O),
        ('D2O', {}, S_D2O),
        ('C12H25SO4Na', {'density': 1.01}, S_SDS),
        ('SiO2', {'density': 2.65}, S_QUARTZ),
        ('SiO2', {'density': 2.2}, 3.474770307232328),
        ('Si', {}, 2.0737423003838087),
        ('Ni', {}, 9.407764749850172),
        ('Gd', {}, 1.65799450979881),
        ('Gd', {'wavelength': 6.0}, 0.33001643403070285),
        ('Gd2O3', {'density': 7.41}, 3.4924122353678957),
    ],
)
def test_reference_values(material, kwargs, expected):
    assert sld(material, **kwargs) == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# 2. Density policy and the conflict matrix
# ---------------------------------------------------------------------------


def test_missing_density_names_the_polymorphs():
    with pytest.raises(SldError, match='2.65'):
        sld('SiO2')


def test_at_syntax_equals_keyword():
    assert sld('SiO2@2.65') == sld('SiO2', density=2.65)


BASE = 'C12H25SO4Na'
DENSITY_INPUTS = [
    ('density', BASE, {'density': 1.01}),
    ('natural_density', 'C12D25SO4Na', {'natural_density': 1.01}),
    ('molecular_volume', BASE, {'molecular_volume': 474.0}),
    ('@ suffix', 'C12H25SO4Na@1.01', {}),
    ('@n suffix', 'C12D25SO4Na@1.01n', {}),
    ('% mixture', '30%vol D2O@1.1056 // H2O@0.9982', {}),
    ('Formula density', pt.formula('C12H25SO4Na@1.01'), {}),
]
# Two string/Formula variants cannot coexist in one call; every expressible
# pair is checked.
CONFLICT_PAIRS = [
    (a, b) for a, b in itertools.combinations(DENSITY_INPUTS, 2) if a[1] == BASE or b[1] == BASE
]


@pytest.mark.parametrize('a,b', CONFLICT_PAIRS, ids=lambda x: x[0])
def test_density_conflict_matrix(a, b):
    material = a[1] if a[1] != BASE else b[1]
    kwargs = {**a[2], **b[2]}
    with pytest.raises(SldError, match='Two density inputs'):
        sld(material, **kwargs)


@pytest.mark.parametrize('bad', [0, -1, float('nan'), float('inf'), True])
def test_bad_density_values(bad):
    with pytest.raises((SldError, TypeError)):
        sld('SiO2', density=bad)


def test_density_kg_per_m3_hint():
    with pytest.raises(SldError, match='kg/m3'):
        sld('SiO2', density=1010)


def test_element_density_warning_and_source():
    info = sld_info('C')
    assert 'element_density' in info.warning_codes
    assert info.density_source == 'periodictable element (standard state)'
    assert info.density == pytest.approx(2.2)


# ---------------------------------------------------------------------------
# 3. Deuteration
# ---------------------------------------------------------------------------


def test_natural_density_keyword_and_suffix_agree():
    expected = 5.8246840526289745
    assert sld('C12D25SO4Na', natural_density=1.01) == pytest.approx(expected, rel=1e-6)
    assert sld('C12D25SO4Na@1.01n') == pytest.approx(expected, rel=1e-6)
    info = sld_info('C12D25SO4Na', natural_density=1.01)
    assert info.density == pytest.approx(1.0980930244862044, rel=1e-6)
    assert info.density_source == 'natural density (isotope-scaled)'
    assert info.natural_density == pytest.approx(1.01)


def test_formula_with_natural_density_provenance():
    formula = pt.formula('C12D25SO4Na', natural_density=1.01)
    info = sld_info(formula)
    assert info.density_source == 'natural density (isotope-scaled)'
    assert info.sld == pytest.approx(5.8246840526289745, rel=1e-6)


def test_naive_deuterated_density_is_off_by_nine_percent():
    assert sld('C12D25SO4Na', density=1.01) == pytest.approx(5.357406669537743, rel=1e-6)


def test_deuterium_note_only_for_plain_density():
    assert sld_info('C12D25SO4Na', density=1.01).notes
    assert not sld_info('C12D25SO4Na', natural_density=1.01).notes
    assert not sld_info('C12H25SO4Na', density=1.01).notes


# ---------------------------------------------------------------------------
# 4. Molecular volume
# ---------------------------------------------------------------------------


def test_molecular_volume_reproduces_density_path():
    assert sld('C12H25SO4Na', molecular_volume=474.121) == pytest.approx(S_SDS, rel=1e-6)
    info = sld_info('C12H25SO4Na', density=1.01)
    assert info.molecular_volume == pytest.approx(474.12133860780796, rel=1e-6)
    assert info.scattering_length == pytest.approx(15.9357, rel=1e-5)
    assert info.density_source == 'given'
    assert sld_info('C12H25SO4Na', molecular_volume=474.121).density_source == 'molecular volume'


# ---------------------------------------------------------------------------
# 5. Formula errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('bad', ['Xx2', 'h2o', 'water', 'D2O@', 'D2O@0', '', '   ', 'D2O@nan'])
def test_bad_formulas_raise(bad):
    with pytest.raises(SldError):
        sld(bad)


def test_whitespace_is_stripped():
    assert sld(' D2O ') == pytest.approx(S_D2O, rel=1e-6)


def test_lookup_rejects_numbers_and_records():
    with pytest.raises(TypeError):
        sld(6.36)
    with pytest.raises(TypeError):
        sld(sld_info('D2O'))


def test_molar_groups_and_isotopes_parse():
    assert sld('CaCO3+6H2O', density=2.0) != sld('CaCO3', density=2.0)
    assert sld('H2O') != sld('D2O')


# ---------------------------------------------------------------------------
# 6. Mixtures
# ---------------------------------------------------------------------------


def test_percent_mixture_strings_match_solvent_sld():
    assert sld('30%vol D2O@1.1056 // H2O@0.9982') == pytest.approx(solvent_sld(0.30), abs=1e-12)
    assert sld('30%wt D2O@1.1056 // H2O@0.9982') == pytest.approx(
        solvent_sld(0.30, basis='weight'), abs=1e-12
    )
    assert sld_info('30%vol D2O@1.1056 // H2O@0.9982').density_source == 'periodictable mixture'


def test_mixture_without_densities_points_to_solvent_sld():
    with pytest.raises(SldError, match='solvent_sld'):
        sld('30%vol D2O // H2O')


# ---------------------------------------------------------------------------
# 7. Solvent table by composition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('spelling', ['D2O', 'OD2', 'H[2]2O'])
def test_solvent_table_matches_composition(spelling):
    info = sld_info(spelling)
    assert info.sld == pytest.approx(S_D2O, rel=1e-6)
    assert info.formula_hill == 'D2O'
    assert info.density_source == 'IQuana solvent table (20 C)'


# ---------------------------------------------------------------------------
# 8. Elements: gases, missing densities, isotopes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('gas', ['N', 'O', 'H', 'He'])
def test_gas_elements_raise(gas):
    with pytest.raises(SldError, match='gas'):
        sld(gas)


def test_densityless_element_raises():
    with pytest.raises(SldError, match='density'):
        sld('At')


def test_isotope_scaled_element_source():
    info = sld_info('Ni[58]')
    assert info.density_source == 'periodictable element, isotope-scaled'
    assert info.density == pytest.approx(8.787025658990618, rel=1e-6)


def test_element_count_follows_element_rule():
    assert 'element_density' in sld_info('Si2').warning_codes


# ---------------------------------------------------------------------------
# 9. Wavelength
# ---------------------------------------------------------------------------


def test_gd_default_warns_and_records():
    info = sld_info('Gd')
    assert 'energy_dependent' in info.warning_codes
    assert info.wavelength == 1.798
    assert info.energy_dependent
    assert not sld_info('SiO2', density=2.65).energy_dependent


def test_gd_wavelength_value_and_plain_float():
    value = sld('Gd', wavelength=6.0)
    assert value == pytest.approx(0.33001643403070285, rel=1e-6)
    assert type(value) is float


def test_gd2o3_match_point_moves_with_wavelength():
    default = contrast_match('Gd2O3', density=7.41)
    at6 = contrast_match('Gd2O3', density=7.41, wavelength=6.0)
    assert default.d2o_fraction == pytest.approx(0.585, abs=5e-4)
    assert at6.d2o_fraction == pytest.approx(0.429, abs=5e-4)
    assert at6.wavelength == 6.0


# ---------------------------------------------------------------------------
# 10. Solvent: endpoints, bases, arrays, overrides
# ---------------------------------------------------------------------------


def test_solvent_endpoints_exact():
    assert solvent_sld(0.0) == S_H2O
    assert solvent_sld(1.0) == S_D2O
    assert solvent_sld(0.0, basis='weight') == S_H2O
    assert solvent_sld(1.0, basis='weight') == S_D2O


def test_solvent_reference_mixtures():
    assert solvent_sld(0.30) == pytest.approx(1.5169604439637083, rel=1e-6)
    assert solvent_sld(0.30, basis='weight') == pytest.approx(1.3714924851739398, rel=1e-6)


def test_solvent_volume_basis_is_linear():
    x = np.linspace(0.05, 0.95, 19)
    assert solvent_sld(x) == pytest.approx((1 - x) * S_H2O + x * S_D2O, abs=1e-12)


def test_solvent_closed_forms_match_periodictable_mixtures():
    for x in np.linspace(0.05, 0.95, 10):
        mv = pt.mix_by_volume('H2O@0.9982', 1 - x, 'D2O@1.1056', x)
        mw = pt.mix_by_weight('H2O@0.9982', 1 - x, 'D2O@1.1056', x)
        assert solvent_sld(x) == pytest.approx(mv.neutron_sld()[0], abs=1e-12)
        assert solvent_sld(x, basis='weight') == pytest.approx(mw.neutron_sld()[0], abs=1e-12)


def test_solvent_arrays_preserve_shape():
    assert solvent_sld([0.0, 0.5, 1.0]).shape == (3,)
    assert solvent_sld([[0.0, 0.5], [0.5, 1.0]]).shape == (2, 2)
    zero_d = solvent_sld(np.array(0.3))
    assert type(zero_d) is float
    assert zero_d == pytest.approx(solvent_sld(0.3))


@pytest.mark.parametrize('bad', [np.array([0.0, 1j]), np.array(['a'], dtype=object), True])
def test_solvent_bad_dtypes(bad):
    with pytest.raises(TypeError):
        solvent_sld(bad)


def test_solvent_bad_element_names_index():
    with pytest.raises(SldError, match=r'index \(1,\)'):
        solvent_sld([0.0, float('nan')])
    with pytest.raises(SldError, match='0.30 for 30%'):
        solvent_sld([0.0, 1.5])


def test_solvent_overrides_recorded_and_validated():
    m = contrast_match('SiO2', density=2.65, h2o_density=0.99705, d2o_density=1.1044)
    assert m.h2o_density == 0.99705
    assert m.d2o_density == 1.1044
    assert m.solvent_range[1] == pytest.approx(6.356186810012999, rel=1e-6)
    with pytest.raises(TypeError):
        solvent_sld(0.3, h2o_density=True)
    with pytest.raises(SldError, match='kg/m3'):
        solvent_sld(0.3, d2o_density=1010)


@pytest.mark.parametrize('bad', [1.5, -0.1, float('nan')])
def test_solvent_bad_fraction(bad):
    with pytest.raises(SldError):
        solvent_sld(bad)


def test_solvent_bad_basis():
    with pytest.raises(SldError, match='basis'):
        solvent_sld(0.3, basis='molar')


# ---------------------------------------------------------------------------
# 11. Match point
# ---------------------------------------------------------------------------


def test_match_reference_values():
    assert contrast_match('C12H25SO4Na', density=1.01).d2o_fraction == pytest.approx(
        0.12943199499736563, rel=1e-6
    )
    assert contrast_match(
        'C12H25SO4Na', density=1.01, basis='weight'
    ).d2o_fraction == pytest.approx(0.1413890651204755, rel=1e-6)
    assert contrast_match('SiO2', density=2.65).d2o_fraction == pytest.approx(
        0.6854601031817148, rel=1e-6
    )


@pytest.mark.parametrize('basis', ['volume', 'weight'])
@pytest.mark.parametrize(
    'material', ['C12H25SO4Na@1.01', 'SiO2@2.65', 'D2O', 'H2O', 'C12D25SO4Na@1.01n']
)
def test_match_round_trip(material, basis):
    m = contrast_match(material, basis=basis)
    assert solvent_sld(m.d2o_fraction, basis=basis) == pytest.approx(sld(material), abs=1e-12)


@pytest.mark.parametrize('basis', ['volume', 'weight'])
def test_pure_solvent_endpoints_no_warning(basis):
    for material, expected in [('D2O', 1.0), ('H2O', 0.0)]:
        m = contrast_match(material, basis=basis)
        assert m.d2o_fraction == expected
        assert not m.warnings


@pytest.mark.parametrize('basis', ['volume', 'weight'])
def test_bare_water_target_inherits_overrides(basis):
    m = contrast_match('D2O', d2o_density=1.1044, basis=basis)
    assert m.d2o_fraction == 1.0
    assert not m.warnings
    m = contrast_match('H2O', h2o_density=0.99705, basis=basis)
    assert m.d2o_fraction == 0.0
    assert not m.warnings


def test_explicit_target_density_wins_over_override():
    m = contrast_match('D2O', density=1.1056, d2o_density=1.1044)
    assert 'out_of_range' in m.warning_codes


def test_tolerance_boundaries():
    assert contrast_match(S_D2O + 1e-13).d2o_fraction == 1.0
    assert not contrast_match(S_D2O + 1e-13).warnings
    assert contrast_match(S_H2O - 1e-13).d2o_fraction == 0.0
    assert 'out_of_range' in contrast_match(S_D2O + 1e-9).warning_codes
    assert 'out_of_range' in contrast_match(S_H2O - 1e-9).warning_codes


def test_out_of_range_volume_returns_extrapolation():
    m = contrast_match('Ni')
    assert m.d2o_fraction == pytest.approx(1.4397878029535012, rel=1e-6)
    assert 'out_of_range' in m.warning_codes


@pytest.mark.parametrize('target', ['Ni', -100.0])
def test_out_of_range_weight_is_nan_with_volume_message(target):
    m = contrast_match(target, basis='weight')
    assert np.isnan(m.d2o_fraction)
    message = dict(m.warnings)['out_of_range']
    assert 'Volume-basis extrapolation' in message
    side = 'above pure D2O' if target == 'Ni' else 'below pure H2O'
    assert side in message


def test_match_density_keywords_with_scalar_raise():
    with pytest.raises(SldError):
        contrast_match(4.2, density=2.0)


def test_contrast_at_bounds_and_no_reemission():
    m = contrast_match('C12H25SO4Na', density=1.01)
    assert m.contrast_at(1.0).delta == pytest.approx(S_SDS - S_D2O, abs=1e-12)
    with pytest.raises(SldError):
        m.contrast_at(1.5)
    noisy = contrast_match('C')  # element_density + out_of_range at creation
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        noisy.contrast_at(0.5)
    assert not caught


def test_match_keeps_material_provenance():
    m = contrast_match('SiO2', density=2.65)
    assert m.material is not None
    assert m.material.density_source == 'given'
    assert m.material.formula_hill == 'O2Si'
    assert 'given' in m.format_summary()
    assert contrast_match(4.2).material is None


# ---------------------------------------------------------------------------
# 12. Contrast
# ---------------------------------------------------------------------------


def test_contrast_reference_value():
    c = contrast('SiO2@2.65', 'D2O')
    assert c.delta == pytest.approx(S_QUARTZ - S_D2O, abs=1e-12)
    assert c.delta_squared == pytest.approx(c.delta**2)


def test_contrast_accepts_all_material_kinds():
    info = sld_info('C12H25SO4Na', density=1.01)
    formula = pt.formula('C12H25SO4Na@1.01')
    expected = S_SDS - S_D2O
    assert contrast(info, 'D2O').delta == pytest.approx(expected, abs=1e-12)
    assert contrast(formula, 'D2O').delta == pytest.approx(expected, abs=1e-12)
    assert contrast(S_SDS, S_D2O).delta == pytest.approx(expected, abs=1e-12)
    assert contrast(np.float64(S_SDS), 'D2O').delta == pytest.approx(expected, abs=1e-12)


def test_contrast_carries_lookup_warnings():
    assert 'element_density' in contrast('C', 'D2O').warning_codes


def test_contrast_zero_and_sign():
    c = contrast('D2O', 'D2O')
    assert c.delta == 0.0
    assert c.delta_squared == 0.0
    assert contrast('D2O', 'H2O').delta_squared > 0
    assert contrast('H2O', 'D2O').delta_squared > 0


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), True, 1j])
def test_contrast_bad_scalars(bad):
    with pytest.raises((SldError, TypeError)):
        contrast(bad, 'H2O')


def test_units_warning_spares_null_materials():
    assert 'units' in contrast(6.36e-6, 'H2O').warning_codes
    assert 'units' in contrast(200.0, 'H2O').warning_codes
    assert 'units' not in contrast(-0.0002, 'H2O').warning_codes  # TiZr null alloy
    assert 'units' not in contrast(0.0008, 'H2O').warning_codes  # null water
    assert 'units' not in contrast(0.0, 'H2O').warning_codes


# ---------------------------------------------------------------------------
# 13. One wavelength per contrast
# ---------------------------------------------------------------------------


def test_conflicting_records_raise():
    a = sld_info('Gd', wavelength=6.0)
    b = sld_info('Gd', wavelength=0.5)
    with pytest.raises(SldError, match='wavelength'):
        contrast(a, b)


def test_non_resonant_record_never_conflicts():
    a = sld_info('Gd', wavelength=6.0)
    c = contrast(a, 'SiO2@2.65')
    assert c.delta == pytest.approx(0.33001643403070285 - S_QUARTZ, rel=1e-6)


def test_explicit_wavelength_resolves_both_sides():
    c = contrast('Gd', 'Gd2O3@7.41', wavelength=6.0)
    assert c.sld_a == pytest.approx(0.33001643403070285, rel=1e-6)
    assert c.sld_b == pytest.approx(2.4118661747761134, rel=1e-6)


def test_explicit_wavelength_conflicting_with_record_raises():
    a = sld_info('Gd', wavelength=6.0)
    with pytest.raises(SldError, match='wavelength'):
        contrast(a, 'D2O', wavelength=0.5)
    with pytest.raises(SldError, match='wavelength'):
        contrast_match(a, wavelength=0.5)


# ---------------------------------------------------------------------------
# 14. Absorption
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('material', ['B', 'Gd'])
def test_strong_absorption_warns(material):
    assert 'strong_absorption' in sld_info(material).warning_codes


@pytest.mark.parametrize('material', ['Ti0.68Zr0.32@5.2', '8.1%vol D2O@1.1056 // H2O@0.9982', 'Ni'])
def test_weak_absorption_silent(material):
    assert 'strong_absorption' not in sld_info(material).warning_codes


# ---------------------------------------------------------------------------
# 15. Warning provenance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'call',
    [
        lambda: sld('C'),
        lambda: sld_info('C'),
        lambda: contrast('C', 'D2O'),
        lambda: contrast_match('C'),
    ],
    ids=['sld', 'sld_info', 'contrast', 'contrast_match'],
)
def test_warnings_point_at_the_caller(call):
    with pytest.warns(UserWarning) as caught:
        call()
    assert caught
    assert all(w.filename == __file__ for w in caught)


def test_solvent_sld_is_silent():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        solvent_sld(0.3)
        solvent_sld(np.linspace(0, 1, 5), basis='weight')
    assert not caught


# ---------------------------------------------------------------------------
# 16. Integration
# ---------------------------------------------------------------------------


def test_contrast_feeds_the_invariant():
    data = examples.simulate(
        'sphere',
        radius=50,
        sld=4.0,
        sld_solvent=1.0,
        scale=0.01,
        background=0.001,
        qmin=0.002,
        qmax=0.6,
        npoints=200,
        noise=0.01,
        seed=1,
    )
    c = contrast('SiO2@2.65', 'D2O')
    inv = modelfree.invariant(data, delta_sld=c.delta)
    assert np.isfinite(inv.qstar)


def test_sld_feeds_set_param():
    fitter = IQuana()
    fitter.set_model('sphere')
    fitter.set_param('sld_solvent', value=sld('D2O'))
    value = fitter.params['sld_solvent']['value']
    assert type(value) is float
    assert value == pytest.approx(S_D2O, rel=1e-6)


# ---------------------------------------------------------------------------
# 17. Serialisation
# ---------------------------------------------------------------------------


def test_to_dict_is_json_serializable():
    info = sld_info('C12H25SO4Na', density=1.01)
    c = contrast('SiO2@2.65', 'D2O')
    m = contrast_match('C12H25SO4Na', density=1.01)
    for result in (info, c, m):
        payload = result.to_dict()
        json.dumps(payload, allow_nan=False)
    assert m.to_dict()['material']['density_source'] == 'given'
    assert c.to_dict()['delta'] == pytest.approx(c.delta)


def test_nan_fraction_serializes_as_null():
    m = contrast_match('Ni', basis='weight')
    payload = json.loads(json.dumps(m.to_dict(), allow_nan=False))
    assert payload['d2o_fraction'] is None


# ---------------------------------------------------------------------------
# 18. Plots
# ---------------------------------------------------------------------------


def test_match_plots_in_and_out_of_range():
    from iquana.plotting import plot_contrast_match

    for material in ('C12H25SO4Na@1.01', 'Ni'):
        m = contrast_match(material, basis='weight' if material == 'Ni' else 'volume')
        fig = plot_contrast_match(m, show=False)
        assert fig.data
