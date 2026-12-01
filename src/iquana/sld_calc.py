"""SLD calculator and contrast helper (roadmap item 3.5).

Neutron scattering length densities from ``periodictable``, in IQuana's
units of 10⁻⁶ Å⁻² (pass 6.36 for D₂O, not 6.36e-6). The density policy
refuses to guess: compounds need a density, deuterated materials take the
hydrogenous density as ``natural_density``, and the resonant absorbers
Cd, Sm, Eu and Gd need a ``wavelength``.
"""

import math
import numbers
import re
import warnings
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

import numpy as np

from .report import json_safe

H2O_DENSITY = 0.9982
D2O_DENSITY = 1.1056
DEFAULT_WAVELENGTH = 1.798

_GAS_ELEMENTS = frozenset(('H', 'D', 'T', 'He', 'N', 'O', 'F', 'Ne', 'Cl', 'Ar', 'Kr', 'Xe', 'Rn'))
_DENSITY_LIMIT = 30.0
_ABSORPTION_LIMIT = 0.01
_RANGE_TOL = 1e-12
_BASIS = ('volume', 'weight')


class SldError(ValueError):
    """The material or the arguments cannot give a meaningful SLD."""


def _pt():
    import periodictable

    return periodictable


def _emit(warning_list: list[tuple[str, str]]) -> None:
    """Emit at the caller of the public function that calls this directly."""
    for code, message in warning_list:
        warnings.warn(f'{message} [{code}]', UserWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'{name} must be a real number, got {type(value).__name__}.')
    v = float(value)
    if not math.isfinite(v):
        raise SldError(f'{name} must be finite, got {value}.')
    return v


def _positive(value: Any, name: str) -> float:
    v = _real(value, name)
    if v <= 0:
        raise SldError(f'{name} must be positive, got {v:g}.')
    return v


def _density(value: Any, name: str) -> float:
    v = _positive(value, name)
    if v > _DENSITY_LIMIT:
        raise SldError(
            f'{name} = {v:g} g/cm3 is implausible (the densest element, Os, is 22.6); '
            'looks like kg/m3: pass 1.01 for 1010 kg/m3.'
        )
    return v


def _basis(value: str) -> str:
    if value not in _BASIS:
        raise SldError(f"basis must be 'volume' or 'weight', got {value!r}.")
    return value


def _fraction(value: Any) -> float | np.ndarray:
    """A D2O fraction: real scalar or real array-like, in [0, 1], shape preserved."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        v = _real(value, 'd2o_fraction')
        if not 0.0 <= v <= 1.0:
            raise SldError(f'd2o_fraction must be in [0, 1], got {v:g}; pass 0.30 for 30%.')
        return v
    arr = np.asarray(value)
    if arr.dtype.kind not in 'iuf':
        raise TypeError(
            f'd2o_fraction must be real numbers, got dtype {arr.dtype} (bool is not a fraction).'
        )
    arr = arr.astype(float)
    bad = np.argwhere(~np.isfinite(arr) | (arr < 0.0) | (arr > 1.0))
    if bad.size:
        index = tuple(int(i) for i in bad[0])
        raise SldError(
            f'd2o_fraction at index {index} is {arr[index]:g}; every element must be '
            'finite and in [0, 1] (pass 0.30 for 30%).'
        )
    return float(arr) if arr.ndim == 0 else arr


def _units_check(value: float) -> list[tuple[str, str]]:
    if 0 < abs(value) < 1e-4 or abs(value) > 100:
        return [
            (
                'units',
                f'SLD {value:g} is far outside the 0.01 to 15 range of real materials; '
                'IQuana SLDs are in 1e-6 1/Ang^2: pass 6.36, not 6.36e-6.',
            )
        ]
    return []


# ---------------------------------------------------------------------------
# The lookup
# ---------------------------------------------------------------------------


def _parse(text: str):
    pt = _pt()
    if re.search(r'@\s*n?\s*$', text):
        raise SldError(f"Empty density after '@' in '{text}'; write e.g. 'D2O@1.1056'.")
    try:
        return pt.formula(text)
    except Exception as e:
        hint = (
            'For H2O/D2O mixtures use solvent_sld(), or give each component a density '
            "('30%vol D2O@1.1056 // H2O@0.9982')."
            if 'density' in str(e).lower()
            else "Formulas are case-sensitive ('H2O', not 'h2o'); give a formula, "
            "not a common name ('water')."
        )
        raise SldError(f"Cannot parse formula '{text}': {e}. {hint}") from e


def _lookup(
    material: Any,
    density: float | None = None,
    natural_density: float | None = None,
    molecular_volume: float | None = None,
    wavelength: float | None = None,
    water_densities: tuple[float, float] = (H2O_DENSITY, D2O_DENSITY),
) -> 'SldInfo':
    """Resolve a formula to an SldInfo. Never warns; the public caller emits."""
    pt = _pt()
    if isinstance(material, str):
        text = material.strip()
        if not text:
            raise SldError("Empty formula; give e.g. 'D2O' or 'SiO2@2.65'.")
        f = _parse(text)
        formula_object_isotopes = False
        is_mixture = '%' in text
        string_density = is_mixture or '@' in text
        natural_suffix = bool(re.search(r'@\s*[\d.]+\s*n\s*$', text))
    elif isinstance(material, pt.formulas.Formula):
        text = str(material)
        f = pt.formula(material)
        is_mixture = False
        natural_suffix = False
        # str() drops the density, so a fresh parse tells explicit from automatic.
        fresh = pt.formula(text)
        string_density = f.density is not None and f.density != fresh.density
        # A Formula keeps only the final density, so for a deuterated formula
        # '@1.01' and '@1.01n' are indistinguishable here (natural_density is
        # derived from density, not stored); the provenance says so.
        formula_object_isotopes = string_density and any(
            a.symbol == 'D' or isinstance(a, pt.core.Isotope) for a in f.atoms
        )
    else:
        raise TypeError(
            f'material must be a formula string or periodictable.Formula, '
            f'got {type(material).__name__}.'
        )

    if density is not None:
        density = _density(density, 'density')
    if natural_density is not None:
        natural_density = _density(natural_density, 'natural_density')
    if molecular_volume is not None:
        molecular_volume = _positive(molecular_volume, 'molecular_volume')
    if wavelength is not None:
        wavelength = _positive(wavelength, 'wavelength')

    n_inputs = sum(x is not None for x in (density, natural_density, molecular_volume)) + int(
        string_density
    )
    if n_inputs > 1:
        raise SldError(
            'Two density inputs: give exactly one of density=, natural_density=, '
            "molecular_volume=, an '@...' suffix or a '%' mixture."
        )

    hill = str(f.hill)
    notes: list[str] = []
    warn: list[tuple[str, str]] = []
    if density is not None:
        f.density = density
        source = 'given'
    elif natural_density is not None:
        f.natural_density = natural_density
        source = 'natural density (isotope-scaled)'
    elif molecular_volume is not None:
        f.density = f.mass / (molecular_volume * _pt().constants.avogadro_number * 1e-24)
        source = 'molecular volume'
    elif string_density:
        if is_mixture:
            if f.density is None:
                raise SldError(
                    f"No density for the mixture '{text}'. For H2O/D2O mixtures use "
                    'solvent_sld(), or give each component a density '
                    "('30%wt D2O@1.1056 // H2O@0.9982')."
                )
            source = 'periodictable mixture'
            notes.append('Mass is per formula unit of the normalised blend.')
        elif natural_suffix:
            source = 'natural density (isotope-scaled)'
        elif formula_object_isotopes:
            source = 'periodictable.Formula density (plain or natural not recorded)'
        else:
            source = 'formula @ syntax'
    elif hill in ('H2O', 'D2O'):
        f.density = water_densities[0] if hill == 'H2O' else water_densities[1]
        default = H2O_DENSITY if hill == 'H2O' else D2O_DENSITY
        source = (
            'IQuana solvent table (20 C)' if f.density == default else 'solvent density override'
        )
    elif len(f.atoms) == 1:
        atom = next(iter(f.atoms))
        element = getattr(atom, 'element', atom)
        if element.symbol in _GAS_ELEMENTS:
            raise SldError(
                f"'{element.symbol}' is a gas at room temperature; periodictable's "
                'density is a cryogenic liquid. Pass density= for the phase you mean.'
            )
        if f.density is None:
            raise SldError(f"No density for element '{element.symbol}'; pass density= in g/cm3.")
        source = (
            'periodictable element, isotope-scaled'
            if isinstance(atom, pt.core.Isotope)
            else 'periodictable element (standard state)'
        )
        warn.append(
            (
                'element_density',
                f"Density {f.density:g} g/cm3 is periodictable's standard state for "
                f"'{element.symbol}'; pass density= for a different phase.",
            )
        )
    else:
        raise SldError(
            f"No density for '{text}'. Pass density= in g/cm3 or write it in the formula "
            "(e.g. 'SiO2@2.65'). Compounds have no default density: the polymorph matters "
            '(quartz SiO2 is 2.65, amorphous silica 2.2).'
        )

    if f.density is None or not 0 < f.density <= _DENSITY_LIMIT:
        raise SldError(
            f'Density {f.density} for {text!r} must be positive and at most '
            f'{_DENSITY_LIMIT:g} g/cm3; looks like kg/m3: pass 1.01 for 1010 kg/m3.'
        )

    no_data = sorted({getattr(a, 'element', a).symbol for a in f.atoms if not a.neutron.has_sld()})
    if no_data:
        raise SldError(
            f'periodictable has no neutron scattering data for {", ".join(no_data)}; '
            f"cannot compute an SLD for '{text}'."
        )

    energy_dependent = any(atom.neutron.is_energy_dependent for atom in f.atoms)
    effective_wavelength = wavelength if wavelength is not None else DEFAULT_WAVELENGTH
    if energy_dependent and wavelength is None:
        names = ', '.join(
            sorted(
                {getattr(a, 'element', a).symbol for a in f.atoms if a.neutron.is_energy_dependent}
            )
        )
        warn.append(
            (
                'energy_dependent',
                f'{names} has a wavelength-dependent SLD; {DEFAULT_WAVELENGTH} Ang was '
                'used. Pass wavelength= for your instrument setting.',
            )
        )

    real, imag, inc = (float(v) for v in f.neutron_sld(wavelength=effective_wavelength))
    if abs(imag) >= _ABSORPTION_LIMIT:
        warn.append(
            (
                'strong_absorption',
                f'Imaginary SLD {imag:.4g} (1e-6 1/Ang^2) is large: the sample is '
                'strongly absorbing, and the real SLD alone is not the whole story.',
            )
        )
    if source in ('given', 'formula @ syntax') and any(a.symbol == 'D' for a in f.atoms):
        warn.append(
            (
                'deuterated_density',
                'Formula contains D and a plain density was given; for a deuterated '
                'material the hydrogenous density is usually meant: pass natural_density= '
                '(or @...n) to scale it by the isotope mass.',
            )
        )

    volume = f.mass / (f.density * pt.constants.avogadro_number * 1e-24)
    return SldInfo(
        formula=text,
        formula_hill=hill,
        density=float(f.density),
        density_source=source,
        natural_density=(
            getattr(f, 'natural_density', None)
            if source == 'natural density (isotope-scaled)'
            else None
        ),
        mass=float(f.mass),
        molecular_volume=volume,
        scattering_length=real * volume / 10.0,
        sld=real,
        sld_imag=imag,
        sld_inc=inc,
        energy_dependent=energy_dependent,
        wavelength=effective_wavelength,
        warnings=warn,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------


def _num(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, np.ndarray):
        return f'array of {value.size}'
    return f'{float(value):.6g}'


def _table(title: str, rows: list[tuple[str, str]], warn: list[tuple[str, str]]) -> str:
    width = max(len(label) for label, _ in rows)
    lines = [title, '-' * len(title)]
    lines.extend(f'{label:<{width}}  {value}' for label, value in rows)
    lines.extend(f'WARNING [{code}]: {message}' for code, message in warn)
    return '\n'.join(lines)


def _warnings_json(warn: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{'code': c, 'message': m} for c, m in warn]


@dataclass(kw_only=True)
class SldInfo:
    """One SLD lookup: the number, its density provenance and every warning."""

    title: ClassVar[str] = 'SLD lookup'

    formula: str
    formula_hill: str
    density: float
    density_source: str
    natural_density: float | None
    mass: float
    molecular_volume: float
    scattering_length: float
    sld: float
    sld_imag: float
    sld_inc: float
    energy_dependent: bool
    wavelength: float
    warnings: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def warning_codes(self) -> list[str]:
        return [code for code, _ in self.warnings]

    def format_summary(self) -> str:
        rows = [
            ('Formula', f'{self.formula} (Hill: {self.formula_hill})'),
            ('Density (g/cm3)', f'{self.density:.6g}  [{self.density_source}]'),
        ]
        if self.natural_density is not None:
            rows.append(('Natural density (g/cm3)', f'{self.natural_density:.6g}'))
        rows += [
            ('Mass (g/mol)', f'{self.mass:.6g}'),
            ('Molecular volume (Ang^3)', f'{self.molecular_volume:.6g}'),
            ('Scattering length (fm)', f'{self.scattering_length:.6g}'),
            ('SLD (1e-6/Ang^2)', f'{self.sld:.6g}'),
            ('  imaginary', f'{self.sld_imag:.4g}'),
            ('  incoherent (equivalent SLD)', f'{self.sld_inc:.6g}'),
        ]
        if self.energy_dependent:
            rows.append(('Wavelength (Ang)', f'{self.wavelength:g}'))
        rows += [(note, '') for note in self.notes]
        return _table(self.title, rows, self.warnings)

    def __str__(self) -> str:
        return self.format_summary()

    def to_dict(self) -> dict[str, Any]:
        payload = {'type': type(self).__name__}
        payload.update({f.name: getattr(self, f.name) for f in fields(self)})
        payload['warnings'] = _warnings_json(self.warnings)
        return json_safe(payload)


@dataclass(kw_only=True)
class ContrastResult:
    """Δρ between two materials at one wavelength, in 10⁻⁶ Å⁻²."""

    title: ClassVar[str] = 'Contrast'

    sld_a: Any
    sld_b: Any
    label_a: str | None
    label_b: str | None
    warnings: list[tuple[str, str]] = field(default_factory=list)

    @property
    def delta(self):
        return self.sld_a - self.sld_b

    @property
    def delta_squared(self):
        return self.delta**2

    @property
    def warning_codes(self) -> list[str]:
        return [code for code, _ in self.warnings]

    def format_summary(self) -> str:
        rows = [
            (f'A ({self.label_a or "given SLD"})', _num(self.sld_a)),
            (f'B ({self.label_b or "given SLD"})', _num(self.sld_b)),
            ('delta (1e-6/Ang^2)', _num(self.delta)),
            ('delta^2 (1e-12/Ang^4)', _num(self.delta_squared)),
        ]
        return _table(self.title, rows, self.warnings)

    def __str__(self) -> str:
        return self.format_summary()

    def to_dict(self) -> dict[str, Any]:
        payload = {'type': type(self).__name__}
        payload.update({f.name: getattr(self, f.name) for f in fields(self)})
        payload['delta'] = self.delta
        payload['delta_squared'] = self.delta_squared
        payload['warnings'] = _warnings_json(self.warnings)
        return json_safe(payload)


@dataclass(kw_only=True)
class MatchPoint:
    """The D₂O fraction where the solvent matches the material SLD.

    ``d2o_fraction`` is NaN when the material SLD lies outside the H₂O/D₂O
    range, on either basis; the ``out_of_range`` warning carries the
    volume-basis extrapolation for reference. ``material`` keeps the resolved
    lookup, or is None for a scalar target.
    """

    title: ClassVar[str] = 'Contrast match point'

    sld: float
    d2o_fraction: float
    basis: str
    h2o_density: float
    d2o_density: float
    solvent_range: tuple[float, float]
    wavelength: float
    label: str | None
    material: SldInfo | None = None
    warnings: list[tuple[str, str]] = field(default_factory=list)

    @property
    def warning_codes(self) -> list[str]:
        return [code for code, _ in self.warnings]

    def contrast_at(self, d2o_fraction: Any) -> ContrastResult:
        """Δρ at a given D₂O fraction, on this result's basis and densities.

        Same domain as solvent_sld (0 to 1, scalar or array). Lookup
        warnings were emitted when this match point was created and are
        not re-emitted here.
        """
        solvent = solvent_sld(
            d2o_fraction,
            basis=self.basis,
            h2o_density=self.h2o_density,
            d2o_density=self.d2o_density,
        )
        return ContrastResult(sld_a=self.sld, sld_b=solvent, label_a=self.label, label_b='solvent')

    def format_summary(self) -> str:
        lo, hi = self.solvent_range
        if math.isfinite(self.d2o_fraction):
            fraction = f'{self.d2o_fraction:.6g} ({self.basis} basis)'
        else:
            fraction = 'not reachable with H2O/D2O; see warning'
        rows = [
            ('Material', self.label or 'given SLD'),
            ('Material SLD (1e-6/Ang^2)', f'{self.sld:.6g}'),
            ('D2O fraction', fraction),
            ('Solvent range (1e-6/Ang^2)', f'{lo:.6g} to {hi:.6g}'),
            ('H2O / D2O density (g/cm3)', f'{self.h2o_density:g} / {self.d2o_density:g}'),
        ]
        if self.material is not None:
            rows += [
                ('Material formula (Hill)', self.material.formula_hill),
                (
                    'Material density (g/cm3)',
                    f'{self.material.density:.6g}  [{self.material.density_source}]',
                ),
            ]
        return _table(self.title, rows, self.warnings)

    def __str__(self) -> str:
        return self.format_summary()

    def to_dict(self) -> dict[str, Any]:
        payload = {'type': type(self).__name__}
        payload.update({f.name: getattr(self, f.name) for f in fields(self)})
        payload['material'] = self.material.to_dict() if self.material is not None else None
        payload['warnings'] = _warnings_json(self.warnings)
        return json_safe(payload)

    def plot(self, show: bool | None = None):
        from .plotting import plot_contrast_match

        return plot_contrast_match(self, show=show)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def sld_info(
    material: Any,
    density: float | None = None,
    natural_density: float | None = None,
    molecular_volume: float | None = None,
    wavelength: float | None = None,
) -> SldInfo:
    """The full record of one SLD lookup: density provenance, mass, volume, Σb.

    Args:
        material: Formula string or periodictable.Formula.
        density: Mass density in g/cm³ (or write 'SiO2@2.65').
        natural_density: Hydrogenous density in g/cm³ for a deuterated
            formula; scaled by the isotope mass (or write 'C12D25SO4Na@1.01n').
        molecular_volume: Volume per formula unit in Å³, instead of density.
        wavelength: Neutron wavelength in Å; only matters for Cd, Sm, Eu, Gd.
    """
    info = _lookup(material, density, natural_density, molecular_volume, wavelength)
    _emit(info.warnings)
    return info


def sld(
    material: Any,
    density: float | None = None,
    natural_density: float | None = None,
    molecular_volume: float | None = None,
    wavelength: float | None = None,
) -> float:
    """The neutron SLD of a formula, in 10⁻⁶ Å⁻², as a plain float.

    Same arguments and warnings as sld_info(); drops straight into
    set_param() and modelfree.invariant(delta_sld=...).
    """
    info = _lookup(material, density, natural_density, molecular_volume, wavelength)
    _emit(info.warnings)
    return info.sld


def _water_slds(h2o_density: float, d2o_density: float) -> tuple[float, float]:
    return (
        _lookup('H2O', density=h2o_density).sld,
        _lookup('D2O', density=d2o_density).sld,
    )


def _mix_sld(x, basis: str, sh: float, sd: float, rh: float, rd: float):
    """Ideal H2O/D2O mixing; verified against periodictable's mix functions."""
    if basis == 'volume':
        s = (1 - x) * sh + x * sd
    else:
        a, b, u, v = sh / rh, sd / rd, 1 / rh, 1 / rd
        s = ((1 - x) * a + x * b) / ((1 - x) * u + x * v)
    s = np.where(x == 0, sh, np.where(x == 1, sd, s))
    return float(s) if np.ndim(s) == 0 else s


def solvent_sld(
    d2o_fraction: Any,
    basis: str = 'volume',
    h2o_density: float = H2O_DENSITY,
    d2o_density: float = D2O_DENSITY,
) -> float | np.ndarray:
    """The SLD of an H₂O/D₂O mixture, in 10⁻⁶ Å⁻².

    Args:
        d2o_fraction: D₂O fraction in [0, 1] (0.30 for 30%); a real scalar
            or array-like of any shape, returned element-wise.
        basis: 'volume' (default, how contrast series are made) or 'weight'.
        h2o_density: H₂O density in g/cm³, defaulting to the 20 °C value
            0.9982; override for another temperature.
        d2o_density: D₂O density in g/cm³, defaulting to the 20 °C value
            1.1056; override for another temperature.
    """
    basis = _basis(basis)
    rh = _density(h2o_density, 'h2o_density')
    rd = _density(d2o_density, 'd2o_density')
    x = _fraction(d2o_fraction)
    sh, sd = _water_slds(rh, rd)
    return _mix_sld(x, basis, sh, sd, rh, rd)


def _working_wavelength(inputs: tuple, explicit: float | None) -> float | None:
    records = [x.wavelength for x in inputs if isinstance(x, SldInfo) and x.energy_dependent]
    if explicit is not None:
        for w in records:
            if w != explicit:
                raise SldError(
                    f'wavelength = {explicit:g} conflicts with an SldInfo record at '
                    f'{w:g} Ang; recompute sld_info(..., wavelength={explicit:g}).'
                )
        return explicit
    if len(set(records)) > 1:
        raise SldError(
            f'SldInfo records at different wavelengths ({sorted(set(records))}); '
            'a contrast needs one instrument setting. Recompute with one wavelength=.'
        )
    return records[0] if records else None


def _resolve_side(x: Any, working: float | None):
    """(value, label, warnings) for one side of a contrast."""
    if isinstance(x, SldInfo):
        return x.sld, x.formula, list(x.warnings)
    if isinstance(x, numbers.Real) and not isinstance(x, bool):
        v = _real(x, 'material')
        return v, None, _units_check(v)
    info = _lookup(x, wavelength=working)
    return info.sld, info.formula, list(info.warnings)


def contrast(a: Any, b: Any, wavelength: float | None = None) -> ContrastResult:
    """Δρ and Δρ² between two materials at one wavelength, in 10⁻⁶ Å⁻².

    Each side is a real scalar (an SLD already computed), a formula string,
    an SldInfo or a periodictable.Formula. Energy-dependent records must
    agree on the wavelength; pass wavelength= to set it for formula sides.
    """
    if wavelength is not None:
        wavelength = _positive(wavelength, 'wavelength')
    working = _working_wavelength((a, b), wavelength)
    va, la, wa = _resolve_side(a, working)
    vb, lb, wb = _resolve_side(b, working)
    warn = wa + wb
    _emit(warn)
    return ContrastResult(sld_a=va, sld_b=vb, label_a=la, label_b=lb, warnings=warn)


def contrast_match(
    material: Any,
    density: float | None = None,
    natural_density: float | None = None,
    molecular_volume: float | None = None,
    wavelength: float | None = None,
    basis: str = 'volume',
    h2o_density: float = H2O_DENSITY,
    d2o_density: float = D2O_DENSITY,
) -> MatchPoint:
    """The D₂O fraction where an H₂O/D₂O solvent matches the material SLD.

    Assumes no labile-hydrogen exchange with the solvent: for proteins,
    sugars or anything with OH/NH/COOH the true match point moves with the
    solvent D fraction (see periodictable.fasta for biomolecules). A bare
    H₂O/D₂O target inherits the density overrides, so a pure solvent always
    matches itself. A target outside the H₂O/D₂O range warns and gives a
    NaN fraction on either basis; the warning names the volume-basis
    extrapolation.
    """
    basis = _basis(basis)
    rh = _density(h2o_density, 'h2o_density')
    rd = _density(d2o_density, 'd2o_density')
    if wavelength is not None:
        wavelength = _positive(wavelength, 'wavelength')
    kw_given = any(x is not None for x in (density, natural_density, molecular_volume))

    if isinstance(material, SldInfo):
        if kw_given:
            raise SldError('Density keywords apply to a formula, not an SldInfo record.')
        if (
            wavelength is not None
            and material.energy_dependent
            and material.wavelength != wavelength
        ):
            raise SldError(
                f'wavelength = {wavelength:g} conflicts with the SldInfo record at '
                f'{material.wavelength:g} Ang; recompute sld_info(..., wavelength={wavelength:g}).'
            )
        info = material
        target, wl = info.sld, info.wavelength
        warn = list(info.warnings)
    elif isinstance(material, numbers.Real) and not isinstance(material, bool):
        if kw_given:
            raise SldError('Density keywords apply to a formula, not a number.')
        target = _real(material, 'material')
        info, wl = None, wavelength if wavelength is not None else DEFAULT_WAVELENGTH
        warn = _units_check(target)
    else:
        info = _lookup(
            material,
            density,
            natural_density,
            molecular_volume,
            wavelength,
            water_densities=(rh, rd),
        )
        target, wl = info.sld, info.wavelength
        warn = list(info.warnings)

    sh, sd = _water_slds(rh, rd)
    if abs(target - sd) <= _RANGE_TOL:
        x = 1.0
    elif abs(target - sh) <= _RANGE_TOL:
        x = 0.0
    elif target > sd or target < sh:
        xv = (target - sh) / (sd - sh)
        side, endpoint = ('above pure D2O', sd) if target > sd else ('below pure H2O', sh)
        warn.append(
            (
                'out_of_range',
                f'Material SLD {target:.6g} is {side} ({endpoint:.6g}); not reachable '
                f'with H2O/D2O. Volume-basis extrapolation: {xv:.4g}.',
            )
        )
        x = float('nan')
    elif basis == 'volume':
        x = (target - sh) / (sd - sh)
    else:
        a, b, u, v = sh / rh, sd / rd, 1 / rh, 1 / rd
        x = (target * u - a) / ((b - a) - target * (v - u))

    _emit(warn)
    return MatchPoint(
        sld=target,
        d2o_fraction=float(x),
        basis=basis,
        h2o_density=rh,
        d2o_density=rd,
        solvent_range=(sh, sd),
        wavelength=wl,
        label=info.formula if info is not None else None,
        material=info,
        warnings=warn,
    )
