"""
Example: SLD calculator and contrast helper

This script demonstrates how to:
1. Look up neutron SLDs (solvents, a surfactant, a mineral) in 1e-6 1/Å²
2. Handle a deuterated material with natural_density, and see the naive error
3. Read the full record: density provenance, molecular volume, scattering length
4. Build an H2O/D2O contrast series with solvent_sld, on both bases
5. Compute a contrast and feed it to the model-free invariant
6. Find a contrast match point, plot it, and ask for the contrast at 100% D2O
7. See what happens when a material cannot be matched (Ni)
8. Use a wavelength for a resonant absorber (Gd)
"""

import numpy as np

from iquana import (
    IQuana,
    contrast,
    contrast_match,
    examples,
    modelfree,
    sld,
    sld_info,
    solvent_sld,
)

# ============================================================================
# Part 1: the numbers every SANS analysis starts with
# ============================================================================
print('H2O:      ', sld('H2O'))  # -0.560, the 20 C table density 0.9982
print('D2O:      ', sld('D2O'))  # 6.363, table density 1.1056
print('SDS:      ', sld('C12H25SO4Na', density=1.01))
print('quartz:   ', sld('SiO2@2.65'))  # density can ride in the formula
print('silica:   ', sld('SiO2', density=2.2))  # amorphous: a different number!

# Straight into a fit, no conversion: IQuana SLDs are in 1e-6 1/Å².
fitter = IQuana()
fitter.set_model('sphere')
fitter.set_param('sld', value=sld('SiO2', density=2.65))
fitter.set_param('sld_solvent', value=sld('D2O'))

# ============================================================================
# Part 2: deuterated materials take the hydrogenous density
# ============================================================================
# Deuteration keeps the molar volume, so the density scales with mass.
print('\nd-SDS, natural_density=1.01:', sld('C12D25SO4Na', natural_density=1.01))
print('d-SDS, @1.01n suffix:       ', sld('C12D25SO4Na@1.01n'))
print('d-SDS, naive density=1.01:  ', sld('C12D25SO4Na', density=1.01), ' <- 9% low')

# ============================================================================
# Part 3: the full record
# ============================================================================
info = sld_info('C12H25SO4Na', density=1.01)
print('\n' + info.format_summary())
print('Molecular volume:', info.molecular_volume, 'Ang^3; sum b:', info.scattering_length, 'fm')

# Surfactant literature gives volumes, not densities:
print('SDS from molecular volume:', sld('C12H25SO4Na', molecular_volume=474.12))

# ============================================================================
# Part 4: a contrast series
# ============================================================================
fractions = np.linspace(0, 1, 11)
print('\nvol% series:', solvent_sld(fractions))
print('30% by volume:', solvent_sld(0.30), '| 30% by weight:', solvent_sld(0.30, basis='weight'))
# 25 C work: override the 20 C constants.
print('30% at 25 C:  ', solvent_sld(0.30, h2o_density=0.99705, d2o_density=1.1044))

# ============================================================================
# Part 5: contrast feeds the invariant
# ============================================================================
c = contrast('SiO2@2.65', 'D2O')
print('\n' + c.format_summary())
data = examples.simulate(
    'sphere',
    radius=50,
    sld=4.185519,
    sld_solvent=6.363093,
    scale=0.01,
    background=0.001,
    qmin=0.002,
    qmax=0.6,
    npoints=200,
    noise=0.01,
    seed=1,
)
inv = modelfree.invariant(data, delta_sld=c.delta)
print('Invariant with the computed contrast: Q* =', inv.qstar)

# ============================================================================
# Part 6: the contrast match point
# ============================================================================
# Assumes no labile H/D exchange with the solvent (proteins: see periodictable.fasta).
m = contrast_match('C12H25SO4Na', density=1.01)
print('\n' + m.format_summary())
print('Contrast at 100% D2O:', m.contrast_at(1.0).delta)
m.plot(show=False)

# ============================================================================
# Part 7: a material above pure D2O cannot be matched
# ============================================================================
ni = contrast_match('Ni')  # warns out_of_range, keeps the volume extrapolation
print('\nNi match (volume basis):', ni.d2o_fraction, ni.warning_codes)
ni_w = contrast_match('Ni', basis='weight')
print('Ni match (weight basis):', ni_w.d2o_fraction, '(NaN: extrapolation meaningless)')
ni_w.plot(show=False)

# ============================================================================
# Part 8: resonant absorbers need a wavelength
# ============================================================================
print('\nGd at 1.798 A (default, warns):', sld('Gd'))
print('Gd at 6 A:                     ', sld('Gd', wavelength=6.0))
print(
    'Gd2O3 match at 6 A:            ',
    contrast_match('Gd2O3', density=7.41, wavelength=6.0).d2o_fraction,
)

print('\n✓ Example completed successfully!')
