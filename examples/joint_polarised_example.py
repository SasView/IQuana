"""
Example: two spin channels fitted together (polarised SANS, MultiFitter)

The two channels of a SANSPOL measurement see the same particles and the same
magnetisation, with the polarisation of the incoming beam reversed. Fitting
them together, with the physics shared, determines the magnetisation better
than either channel alone. This script demonstrates how to:
1. Simulate the SANSPOL+ and SANSPOL- images of one magnetic sample
2. Add each as a dataset with its own beam preset and beam-stop mask
3. Share the nuclear and magnetic parameters, and fit both channels at once
4. Read the joint report
5. Save the joint analysis and load it back, passing the in-memory images

Run from the repository root:  python examples/joint_polarised_example.py
"""

import os
import tempfile
import warnings

from iquana import MultiFitter, examples, set_verbosity

# The package picks ASCII spellings for these when the console cannot encode
# them, which is what keeps this script runnable on a legacy Windows terminal.
from iquana.console import OK


def banner(title):
    print('\n' + '=' * 78)
    print(title)
    print('=' * 78)


set_verbosity('quiet')

# The magnetisation lies in the detector plane, along the polarisation (+x).
# Along the beam it would scatter the same into both channels.
TRUTH = {
    'radius': 60.0,
    'scale': 0.05,
    'background': 0.01,
    'sld': 2.0,
    'sld_solvent': 6.0,
    'sld_M0': 1.5,
    'sld_mtheta': 90.0,
}

# ============================================================================
# Part 1: two simulated channels
# ============================================================================
banner('Part 1: simulated SANSPOL+ and SANSPOL- images')

images = {
    'plus': examples.simulate_2d('sphere', qmax=0.12, npixels=48, beam='sanspol+', seed=1, **TRUTH),
    'minus': examples.simulate_2d(
        'sphere', qmax=0.12, npixels=48, beam='sanspol-', seed=2, **TRUTH
    ),
}
print(f'Two images of {images["plus"].data.size} pixels, sld_M0 = {TRUTH["sld_M0"]}')

# ============================================================================
# Part 2: one dataset per channel, physics shared
# ============================================================================
banner('Part 2: the joint fit')

fit = MultiFitter()
for name, beam in (('plus', 'sanspol+'), ('minus', 'sanspol-')):
    entry = fit.add(name, images[name], model='sphere')
    entry.set_resolution('none')
    entry.mask_ring(qmax=0.01)  # the beam stop
    entry.enable_magnetism(beam=beam)  # up_frac_i = 1 or 0, no analyser
    for key in ('sld', 'sld_solvent', 'background', 'sld_mtheta'):
        entry.set_param(key, value=TRUTH[key])
    entry.set_param('radius', value=45, min=10, max=200, vary=True)
    entry.set_param('scale', value=0.03, min=1e-4, max=1, vary=True)
    entry.set_param('sld_M0', value=0.5, min=0.05, max=5, vary=True)

fit.share('radius', 'scale', 'sld_M0')
fit.describe()

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    result = fit.fit(method='lm')

for name in ('radius', 'scale', 'sld_M0'):
    parameter = result.parameters[f'plus.{name}']
    print(f'{name:<8} {parameter.formatted:>16}   (truth {TRUTH[name]:g})')

# ============================================================================
# Part 3: the report and the maps
# ============================================================================
banner('Part 3: the joint report')

print(fit.get_fit_report())
fit.plot_results()  # data, model and residual maps, one row per channel

# ============================================================================
# Part 4: save and reload
# ============================================================================
banner('Part 4: save and reload')

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, 'spin_channels.json')
    fit.save_analysis(path)
    print(f'{OK} Saved {os.path.basename(path)}')

    # In-memory 2D images are not stored in the file: pass them back by name.
    reloaded = MultiFitter.load_analysis(path, data=images)
    print(
        f'{OK} Reloaded: {", ".join(reloaded.names)}, result restored: {reloaded.result is not None}'
    )
