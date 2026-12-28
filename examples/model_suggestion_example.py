"""
Example: let the data suggest a model

This script demonstrates how to:
1. Simulate a cylinder dataset, as a stand-in for data without a known model
2. Fit and rank the candidate models with suggest_models()
3. Read the verdict and compare the leading candidates on one plot
4. Continue from the best candidate's fitter
"""

from iquana import IQuana, examples

# ============================================================================
# Part 1: data whose model we pretend not to know
# ============================================================================
data = examples.simulate(
    'cylinder', radius=20, length=400, scale=0.01, background=0.01, npoints=120, seed=3
)
fitter = IQuana()
fitter.set_data(data)

# ============================================================================
# Part 2: fit and rank the candidates
# ============================================================================
suggestions = fitter.suggest_models()

print(f'Verdict: {suggestions.verdict}')
for name, info in suggestions.best.parameters.items():
    print(f'  {name}: {info["formatted"]}')

# ============================================================================
# Part 3: look at the leading candidates before believing the ranking
# ============================================================================
suggestions.plot(top=3)

# ============================================================================
# Part 4: continue from the best candidate, an standard fitted IQuana
# ============================================================================
best = suggestions.best.fitter
best.plot_results()
