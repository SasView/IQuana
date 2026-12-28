"""Write docs/llms-full.txt: the public API of iquana on one page, for AI assistants.

Run it with ``pixi run llms`` after changing a public signature or docstring;
``tests/test_llms_docs.py`` fails while the committed page is out of date.
"""

import dataclasses
import functools
import inspect
from pathlib import Path
from types import ModuleType
from typing import Any

import iquana

OUTPUT = Path(__file__).resolve().parents[1] / 'docs' / 'llms-full.txt'

PREAMBLE = """\
# IQuana API on one page

IQuana is a Python library for fitting small-angle neutron scattering (SANS)
data with any model from the sasmodels library. It reads 1D and 2D data, fits
with BUMPS or LMFit, and reports parameters, uncertainties and fit quality.

Install: `pip install iquana`

Conventions:

- Q is in Å⁻¹, lengths are in Å, scattering length densities (SLDs) in 10⁻⁶ Å⁻².
- Every parameter is fixed until `set_param(..., vary=True)`.
- Methods raise `ValueError` with a message that names the fix.
- `get_all_models()` lists the model names.
- `iquana.examples` provides data without a file.

A minimal fit:

```python
from iquana import IQuana, examples

fitter = IQuana()
fitter.set_data(examples.simulate('sphere', radius=60, scale=0.01, background=0.01))
fitter.set_model('sphere')
fitter.set_param('radius', value=40, min=10, max=200, vary=True)
fitter.set_param('scale', value=0.02, min=0, max=1, vary=True)
fitter.set_param('background', value=0.02, min=0, max=1, vary=True)
result = fitter.fit()
print(fitter.get_fit_report())
```

To fit several datasets together with shared parameters, use `MultiFitter`.
To fit one model to many files, use `fitter.fit_series()`.
If no model is chosen yet, `fitter.suggest_models()` fits a short list and ranks it.
"""


def _is_ours(obj: Any) -> bool:
    return obj.__module__.startswith('iquana')


def _is_function(obj: Any) -> bool:
    # Not inspect.isfunction: get_structure_factors is wrapped in lru_cache.
    return callable(obj) and not inspect.isclass(obj)


def _signature(obj: Any, bound: bool = False) -> str:
    """The call signature without annotations; *bound* drops self or cls."""
    signature = inspect.signature(obj)
    parameters = [
        p.replace(annotation=inspect.Parameter.empty) for p in signature.parameters.values()
    ]
    return str(
        signature.replace(
            parameters=parameters[1:] if bound else parameters,
            return_annotation=inspect.Signature.empty,
        )
    )


def _first_paragraph(obj: Any) -> str:
    return ' '.join((inspect.getdoc(obj) or '').split('\n\n')[0].split())


def _entry(label: str, obj: Any, suffix: str = '') -> str:
    text = _first_paragraph(obj)
    return f'- `{label}`{suffix}' + (f': {text}' if text else '')


def _member_entries(cls: type) -> list[str]:
    names = dict.fromkeys(
        name
        for klass in reversed(cls.__mro__)
        if _is_ours(klass)
        for name in vars(klass)
        if not name.startswith('_')
    )
    entries = []
    for name in names:
        member = inspect.getattr_static(cls, name)
        if isinstance(member, (property, functools.cached_property)):
            entries.append(_entry(name, member, ' (property)'))
        elif isinstance(member, (classmethod, staticmethod)):
            bound = isinstance(member, classmethod)
            entries.append(_entry(name + _signature(member.__func__, bound), member.__func__))
        elif inspect.isfunction(member):
            entries.append(_entry(name + _signature(member, bound=True), member))
    return entries


def _class_block(name: str, cls: type) -> list[str]:
    if not _is_ours(cls):
        return [f'### {name}', '', f'Re-exported from {cls.__module__}.', '']
    is_dataclass = dataclasses.is_dataclass(cls)
    plain = not is_dataclass and not issubclass(cls, Exception)
    lines = [f'### {name}{_signature(cls) if plain else ""}', '', _first_paragraph(cls), '']
    if is_dataclass:
        fields = [f.name for f in dataclasses.fields(cls) if not f.name.startswith('_')]
        lines += [f'Fields: {", ".join(fields)}', '']
    entries = _member_entries(cls)
    return lines + ([*entries, ''] if entries else [])


def _module_block(alias: str, module: ModuleType) -> list[str]:
    lines = [f'### iquana.{alias}', '', _first_paragraph(module), '']
    for name in module.__all__:
        obj = getattr(module, name)
        if _is_function(obj) and _is_ours(obj):
            lines.append(_entry(name + _signature(obj), obj))
        else:
            lines.append(f'- `{name}`')
    return [*lines, '']


def build() -> str:
    """Return the page text."""
    functions, constants, classes, modules = [], [], [], []
    for name in iquana.__all__:
        obj = getattr(iquana, name)
        if inspect.isclass(obj):
            classes += _class_block(name, obj)
        elif inspect.ismodule(obj):
            modules += _module_block(name, obj)
        elif _is_function(obj):
            functions.append(_entry(name + _signature(obj), obj))
        else:
            constants.append(f'- `{name} = {obj!r}`')
    lines = [PREAMBLE, '## Functions', '', *functions, '', '## Constants', '', *constants, '']
    lines += ['## Classes', '', *classes, '## Modules', '', *modules]
    return '\n'.join(lines).rstrip('\n') + '\n'


if __name__ == '__main__':
    OUTPUT.write_text(build(), encoding='utf-8', newline='\n')
    print(f'Wrote {OUTPUT}')
