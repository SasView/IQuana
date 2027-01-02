"""docs/llms.txt and docs/llms-full.txt stay in step with the package.

When ``test_committed_page_is_current`` fails, run ``pixi run llms`` and commit
the result.
"""

import contextlib
import importlib.util
import io
import re
from pathlib import Path

import iquana

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    'build_llms_full', ROOT / 'scripts' / 'build_llms_full.py'
)
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)

PAGE = builder.build()


def _section(title):
    """The text of one ``## `` section of the page."""
    return PAGE.split(f'\n## {title}\n')[1].split('\n## ')[0]


def _class_block(name):
    match = re.search(rf'^### {name}\b.*?(?=^### |\Z)', _section('Classes'), re.M | re.S)
    return match.group()


def test_committed_page_is_current():
    assert builder.build() == PAGE
    committed = (ROOT / 'docs' / 'llms-full.txt').read_text(encoding='utf-8')
    assert committed == PAGE, 'docs/llms-full.txt is out of date: run "pixi run llms"'


def test_every_public_name_is_listed():
    listed = set(re.findall(r'^(?:- `|### (?:iquana\.)?)(\w+)', PAGE, re.M))
    assert set(iquana.__all__) <= listed
    # Wrapped in lru_cache, so it is easily mistaken for a constant.
    assert '- `get_structure_factors()`' in _section('Functions')

    for cls in (iquana.IQuana, iquana.MultiFitter, iquana.DatasetHandle):
        entries = set(re.findall(r'^- `(\w+)', _class_block(cls.__name__), re.M))
        public = {name for name in dir(cls) if not name.startswith('_')}
        assert public <= entries, cls.__name__


def test_entries_carry_no_annotations():
    for title in ('Functions', 'Classes', 'Modules'):
        labels = re.findall(r'^- `([^`]*)`', _section(title), re.M)
        assert labels
        for label in labels:
            assert '->' not in label and ':' not in label, label


def test_preamble_example_runs():
    code = re.search(r'```python\n(.*?)```', PAGE, re.S).group(1)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(code, {})
    assert 'radius' in output.getvalue()


def test_llms_txt_structure():
    text = (ROOT / 'docs' / 'llms.txt').read_text(encoding='utf-8')
    assert text.startswith('# IQuana\n\n> ')
    assert '\n## Docs\n' in text and '\n## Optional\n' in text
    assert 'https://sasview.github.io/IQuana/llms-full.txt' in text
    for page in ('installation', 'usage', 'multifit', 'series', 'sesans', 'api'):
        assert f'(https://sasview.github.io/IQuana/{page}/)' in text
    links = [line for line in text.splitlines() if line.startswith('- ')]
    for line in links:
        assert re.fullmatch(r'- \[[^]]+\]\(https://[^)]+\): \S.*', line), line


def test_external_class_is_named_only():
    block = _class_block('GenericScatteringCalculator')
    assert block.split('\n') == [
        '### GenericScatteringCalculator',
        '',
        f'Re-exported from {iquana.GenericScatteringCalculator.__module__}.',
        '',
        '',
    ]
