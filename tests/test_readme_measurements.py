"""The speed table of the README must restate the recorded runs, and its quick start the measured path."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_speed_table_is_made_from_the_gh200_record():
    from benchmarks.throughput import speed_table
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    record = json.loads((ROOT / 'docs/validation/throughput_gh200.json').read_text(encoding='utf-8'))
    section = readme[readme.index('## How much faster'):readme.index('## Execution modes')]
    assert 'GH200' in record['gpu'] and speed_table(record) in section
    assert not re.search('RTX|A100', section)                # the README shows measurements on the GH200 only


def test_quick_start_selects_the_measured_path_explicitly():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    quick = readme[readme.index('## Quick start'):readme.index('## Documentation')]
    assert 'dimension="3d"' in quick and 'cuda_kernel="fused"' in quick
    assert '.[dev,cuda-kernels]' in quick
    assert 'defaults to `"2d"`' in quick and '`cuda_kernel` defaults to `"auto"`' in quick
