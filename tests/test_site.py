"""The documentation site builds, its guides link to files that exist, and search engines get every page once."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_site', ROOT/'scripts/build_site.py')
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


def test_guides_have_search_snippets_and_valid_links():
    guides = site.guides()
    assert len({g['title'] for g in guides}) == len(guides)
    for guide in guides:
        assert len(guide['title']) <= 80 and 70 <= len(guide['description']) <= 200, guide['slug']
        text = re.sub(r'^```.*?^```$', '', guide['body'], flags=re.M | re.S)
        for _, target, _ in site.LINK.findall(text):
            path = target.split('#')[0]
            if re.match(r'https?://', target) or not path:
                continue
            places = (ROOT/'site/guides'/path, ROOT/'site'/path, ROOT/'docs'/path, ROOT/path)
            assert any(place.exists() for place in places), f'{guide["slug"]}: {target}'


def test_python_blocks_of_the_guides_compile():
    for guide in site.guides():
        for block in re.findall(r'^```python\n(.*?)^```$', guide['body'], flags=re.M | re.S):
            compile(block, guide['slug'], 'exec')


def test_site_lists_every_page_in_the_sitemap_the_index_and_llms_txt(tmp_path):
    pytest.importorskip('markdown')
    urls = site.build(tmp_path)
    assert re.findall('<loc>(.*?)</loc>', (tmp_path/'sitemap.xml').read_text(encoding='utf-8')) == urls
    index = (tmp_path/'index.html').read_text(encoding='utf-8')
    llms = (tmp_path/'llms.txt').read_text(encoding='utf-8')
    for page in (tmp_path/'guides').glob('*.html'):
        text = page.read_text(encoding='utf-8')
        assert f'{site.SITE}guides/{page.name}' in urls and '{{' not in text
        assert f'href="guides/{page.name}"' in index and f'guides/{page.stem}.md)' in llms
        json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', text)[1])
        for local in re.findall(r'(?:src|href)="((?!https?:|#)[^"]+)"', text):
            assert (page.parent/local.split('#')[0]).resolve().exists(), f'{page.name}: {local}'
