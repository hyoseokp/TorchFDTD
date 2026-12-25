"""Assemble the documentation site of GitHub Pages: python scripts/build_site.py --output _site

site/guides/*.md become HTML pages with canonical links, structured data and a sitemap. A guide starts with a
header of `key: value` lines (title, description, updated, optional image) between two `---` lines. Relative
links in a guide point into the repository, except links to other guides (`name.md`) and `assets/`.
Needs the `markdown` package.
"""
import argparse
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = 'https://hyoseokp.github.io/TorchFDTD/'
REPOSITORY = 'https://github.com/hyoseokp/TorchFDTD'
ORDER = ['metalens-inverse-design-gpu', 'metasurface-transmission-spectrum', 'neural-network-metasurface-pytorch',
         'wavelength-splitter-inverse-design', 'silicon-photonics-s-parameters-gds', 'ring-resonator-spectrum',
         'meep-gpu', 'fdtd-mcp-server']
ASSETS = ['metalens-volume.gif', 'adjoint-inverse-design.png', 'paper-e1-lens.png', 'paper-e2-e3-holograms.png',
          'microring-pulse-poster.png', 'metalens-3d-poster.png']
LLMS_FULL = ['AGENTS.md', 'README.md', 'docs/PYTHON_BATCH.md', 'docs/DIFFERENTIABLE_FDTD.md', 'docs/EXECUTION_MODES.md',
             'docs/INSTALL.md', 'docs/PIC.md']
LINK = re.compile(r'(\]\()([^)\s]+)(\))')


def read_guide(path):
    """Header fields and Markdown body of one guide."""
    _, header, body = path.read_text(encoding='utf-8').split('---\n', 2)
    fields = {key: value.strip('"') for key, value in (line.split(': ', 1) for line in header.strip().splitlines())}
    return dict(fields, slug=path.stem, body=body.strip()+'\n', url=f'{SITE}guides/{path.stem}.html')


def guides():
    found = {path.stem: read_guide(path) for path in (ROOT/'site/guides').glob('*.md')}
    if set(found) != set(ORDER):
        raise ValueError(f'ORDER and site/guides differ: {sorted(set(found) ^ set(ORDER))}')
    return [found[slug] for slug in ORDER]


def resolve(target):
    """Where a link of a guide leads on the site."""
    if re.match(r'https?://|#', target):
        return target
    if target.startswith('assets/'):
        return '../'+target
    if re.fullmatch(r'[a-z0-9-]+\.md', target):
        return target[:-3]+'.html'
    path = target.split('#')[0]
    return f'{REPOSITORY}/{"tree" if (ROOT/path).is_dir() else "blob"}/main/{target}'


def linked(body, absolute=False):
    def replace(match):
        target = resolve(match[2])
        if absolute and target.startswith('../'):
            target = SITE+target[3:]
        elif absolute and not re.match(r'https?://|#', target):
            target = f'{SITE}guides/{target}'
        return match[1]+target+match[3]
    parts = re.split(r'(^```.*?^```$)', body, flags=re.M | re.S)
    return ''.join(part if part.startswith('```') else LINK.sub(replace, part) for part in parts)


def page(guide, others, template):
    import markdown
    content = markdown.markdown(linked(guide['body']), extensions=['fenced_code', 'tables', 'toc'])
    content = content.replace('<table>', '<div class="scroll"><table>').replace('</table>', '</table></div>')
    data = {'@context': 'https://schema.org', '@type': 'TechArticle', 'headline': guide['title'], 'description': guide['description'],
            'url': guide['url'], 'dateModified': guide['updated'], 'author': {'@type': 'Person', 'name': 'Hyoseok Park'},
            'about': {'@type': 'SoftwareSourceCode', 'name': 'TorchFDTD', 'codeRepository': REPOSITORY}}
    image = SITE+guide.get('image', 'assets/metalens-3d-poster.png')
    related = ''.join(f'<li><a href="{g["slug"]}.html">{html.escape(g["title"])}</a></li>' for g in others)
    values = dict(title=html.escape(guide['title']), description=html.escape(guide['description'], quote=True), url=guide['url'],
                  image=image, data=json.dumps(data), updated=guide['updated'], content=content, related=related)
    return re.sub(r'\{\{(\w+)\}\}', lambda match: values[match[1]], template)


def build(output):
    output = Path(output)
    (output/'assets').mkdir(parents=True, exist_ok=True)
    (output/'guides').mkdir(exist_ok=True)
    every = guides()
    for item in (ROOT/'site').iterdir():
        if item.is_file() and item.name not in ('guide.html', 'index.html', 'llms.txt'):
            shutil.copy(item, output)
    for asset in [*(ROOT/'site/assets').iterdir(), *(ROOT/'docs/assets'/name for name in ASSETS)]:
        shutil.copy(asset, output/'assets')
    template = (ROOT/'site/guide.html').read_text(encoding='utf-8')
    for guide in every:
        (output/'guides'/f'{guide["slug"]}.html').write_text(page(guide, [g for g in every if g is not guide], template), encoding='utf-8')
        # The same page as Markdown, for language models.
        (output/'guides'/f'{guide["slug"]}.md').write_text(f'# {guide["title"]}\n\n{linked(guide["body"], absolute=True)}', encoding='utf-8')

    cards = '\n'.join(f'    <li><b><a href="guides/{g["slug"]}.html">{html.escape(g["title"])}</a></b><span>{html.escape(g["description"])}</span></li>'
                      for g in every)
    index = (ROOT/'site/index.html').read_text(encoding='utf-8')
    (output/'index.html').write_text(index.replace('<!-- guides -->', cards), encoding='utf-8')
    entries = '\n'.join(f'- [{g["title"]}]({g["url"][:-5]}.md): {g["description"]}' for g in every)
    llms = (ROOT/'site/llms.txt').read_text(encoding='utf-8')
    (output/'llms.txt').write_text(llms.replace('<!-- guides -->', entries), encoding='utf-8')
    texts = [(name, (ROOT/name).read_text(encoding='utf-8')) for name in LLMS_FULL]
    texts += [(f'site/guides/{g["slug"]}.md', f'# {g["title"]}\n\n{linked(g["body"], absolute=True)}') for g in every]
    (output/'llms-full.txt').write_text(''.join(f'\n\n# File: {name}\n\n{text}' for name, text in texts), encoding='utf-8')

    urls = [(SITE, max(g['updated'] for g in every))]+[(g['url'], g['updated']) for g in every]
    rows = ''.join(f'  <url><loc>{url}</loc><lastmod>{date}</lastmod></url>\n' for url, date in urls)
    (output/'sitemap.xml').write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                      f'{rows}</urlset>\n', encoding='utf-8')
    return [url for url, _ in urls]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=Path('_site'))
    print('\n'.join(build(parser.parse_args().output)))
