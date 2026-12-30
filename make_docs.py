"""Write the operator reference (docs/) from the operators' .json files.

Same layout as the operator reference of Tomviz (https://tomviz.readthedocs.io): Markdown for
Sphinx with MyST. docs/operators.html has the same content for reading without Sphinx.
Run it again after changing an operator:

    python make_docs.py [--check]

Pictures, equations and sources come from docs/operator_background.py. The web page works
without internet, so its equations are drawn with matplotlib to docs/images/eq; matplotlib is
needed only for equations that are not there yet.
"""
import ast
import hashlib
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / 'docs'
sys.path.insert(0, str(DOCS))
from operator_background import (BACKGROUND, BACKGROUND_SOURCES, CODE, FIGURES, HOW,  # noqa: E402
                                 REFERENCES, SOURCES)
from operator_notes import PARAMETERS, RESULTS, USAGE  # noqa: E402

FOLDERS = {'preprocessing': 'Pre-processing', 'alignment': 'Alignment',
           'reconstruction': 'Reconstruction', 'segmentation': 'Segmentation', 'other': 'Other'}


def signature(path):
    """The operator's transform() as written in its script."""
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.FunctionDef) and node.name == 'transform':
            return 'transform(%s)' % ast.unparse(node.args)
    return 'transform()'


def environments():
    text = (ROOT / 'setup_operators.py').read_text(encoding='utf-8')
    tree = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                and n.targets[0].id == 'OPERATORS')
    def text(env):
        if env is None:
            return "Tomviz's own Python, nothing to install"
        return '`%s`' % env if env[-1] != '?' else (
            "Tomviz's own Python, or `%s` (GPU, faster) if it is installed" % env[:-1])
    return {name: text(env) for folder in ast.literal_eval(tree.value).values()
            for name, env in folder.items()}


def read():
    envs, sections, missing = environments(), {}, []
    for folder in FOLDERS:
        rows = []
        for path in (ROOT / folder).glob('*.json'):
            d = json.loads(path.read_text(encoding='utf-8'))
            if 'parameters' not in d or not path.with_suffix('.py').is_file():
                continue
            d['file'], d['env'] = path.stem, envs.get(path.stem)
            d['signature'] = signature(path.with_suffix('.py'))
            if not (path.stem in USAGE and path.stem in HOW and path.stem in FIGURES
                    and picture(path.stem).is_file()):
                missing.append(path.stem)
            rows.append(d)
        sections[folder] = sorted(rows, key=lambda d: [int(q) if q.isdigit() else q for q in
                                                       re.split(r'(\d+)', d['label'])])
    return sections, missing


def picture(name):
    return DOCS / 'images' / (name + '.webp')


def link(address):
    """Web address of a DOI or an arXiv number."""
    if address.startswith('arXiv:'):
        return 'https://arxiv.org/abs/' + address[6:]
    return 'https://doi.org/' + address


def sources(name):
    """(text, link text, address) of the papers and programs behind an operator."""
    papers = [(REFERENCES[k][0], REFERENCES[k][1], link(REFERENCES[k][1]))
              for k in SOURCES.get(name, [])]
    return papers + [('Code', title, address) for title, address in CODE.get(name, [])]


def equation(latex):
    """File name of the picture of an equation, relative to docs/."""
    return 'images/eq/%s.svg' % hashlib.sha1(latex.encode()).hexdigest()[:12]


def draw_equations(items):
    for item in items:
        path = DOCS / equation(item)
        if item.startswith('$$') and not path.is_file():
            from matplotlib import rc_context
            from matplotlib.figure import Figure
            path.parent.mkdir(parents=True, exist_ok=True)
            with rc_context({'mathtext.fontset': 'cm', 'svg.hashsalt': 'operators'}):
                figure = Figure()
                figure.text(0, 0, '$%s$' % item.strip('$'), fontsize=12.5)
                figure.savefig(path, bbox_inches='tight', pad_inches=0.04, transparent=True,
                               metadata={'Date': None, 'Creator': None})


def story(items, folder):
    """Markdown of a text with equations and pictures."""
    out = []
    for item in items:
        if item.startswith('!'):
            name, caption = item[1:].split('|', 1)
            out.append('![%s](%simages/%s.webp)\n\n*%s*' % (caption.replace('*', ''), folder, name,
                                                          caption.replace('*', '')))
        else:
            out.append(item)
    return '\n\n'.join(out)


def parameter(p):
    """(description, facts, options) of one parameter."""
    text = p.get('description') or PARAMETERS.get(p['name'], '')
    label = p.get('label', p['name'])
    text = label + ('. ' + text if text else '')
    facts = []
    if 'default' in p:
        value = p['default']
        if isinstance(value, str) and value.startswith('/'):
            facts.append(('default', 'a path at the beamline'))
        else:
            facts.append(('default', '`%s`' % (json.dumps(value) if value == '' else value)))
    for key in ('minimum', 'maximum', 'step'):
        if key in p:
            facts.append((key, '`%s`' % p[key]))
    if 'precision' in p:
        facts.append(('precision', '%s decimal places' % p['precision']))
    options = [(v, k) for o in p.get('options', []) for k, v in o.items()]
    return text, facts, options


def ports(d):
    given = d.get('inputs')
    return [(p['name'], p.get('type', 'volume')) for p in
            ([{'name': 'volume'}] if given is None or (not given and 'schemaVersion' not in d)
             else given)]


def results(d):
    if d['file'] in RESULTS:
        return RESULTS[d['file']]
    return [(p['name'], 'the changed data' if d['file'] not in ('OpenAssistant', 'OpenOperatorTester')
             else 'the data, unchanged') for p in d.get('outputs') or [{'name': 'volume'}]]


def markdown(d):
    lines = [':::{class} ' + d['file'], '__%s__' % d['label'], '', d.get('description', '')]
    if not d['env']:
        lines += ['```{note}', 'For the beamline. `setup_operators.py` does not add it to the menu.',
                  '```', '']
    lines += [story(['!%s|%s' % (d['file'], FIGURES[d['file']])], '../'), '']
    lines += [':::{method} ' + d['signature'], ':::', '', '**How it works**', '',
              story(HOW[d['file']], '../'), '', '**How to use**', '', USAGE.get(d['file'], ''), '']
    if ports(d):
        lines += ['Inputs']
        lines += [': - __%s__ (*%s*)\n' % p for p in ports(d)]
    if d['parameters']:
        lines.append('Parameters')
    for p in d['parameters']:
        text, facts, options = parameter(p)
        lines += [': - __%s__ (*%s*) - %s' % (p['name'], p['type'], text), '']
        lines += ['    - %s: %s' % f for f in facts]
        if options:
            lines += ['    - options:'] + ['      - `%s` - %s' % o for o in options]
        lines.append('')
    lines += ['Results'] + [': - __%s__ - %s\n' % r for r in results(d)]
    lines += ['Implementation', '', ': - **Python script:** `%s.py`' % d['file'], '',
              ': - **JSON descriptor:** `%s.json`' % d['file'], '']
    if d['env']:
        lines += [': - **Runs in:** %s' % d['env'], '']
    if sources(d['file']):
        lines += ['**Sources**', ''] + ['- %s. [%s](%s)' % q for q in sources(d['file'])] + ['']
    return '\n'.join(lines + [':::'])


STYLE = '''
body{font:16px/1.55 system-ui,sans-serif;margin:0;color:#1d2329;background:#fff;display:grid;grid-template-columns:300px minmax(0,1fr)}
nav{position:sticky;top:0;height:100vh;overflow:auto;box-sizing:border-box;padding:20px;background:#f3f5f7;font-size:14px}
nav a{display:block;padding:3px 0;color:inherit;text-decoration:none}nav a:hover{text-decoration:underline}nav b{display:block;margin:14px 0 4px}
main{padding:28px 40px 100px;max-width:900px}h1{margin-top:0}h2{margin-top:56px}section{margin:32px 0;padding-top:20px;border-top:1px solid #d5d9de}
h3{margin:0 0 6px;font-size:19px}h4{margin:16px 0 4px}code{background:#eef1f4;padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
.sig{display:block;padding:8px 10px;margin:10px 0;font-size:13px}dt{margin-top:10px}dd{margin:0 0 0 20px;color:#48515b;font-size:15px}input{width:100%;box-sizing:border-box;font:inherit;padding:6px}
figure{margin:16px 0}figure img{display:block;max-width:100%;height:auto;border-radius:4px}figcaption{font-size:14px;color:#48515b;margin-top:6px}
.eq{overflow-x:auto;margin:14px 0 14px 20px}.eq img{display:block;max-width:none}a{color:#1f5fa8}.src{font-size:14px}
@media(max-width:800px){body{display:block}nav{position:static;height:auto}main{padding:20px}}
@media(prefers-color-scheme:dark){body{background:#15191e;color:#e6eaee}nav{background:#1f242a}code{background:#2a3038}section{border-color:#3a4048}dd,figcaption{color:#a9b3bd}.eq img{filter:invert(1)}a{color:#8cc0ff}}
'''


def rich(text):
    text = html.escape(str(text), quote=False)
    text = re.sub(r'`([^`]*)`', r'<code>\1</code>', text)
    return text


def prose(text):
    """A paragraph or list with **bold** and *italic*."""
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', rich(text))
    text = re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)
    if text.startswith('- '):
        return '<ul><li>%s</li></ul>' % text[2:].replace('\n- ', '</li><li>')
    return '<p>%s</p>' % text


def pages(items):
    """HTML of a text with equations and pictures."""
    out = []
    for item in items:
        if item.startswith('$$'):
            out.append('<div class="eq"><img src="%s" alt="%s"></div>' % (
                equation(item), html.escape(item.strip('$'))))
        elif item.startswith('!'):
            name, caption = item[1:].split('|', 1)
            caption = caption.replace('*', '')
            out.append('<figure><a href="images/%s.webp"><img src="images/%s.webp" loading="lazy" alt="%s"></a>'
                       '<figcaption>%s</figcaption></figure>' % (name, name, html.escape(caption),
                                                                 html.escape(caption, quote=False)))
        else:
            out.append(prose(item))
    return ''.join(out)


def bibliography(rows):
    return '<ul class="src">%s</ul>' % ''.join('<li>%s. <a href="%s">%s</a></li>' % (
        html.escape(text), address, html.escape(title)) for text, title, address in rows)


def webpage(sections):
    nav, body = ['<b>Background</b>'], ['<h2>Background: how tomography works</h2>']
    for k, (title, items) in enumerate(BACKGROUND):
        nav.append('<a href="#background%d">%s</a>' % (k, title))
        body.append('<section id="background%d"><h3>%s</h3>%s</section>' % (k, title, pages(items)))
    nav.append('<a href="#reading">Further reading</a>')
    body.append('<section id="reading"><h3>Further reading</h3>%s</section>' % bibliography(
        [(REFERENCES[k][0], REFERENCES[k][1], link(REFERENCES[k][1])) for k in BACKGROUND_SOURCES]))
    for folder, title in FOLDERS.items():
        nav.append('<b>%s</b>' % title)
        body.append('<h2>%s</h2>' % title)
        for d in sections[folder]:
            name = d['label']
            nav.append('<a href="#%s">%s</a>' % (d['file'], html.escape(name.replace(title + ': ', ''))))
            part = ['<section id="%s"><h3>%s</h3><p>%s</p>' % (d['file'], html.escape(name),
                                                             rich(d.get('description', '')))]
            if not d['env']:
                part.append('<p><i>For the beamline. setup_operators.py does not add it to the menu.</i></p>')
            part.append(pages(['!%s|%s' % (d['file'], FIGURES[d['file']])]))
            part.append('<h4>How it works</h4>' + pages(HOW[d['file']]))
            part.append('<h4>How to use</h4><p>%s</p>' % rich(USAGE.get(d['file'], '')))
            if ports(d):
                part.append('<h4>Inputs</h4><p>%s</p>' % ', '.join('%s (<i>%s</i>)' % p for p in ports(d)))
            if d['parameters']:
                part.append('<h4>Parameters</h4><dl>')
            for p in d['parameters']:
                text, facts, options = parameter(p)
                part.append('<dt><b>%s</b> (<i>%s</i>)</dt><dd>%s' % (p['name'], p['type'], rich(text)))
                if facts:
                    part.append('<br>' + ', '.join('%s: %s' % (k, rich(v)) for k, v in facts))
                if options:
                    part.append('<br>options: ' + ', '.join('<code>%s</code> %s' % (
                        html.escape(str(v)), html.escape(k)) for v, k in options))
                part.append('</dd>')
            if d['parameters']:
                part.append('</dl>')
            part.append('<h4>Results</h4><dl>%s</dl>' % ''.join(
                '<dt><b>%s</b></dt><dd>%s</dd>' % (n, rich(t)) for n, t in results(d)))
            facts = ['%s.py, %s.json' % (d['file'], d['file'])]
            if d['env']:
                facts.append('runs in: ' + d['env'].replace('`', ''))
            part.append('<h4>Implementation</h4><p>%s</p><code class="sig">%s</code>' % (
                html.escape('; '.join(facts)), html.escape(d['signature'])))
            if sources(d['file']):
                part.append('<h4>Sources</h4>' + bibliography(sources(d['file'])))
            part.append('</section>')
            body.append(''.join(part))
    total = sum(map(len, sections.values()))
    script = ('const q=document.querySelector("input");q.oninput=()=>document.querySelectorAll("section").forEach('
              's=>{const h=!s.textContent.toLowerCase().includes(q.value.toLowerCase());s.hidden=h;'
              'document.querySelector(`nav a[href="#${s.id}"]`).hidden=h;'
              'document.querySelector(`nav a[href="#${s.id}"]`).style.display=h?"none":""})')
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width"><title>Operator reference</title><style>%s</style></head>'
            '<body><nav><input type="search" aria-label="Search operators" placeholder="Search">%s</nav>'
            '<main><h1>Operator reference</h1><p>%d operators. The number in front of each name is its place in the '
            'Custom Transforms menu of Tomviz.</p>%s</main><script>%s</script></body></html>\n'
            % (STYLE, ''.join(nav), total, ''.join(body), script))


def build():
    sections, missing = read()
    if missing:
        sys.exit('No text in docs/operator_notes.py, or no text or picture in '
                 'docs/operator_background.py and docs/images, for: ' + ', '.join(missing))
    out = {}
    for folder, title in FOLDERS.items():
        out['operators/%s.md' % folder] = '# %s\n\nThis category contains %d operator(s).\n\n%s\n' % (
            title, len(sections[folder]), '\n'.join(map(markdown, sections[folder])))
    index = ['# Operators Reference', '', 'Operators for aligning, reconstructing and segmenting '
             'tomography data in Tomviz.', '',
             '**Total operators:** %d' % sum(map(len, sections.values())), '', '## Categories', '']
    index += ['- [**%s**](%s.md): %d operator(s)' % (t, f, len(sections[f]))
              for f, t in FOLDERS.items()]
    index += ['', 'New to tomography? Start with the [background](../background.md).', '',
              '```{toctree}', '---', 'maxdepth: 2', '---', *FOLDERS, '```', '']
    out['operators/index.md'] = '\n'.join(index)
    out['background.md'] = '# How tomography works\n\n%s\n\n## Further reading\n\n%s\n' % (
        '\n\n'.join('## %s\n\n%s' % (title, story(items, '')) for title, items in BACKGROUND),
        '\n'.join('- %s. [%s](%s)' % (*REFERENCES[k], link(REFERENCES[k][1]))
                  for k in BACKGROUND_SOURCES))
    out['index.md'] = ('# Tomviz-HXN-Functions\n\n```{toctree}\n---\nmaxdepth: 2\n---\n'
                       'background\noperators/index\n```\n')
    out['conf.py'] = ("project = 'Tomviz-HXN-Functions'\nextensions = ['myst_parser']\n"
                      "myst_enable_extensions = ['colon_fence', 'deflist', 'dollarmath']\n"
                      "html_theme = 'sphinx_rtd_theme'\nexclude_patterns = ['operator_notes.py', 'operator_background.py']\n")
    out['operators.html'] = webpage(sections)
    return out


def main():
    stale = []
    texts = [q for items in [*HOW.values(), *(t for _, t in BACKGROUND)] for q in items]
    if '--check' in sys.argv:
        stale += [equation(q) for q in texts if q.startswith('$$')
                  and not (DOCS / equation(q)).is_file()]
        stale += [q[1:].split('|')[0] for q in texts if q.startswith('!')
                  and not picture(q[1:].split('|')[0]).is_file()]
    else:
        draw_equations(texts)
        used = {DOCS / equation(q) for q in texts if q.startswith('$$')}
        for old in set((DOCS / 'images' / 'eq').glob('*.svg')) - used:
            old.unlink()
    for name, text in build().items():
        path = DOCS / name
        if not path.is_file() or path.read_text(encoding='utf-8') != text:
            stale.append(name)
            if '--check' not in sys.argv:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding='utf-8')
    if '--check' in sys.argv and stale:
        sys.exit('Run make_docs.py again. Out of date: ' + ', '.join(stale))
    print('Up to date' if not stale else 'Wrote ' + ', '.join(stale))


if __name__ == '__main__':
    main()
