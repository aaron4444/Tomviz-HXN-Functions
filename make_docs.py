"""Write the operator reference (docs/) from the operators' .json files.

Same layout as the operator reference of Tomviz (https://tomviz.readthedocs.io): Markdown for
Sphinx with MyST. docs/operators.html has the same content for reading without Sphinx.
Run it again after changing an operator:

    python make_docs.py [--check]
"""
import ast
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / 'docs'
sys.path.insert(0, str(DOCS))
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
    return {name: env or 'the Python of Tomviz' for folder in ast.literal_eval(tree.value).values()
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
            if path.stem not in USAGE:
                missing.append(path.stem)
            rows.append(d)
        sections[folder] = sorted(rows, key=lambda d: [int(q) if q.isdigit() else q for q in
                                                       re.split(r'(\d+)', d['label'])])
    return sections, missing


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
    lines += [':::{method} ' + d['signature'], ':::', 'How to use', ': ' + USAGE.get(d['file'], ''), '']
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
        lines += [': - **Environment:** %s' % d['env'], '']
    if d.get('preview'):
        lines += [': - **Panel:** %s' % ', '.join(a.get('label', a['name'])
                                                  for a in d['preview']['actions']), '']
    return '\n'.join(lines + [':::'])


STYLE = '''
body{font:16px/1.55 system-ui,sans-serif;margin:0;color:#1d2329;background:#fff;display:grid;grid-template-columns:300px minmax(0,1fr)}
nav{position:sticky;top:0;height:100vh;overflow:auto;box-sizing:border-box;padding:20px;background:#f3f5f7;font-size:14px}
nav a{display:block;padding:3px 0;color:inherit;text-decoration:none}nav a:hover{text-decoration:underline}nav b{display:block;margin:14px 0 4px}
main{padding:28px 40px 100px;max-width:900px}h1{margin-top:0}h2{margin-top:56px}section{margin:32px 0;padding-top:20px;border-top:1px solid #d5d9de}
h3{margin:0 0 6px;font-size:19px}h4{margin:16px 0 4px}code{background:#eef1f4;padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
.sig{display:block;padding:8px 10px;margin:10px 0;font-size:13px}dt{margin-top:10px}dd{margin:0 0 0 20px;color:#48515b;font-size:15px}input{width:100%;box-sizing:border-box;font:inherit;padding:6px}
@media(max-width:800px){body{display:block}nav{position:static;height:auto}main{padding:20px}}
@media(prefers-color-scheme:dark){body{background:#15191e;color:#e6eaee}nav{background:#1f242a}code{background:#2a3038}section{border-color:#3a4048}dd{color:#a9b3bd}}
'''


def rich(text):
    text = html.escape(str(text), quote=False)
    return re.sub(r'`([^`]*)`', r'<code>\1</code>', text)


def webpage(sections):
    nav, body = [], []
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
                facts.append('environment: ' + d['env'])
            if d.get('preview'):
                facts.append('panel: ' + ', '.join(a.get('label', a['name'])
                                                  for a in d['preview']['actions']))
            part.append('<h4>Implementation</h4><p>%s</p><code class="sig">%s</code></section>' % (
                html.escape('; '.join(facts)), html.escape(d['signature'])))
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
        sys.exit('docs/operator_notes.py says nothing about: ' + ', '.join(missing))
    out = {}
    for folder, title in FOLDERS.items():
        out['operators/%s.md' % folder] = '# %s\n\nThis category contains %d operator(s).\n\n%s\n' % (
            title, len(sections[folder]), '\n'.join(map(markdown, sections[folder])))
    index = ['# Operators Reference', '', 'Operators for aligning, reconstructing and segmenting '
             'tomography data in Tomviz.', '',
             '**Total operators:** %d' % sum(map(len, sections.values())), '', '## Categories', '']
    index += ['- [**%s**](%s.md): %d operator(s)' % (t, f, len(sections[f]))
              for f, t in FOLDERS.items()]
    index += ['', '```{toctree}', '---', 'maxdepth: 2', '---', *FOLDERS, '```', '']
    out['operators/index.md'] = '\n'.join(index)
    out['index.md'] = ('# Tomviz-HXN-Functions\n\n```{toctree}\n---\nmaxdepth: 2\n---\n'
                       'operators/index\n```\n')
    out['conf.py'] = ("project = 'Tomviz-HXN-Functions'\nextensions = ['myst_parser']\n"
                      "myst_enable_extensions = ['colon_fence', 'deflist']\n"
                      "html_theme = 'sphinx_rtd_theme'\nexclude_patterns = ['operator_notes.py']\n")
    out['operators.html'] = webpage(sections)
    return out


def main():
    stale = []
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
