"""Open Claude Code in this repository with a copy of the data and a question.

It starts the user's own, unmodified Claude Code. Sign-in happens there, with Anthropic;
nothing about the account passes through Tomviz."""
import datetime
import os
import shutil
import subprocess
import sys
from pathlib import Path

import tomviz.nodes

INSTALL = 'https://code.claude.com/docs/en/setup'


def find_claude(given=''):
    if given.strip():
        if not Path(given.strip()).is_file():
            raise ValueError('Claude Code was not found at %s' % given)
        return given.strip()
    usual = Path.home() / '.local' / 'bin' / ('claude.exe' if os.name == 'nt' else 'claude')
    return shutil.which('claude') or (str(usual) if usual.is_file() else None)


def open_terminal(command, folder):
    """Run the command in a new terminal window."""
    if os.name == 'nt':
        subprocess.Popen(command, cwd=folder, creationflags=subprocess.CREATE_NEW_CONSOLE)
        return
    import shlex
    line = 'cd %s && %s' % (shlex.quote(folder), shlex.join(command))
    if sys.platform == 'darwin':
        text = line.replace('\\', '\\\\').replace('"', '\\"')
        subprocess.Popen(['osascript', '-e', 'tell application "Terminal" to do script "%s"' % text,
                          '-e', 'tell application "Terminal" to activate'])
        return
    for name, option in (('x-terminal-emulator', '-e'), ('gnome-terminal', '--'),
                         ('konsole', '-e'), ('xterm', '-e')):
        if shutil.which(name):
            subprocess.Popen([name, option, 'sh', '-c', line], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
    raise RuntimeError('No terminal program was found. Run this in a terminal:\n' + line)


def write_request(folder, data, question):
    from tomviz_pipeline.io.emd import _write_emd
    angles = data.tilt_angles
    axis = data.tilt_axis
    if angles is not None and axis is None:
        data.tilt_axis = 2      # otherwise the file gets the axes in another order
    try:
        _write_emd(str(folder / 'data.emd'), data)
    finally:
        data.tilt_axis = axis
    lines = ['# Request from Tomviz', '', question.strip() or
             'No question was given. Inspect the data, say what it is, and ask what is wanted.',
             '', '# Data', '',
             '- `data.emd` in this folder, a copy of the data at this point of the pipeline',
             '- Arrays: %s (active: %s)' % (', '.join(data.scalars_names), data.active_name),
             '- Size %s, voxels %s' % (tuple(data.active_scalars.shape), data.spacing)]
    if angles is not None and len(angles):
        lines.append('- Tilt series: %d tilts, %g to %g degrees' % (
            len(angles), min(angles), max(angles)))
    lines += ['', '# Results', '',
              'Save results in this folder: volumes as .emd, and the steps as a .tvsm pipeline that '
              'can be opened in Tomviz with File > Load State. Tell the user which file to open.']
    (folder / 'request.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


class OpenAssistant(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', question='', work_dir='', claude_file=''):
        repo = Path(code_dir).parent
        if not code_dir or not (repo / '.claude/skills/tomography/SKILL.md').is_file():
            raise ValueError('Set "Code folder" to the tomo_recon folder of '
                             'Tomviz-HXN-Functions')
        claude = find_claude(claude_file)
        data = next(iter(inputs.values()))
        base = Path(work_dir) if work_dir.strip() else Path.home() / 'tomography-assistant'
        folder = base / datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        folder.mkdir(parents=True)
        write_request(folder, data, question)
        print('Saved the data and the question in %s' % folder)
        prompt = '/tomography Read request.md in "%s" and start.' % folder.as_posix()
        if claude is None:
            raise RuntimeError(
                'Claude Code is not installed (%s). Install it and run this again, or open the '
                'folder %s in the Code tab of the Claude desktop app and enter:\n%s'
                % (INSTALL, repo, prompt))
        open_terminal([claude, '--add-dir', str(folder), '--', prompt], str(repo))
        print('Opened Claude Code in a new window. The first time, it asks you to sign in.')
        return {'volume': data}
