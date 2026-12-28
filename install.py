"""Set up the operators on a new machine: environments, model code, weights, operators.

Normally started by install.bat (Windows) or install.sh (Linux), which provide Python
through pixi. Everything already present is kept, so it can be run again at any time.

    install.bat                             everything
    install.bat --envs tomobar              only what most operators need
    install.bat --weights D:\\my\\weights     use a weights folder you already have
    install.bat --check                     only show what is missing

The environments are installed from the pixi.lock files in envs/, so every machine gets the
same package versions. They need about 38 GB and an NVIDIA GPU.
"""
import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENVS = ('tomobar', 'pfitre', 'sam', 'segment', 'nafnet', 'scunet')

# Environment or model -> (repository, tested commit)
CODE = {
    'pfitre': ('https://github.com/chonghangzhao/PFITRE',
               '337b5147e15f3e24abb7aca0e2b2535b23d410dd'),
    'dolce': ('https://github.com/wustl-cig/DOLCE',
              'e71a2f04283d3a1675f59e141ff59acfefe0d189'),
    'nafnet': ('https://github.com/megvii-research/NAFNet',
               '2b4af71ebe098a92a75910c233a3965a3e93ede4'),
    'scunet': ('https://github.com/cszn/SCUNet',
               '52e440a80a655b01e0b41e9dd9bfe599bc11625e'),
}
CODE_FOLDER = {'pfitre': 'PFITRE', 'dolce': 'DOLCE', 'nafnet': 'NAFNet', 'scunet': 'SCUNet'}

# Weights folder -> (files, page to get them from). Only those in DIRECT are downloaded.
KAIR = 'https://github.com/cszn/KAIR/releases/download/v1.0/'
ULTRALYTICS = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/'
WEIGHTS = {
    'pfitre': (['ckpt_PFITRE.pth'], 'https://github.com/chonghangzhao/PFITRE (link in the README)'),
    'dolce': (['model512_all.pt'], 'https://github.com/wustl-cig/DOLCE (link in the README)'),
    'sam': (['sam3.pt'], 'https://huggingface.co/facebook/sam3 (request access first)'),
    'segment': (['FastSAM-x.pt', 'FastSAM-s.pt'], ULTRALYTICS),
    'nafnet': (['NAFNet-SIDD-width32.pth', 'NAFNet-SIDD-width64.pth', 'NAFNet-GoPro-width32.pth',
                'NAFNet-GoPro-width64.pth'],
               'https://github.com/megvii-research/NAFNet (links in the README)'),
    'scunet': (['scunet_gray_15.pth', 'scunet_gray_25.pth', 'scunet_gray_50.pth',
                'scunet_color_real_psnr.pth'], KAIR),
}
WEIGHTS_FOLDER = {'sam': 'sam3', 'segment': 'fastsam'}
DIRECT = {'scunet': KAIR, 'segment': ULTRALYTICS}


def run(*command, cwd=None):
    print('>', ' '.join(str(c) for c in command), flush=True)
    return subprocess.run([str(c) for c in command], cwd=cwd).returncode == 0


def python_of(env):
    base = env / '.pixi' / 'envs' / 'default'
    return base / ('python.exe' if os.name == 'nt' else 'bin/python')


def download(url, target):
    print('  downloading', url, flush=True)
    part = target.with_name(target.name + '.part')
    try:
        with urllib.request.urlopen(url, timeout=60) as source, open(part, 'wb') as out:
            shutil.copyfileobj(source, out, 1 << 20)
            size = source.headers.get('Content-Length')
        if size and part.stat().st_size != int(size):
            raise OSError('incomplete download')
        part.replace(target)
        return True
    except OSError as exc:
        print('  failed: %s' % exc)
        part.unlink(missing_ok=True)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--envs', nargs='+', choices=ENVS, default=list(ENVS), metavar='NAME',
                        help='environments to install: %s (default: all)' % ', '.join(ENVS))
    parser.add_argument('--envs-dir', type=Path, default=ROOT / 'envs',
                        help='where the environments go, e.g. another drive (default: envs/)')
    parser.add_argument('--models', type=Path, default=ROOT.parent,
                        help='folder for the PFITRE, DOLCE, NAFNet and SCUNet code '
                             '(default: next to this repository)')
    parser.add_argument('--weights', type=Path,
                        help='weights folder (default: "weights" in the --models folder)')
    parser.add_argument('--check', action='store_true', help='change nothing, list what is missing')
    args = parser.parse_args()
    envs_dir, models = args.envs_dir.absolute(), args.models.absolute()
    weights = (args.weights or models / 'weights').absolute()
    failed, todo = [], []
    models_used = args.envs + (['dolce'] if 'pfitre' in args.envs else [])   # runs in its environment

    pixi = shutil.which('pixi')
    if not args.check and pixi is None:
        sys.exit('pixi was not found. Install it from https://pixi.sh and try again.')

    print('\n== Environments')
    for name in args.envs:
        env = envs_dir / name
        if args.check:
            ok = python_of(env).exists()
            print('  %-8s %s' % (name, 'installed' if ok else 'MISSING'))
            if not ok:
                failed.append('environment ' + name)
            continue
        if env != ROOT / 'envs' / name:
            env.mkdir(parents=True, exist_ok=True)
            for file in ('pixi.toml', 'pixi.lock'):
                shutil.copyfile(ROOT / 'envs' / name / file, env / file)
        # --locked: exactly the tested versions, or an error.
        if not run(pixi, 'install', '--locked', '--manifest-path', env / 'pixi.toml'):
            failed.append('environment ' + name)

    print('\n== Model code')
    code = {}
    for name in (n for n in models_used if n in CODE):
        url, commit = CODE[name]
        folder = models / CODE_FOLDER[name]
        if folder.is_dir() and any(folder.iterdir()):
            print('  %-8s %s (kept as it is)' % (name, folder))
        elif args.check:
            print('  %-8s MISSING' % name)
            failed.append('code ' + name)
            continue
        elif shutil.which('git') is None:
            todo.append('Install git and run this again, or clone %s to %s' % (url, folder))
            continue
        elif not (run('git', 'clone', url, folder)
                  and run('git', '-c', 'advice.detachedHead=false', 'checkout', commit, cwd=folder)):
            failed.append('code ' + name)
            continue
        code[name] = folder

    print('\n== Weights in %s' % weights)
    wanted = [n for n in models_used if n in WEIGHTS]
    for name in wanted:
        files, page = WEIGHTS[name]
        folder = weights / WEIGHTS_FOLDER.get(name, name)
        missing = [f for f in files if not (folder / f).is_file()]
        if missing and name in DIRECT and not args.check:
            folder.mkdir(parents=True, exist_ok=True)
            missing = [f for f in missing if not download(DIRECT[name] + f, folder / f)]
        print('  %-8s %s' % (name, 'MISSING: ' + ', '.join(missing) if missing else 'complete'))
        if missing:
            todo.append('Put %s in %s\n      from %s' % (', '.join(missing), folder, page))

    if not args.check:
        print('\n== Operators')
        command = [sys.executable, ROOT / 'setup_operators.py', '--weights-dir', weights]
        for name in ENVS:
            command += ['--%s-env' % name, envs_dir / name / '.pixi' / 'envs' / 'default']
        for name, folder in code.items():
            command += ['--%s-dir' % name, folder]
        if not run(*command):
            failed.append('operators')
        if 'tomobar' in args.envs and python_of(envs_dir / 'tomobar').exists():
            print('\n== GPU test')
            if not run(pixi, 'run', '--locked', '--manifest-path', envs_dir / 'tomobar' / 'pixi.toml',
                       'python', ROOT / 'envs' / 'tomobar' / 'test_gpu.py'):
                failed.append('GPU test (is an NVIDIA driver installed?)')

    print('\n== Result')
    for item in failed:
        print('  %s: %s' % ('MISSING' if args.check else 'FAILED', item))
    for item in todo:
        print('  To do by hand: ' + item)
    if not failed and not todo:
        print('  Everything is in place.')
    print('  Tomviz itself is not installed by this script: https://github.com/OpenChemistry/tomviz/releases')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
