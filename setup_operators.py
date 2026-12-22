"""Make the operators in this repo runnable on this machine.

Copies every operator into local-operators/ (ignored by git) and fills in the
machine-specific parts of its json:
  - tomviz_pipeline_env: the pixi environment the operator runs in
  - code_dir default: this checkout's tomo_recon folder
  - the PFITRE, NAFNet and SCUNet code folders and the weights folder, if given
The originals are never changed. Rerun after pulling or editing an operator.

    python setup_operators.py
    python setup_operators.py --tomobar-env /path/to/env --pfitre-env /path/to/env
    python setup_operators.py --pfitre-dir /path/to/PFITRE --weights-dir /path/to/weights
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ENVS = ('tomobar', 'pfitre', 'sam', 'nafnet', 'scunet')

# Operators from the repo's top folder and the pixi env each runs in.
# None = Tomviz's own Python.
TOP_LEVEL = {
    'tomobar_slab2': 'tomobar',
    'PFITRE_150': 'pfitre',
    'PFITRE_2d_centers': 'pfitre',
    'mask_above_threshold': 'pfitre',
    'transpose': None,
    'sam3v0': 'sam',
}
# hxn_functions run in the tomobar env, except these. None = Tomviz's own Python.
HXN_EXCEPTIONS = {'ReconstructPFITRE': 'pfitre', 'NormalizeProjections': None}

IMAGE_TOOLS = {'NAFNetRestore': 'nafnet', 'SCUNetDenoise': 'scunet', 'BrisqueScore': 'pfitre',
               'MLLStageCorrection': None}

# Path written into PFITRE_150.py and PFITRE_2d_centers.py for the beamline machines.
BEAMLINE_PFITRE = '/nsls2/data/hxn/legacy/home/home/amichelson/PFITRE-main'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ENVS:
        parser.add_argument('--%s-env' % name, type=Path,
                            default=ROOT / 'envs' / name / '.pixi' / 'envs' / 'default')
    parser.add_argument('--pfitre-dir', type=Path, help='clone of chonghangzhao/PFITRE')
    parser.add_argument('--nafnet-dir', type=Path, help='clone of megvii-research/NAFNet')
    parser.add_argument('--scunet-dir', type=Path, help='clone of cszn/SCUNet')
    parser.add_argument('--weights-dir', type=Path,
                        help='folder with pfitre/, sam3/, nafnet/ and scunet/ inside')
    parser.add_argument('--out', type=Path, default=ROOT / 'local-operators')
    args = parser.parse_args()
    envs = {name: getattr(args, name + '_env').absolute() for name in ENVS}

    defaults = {'code_dir': ROOT / 'tomo_recon'}
    code_paths = {}
    if args.weights_dir:
        weights = args.weights_dir.absolute()
        defaults['ckpt'] = weights / 'sam3' / 'sam3.pt'
        defaults['weights_file'] = weights / 'pfitre' / 'ckpt_PFITRE.pth'
        code_paths[BEAMLINE_PFITRE + '/ckpt_PFITRE.pth'] = defaults['weights_file']
    for name in ('nafnet', 'scunet'):
        if getattr(args, name + '_dir'):
            defaults[name + '_dir'] = getattr(args, name + '_dir').absolute()
    if args.pfitre_dir:
        defaults['pfitre_dir'] = args.pfitre_dir.absolute()
        code_paths[BEAMLINE_PFITRE] = defaults['pfitre_dir']

    jobs = [(ROOT / (name + '.json'), env) for name, env in TOP_LEVEL.items()]
    jobs += [(path, HXN_EXCEPTIONS.get(path.stem, 'tomobar'))
             for path in sorted((ROOT / 'hxn_functions').glob('*.json'))]

    jobs += [(ROOT / 'image_tools' / (name + '.json'), env)
             for name, env in IMAGE_TOOLS.items()]

    args.out.mkdir(parents=True, exist_ok=True)
    for source, env in jobs:
        spec = json.loads(source.read_text(encoding='utf-8'))
        if env is not None:
            spec['tomviz_pipeline_env'] = str(envs[env])
        for parameter in spec.get('parameters', []):
            if parameter['name'] in defaults:
                parameter['default'] = str(defaults[parameter['name']])
            if parameter['name'] == 'weights_dir' and args.weights_dir:
                parameter['default'] = str(weights / env)
        (args.out / source.name).write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
        code = source.with_suffix('.py').read_text(encoding='utf-8')
        for old, new in code_paths.items():      # weights file first: it contains the folder
            code = code.replace(old, new.as_posix())
        (args.out / (source.stem + '.py')).write_text(code, encoding='utf-8')
        print('%-26s %s' % (source.stem, env or 'Tomviz Python'))

    for name, path in envs.items():
        if not path.is_dir():
            print('WARNING: %s env not found: %s\n  run "pixi install" in envs/%s, or pass --%s-env'
                  % (name, path, name, name))
    print('\nStart Tomviz with TOMVIZ_CUSTOM_TRANSFORMS_PATH=%s' % args.out.absolute())


if __name__ == '__main__':
    main()
