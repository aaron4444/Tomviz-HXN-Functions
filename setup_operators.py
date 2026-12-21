"""Make the operators in this repo runnable on this machine.

Copies every operator into local-operators/ (ignored by git) and fills in the
machine-specific parts of its json:
  - tomviz_pipeline_env: the pixi environment the operator runs in
  - code_dir default: this checkout's tomo_recon folder
The originals are never changed. Rerun after pulling or editing an operator.

    python setup_operators.py
    python setup_operators.py --tomobar-env /path/to/env --pfitre-env /path/to/env
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Operators from the repo's top folder and the pixi env each runs in.
# None = Tomviz's own Python.
TOP_LEVEL = {
    'tomobar_slab2': 'tomobar',
    'PFITRE_150': 'pfitre',
    'PFITRE_2d_centers': 'pfitre',
    'mask_above_threshold': 'pfitre',
    'transpose': None,
}
# hxn_functions run in the tomobar env, except these. None = Tomviz's own Python.
HXN_EXCEPTIONS = {'ReconstructPFITRE': 'pfitre', 'NormalizeProjections': None,
                  'MLLStageFix': None}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('tomobar', 'pfitre'):
        parser.add_argument('--%s-env' % name, type=Path,
                            default=ROOT / 'envs' / name / '.pixi' / 'envs' / 'default')
    parser.add_argument('--out', type=Path, default=ROOT / 'local-operators')
    args = parser.parse_args()
    envs = {'tomobar': args.tomobar_env.absolute(), 'pfitre': args.pfitre_env.absolute()}

    jobs = [(ROOT / (name + '.json'), env) for name, env in TOP_LEVEL.items()]
    jobs += [(path, HXN_EXCEPTIONS.get(path.stem, 'tomobar'))
             for path in sorted((ROOT / 'hxn_functions').glob('*.json'))]

    args.out.mkdir(parents=True, exist_ok=True)
    for source, env in jobs:
        spec = json.loads(source.read_text(encoding='utf-8'))
        if env is not None:
            spec['tomviz_pipeline_env'] = str(envs[env])
        for parameter in spec.get('parameters', []):
            if parameter['name'] == 'code_dir':
                parameter['default'] = str(ROOT / 'tomo_recon')
        (args.out / source.name).write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
        shutil.copy2(source.with_suffix('.py'), args.out)
        print('%-26s %s' % (source.stem, env or 'Tomviz Python'))

    for name, path in envs.items():
        if not path.is_dir():
            print('WARNING: %s env not found: %s\n  run "pixi install" in envs/%s, or pass --%s-env'
                  % (name, path, name, name))
    print('\nStart Tomviz with TOMVIZ_CUSTOM_TRANSFORMS_PATH=%s' % args.out.absolute())


if __name__ == '__main__':
    main()
