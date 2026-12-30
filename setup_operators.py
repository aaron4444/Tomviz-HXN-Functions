"""Make the operators in this repo runnable on this machine, for Tomviz as released (3.1.1).

Copies the operators from alignment/, reconstruction/ and the other folders into
local-operators/ (ignored by git; one flat folder, because Tomviz does not look in
subfolders) and fills in the machine-specific parts of its json:
  - tomviz_pipeline_env: the pixi environment the operator runs in. Most operators run in
    Tomviz's own Python and need none. Those that need an environment that is not
    installed are left out, so that everything in the menu works
  - code_dir default: this checkout's tomo_recon folder
  - the PFITRE, DOLCE, NAFNet and SCUNet code folders and the weights folder, if given
The panels of the operators need another Tomviz, so they are left out of the copies.
On Windows it also adds a file to each environment, without which Tomviz 3.1.1 cannot
start them. The originals are never changed. Rerun after pulling or editing an operator.

    python setup_operators.py
    python setup_operators.py --no-envs          only what runs in Tomviz's own Python
    python setup_operators.py --tomobar-env /path/to/env --pfitre-env /path/to/env
    python setup_operators.py --pfitre-dir /path/to/PFITRE --weights-dir /path/to/weights
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ENVS = ('tomobar', 'pfitre', 'sam', 'segment', 'nafnet', 'scunet')

# Folder -> operators and the pixi env each runs in. None = Tomviz's own Python.
# 'env?' = Tomviz's own Python as well, but faster, on the GPU, in that env if it is installed.
OPERATORS = {
    'preprocessing': {
        'NormalizeProjections': None,
        'NormalizeFrameSums': None,
        'CleanTiltSeries': None,
        'SelfAbsorption': 'tomobar',
        'ProbeDeconvolution': 'tomobar',
        'FuseModalities': 'tomobar?',
        'FuseHAADF': 'tomobar?',
        'SparseInpainting': 'tomobar?',
        'DiffusionFusion': 'pfitre',
        'NAFNetRestore': 'nafnet',
        'SCUNetDenoise': 'scunet',
        'transpose': None,
    },
    'alignment': {
        'MLLStageFix': None,
        'AlignCoMCrossCorrelation': None,
        'AlignTomographyStack': 'tomobar',
        'ResampleSavedTransforms': None,
        'GenfireAngularRefinement': None,
        'ProjectionMatching': 'tomobar',
        'FindRotationCenter': None,
        'FindRotationAxis': None,
    },
    'reconstruction': {
        'ReconstructTiltedTV': 'tomobar?',
        'ReconstructRESIRE': 'tomobar?',
        'ReconstructPFITRE': 'pfitre',
        'ReconstructDOLCE': 'pfitre',
        'PFITRE_150': 'pfitre',
        'PFITRE_2d_centers': 'pfitre',
        'tomobar_slab2': 'tomobar',
        'ReconstructToMoBAR': 'tomobar',
        'FuseTomography': 'tomobar',
        'FuseTomographyHAADF': 'tomobar',
    },
    'segmentation': {
        'mask_above_threshold': None,
        'sam3v0': 'sam',
        'SeparateParticles': 'tomobar',
        'LatticePeaks': 'tomobar',
        'BondOrder': 'tomobar',
        'FastSAMSegmentation': 'segment',
        'RandomForestSegmentation': 'segment',
        'PaintSegmentation': 'segment',
        'ElementOverlap': 'tomobar',
        'MaterialsFromXRFAndPhase': 'tomobar',
    },
    'other': {
        'SinogramMetrics': None,
        'ResolutionFSC': None,
        'PowerSpectrumNm': None,
        'BrisqueScore': 'pfitre',
        'OpenOperatorTester': 'tomobar',
        'OpenAssistant': 'tomobar',
    },
}

# Tomviz 3.1.1 starts the environments on Windows without their DLL folders in PATH, and Python
# then crashes. Python runs this line at its start, before anything needs a DLL.
DLL_PATH = """import os, sys; p = sys.prefix; q = [os.path.join(p, *d) for d in ((), ('Library', 'mingw-w64', 'bin'), ('Library', 'usr', 'bin'), ('Library', 'bin'), ('Scripts',), ('bin',))]; old = os.environ.get('PATH', '').split(os.pathsep); os.environ['PATH'] = os.pathsep.join([d for d in q if d not in old] + old); os.environ.setdefault('CONDA_PREFIX', p)
"""


def fix_dll_path(env):
    folder = env / 'Lib' / 'site-packages'
    file = folder / 'tomviz_dll_path.pth'
    if os.name == 'nt' and folder.is_dir() and not (
            file.exists() and file.read_text(encoding='utf-8') == DLL_PATH):
        file.write_text(DLL_PATH, encoding='utf-8')
        print('Added %s, so that Tomviz can start this environment' % file)


# Path written into PFITRE_150.py and PFITRE_2d_centers.py for the beamline machines.
BEAMLINE_PFITRE = '/nsls2/data/hxn/legacy/home/home/amichelson/PFITRE-main'


def sam_checkpoint(folder):
    """The checkpoint in the folder: sam3.pt, or the newest other .pt file, such as a fine-tuned one."""
    default = folder / 'sam3.pt'
    others = sorted(folder.glob('*.pt'), key=lambda p: p.stat().st_mtime)
    return default if default.is_file() or not others else others[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--no-envs', action='store_true',
                        help="only the operators that run in Tomviz's own Python")
    for name in ENVS:
        parser.add_argument('--%s-env' % name, type=Path,
                            default=ROOT / 'envs' / name / '.pixi' / 'envs' / 'default')
    parser.add_argument('--pfitre-dir', type=Path, help='clone of chonghangzhao/PFITRE')
    parser.add_argument('--dolce-dir', type=Path, help='clone of wustl-cig/DOLCE')
    parser.add_argument('--nafnet-dir', type=Path, help='clone of megvii-research/NAFNet')
    parser.add_argument('--scunet-dir', type=Path, help='clone of cszn/SCUNet')
    parser.add_argument('--weights-dir', type=Path,
                        help='folder with pfitre/, dolce/, sam3/, fastsam/, nafnet/ and scunet/ inside')
    parser.add_argument('--out', type=Path, default=ROOT / 'local-operators')
    args = parser.parse_args()
    envs = {name: getattr(args, name + '_env').absolute() for name in ENVS}
    ready = {name for name, path in envs.items() if path.is_dir() and not args.no_envs}
    for name in ready:
        fix_dll_path(envs[name])

    defaults = {'code_dir': ROOT / 'tomo_recon'}
    code_paths = {}
    defaults['model_dir'] = ROOT / 'weights' / 'fusion'          # comes with the repository
    if args.weights_dir:
        weights = args.weights_dir.absolute()
        defaults['ckpt'] = sam_checkpoint(weights / 'sam3')
        defaults['fastsam_weights'] = weights / 'fastsam'
        defaults['weights_file'] = weights / 'pfitre' / 'ckpt_PFITRE.pth'
        defaults['dolce_weights'] = weights / 'dolce' / 'model512_all.pt'
        code_paths[BEAMLINE_PFITRE + '/ckpt_PFITRE.pth'] = defaults['weights_file']
    for name in ('dolce', 'nafnet', 'scunet'):
        if getattr(args, name + '_dir'):
            defaults[name + '_dir'] = getattr(args, name + '_dir').absolute()
    if args.pfitre_dir:
        defaults['pfitre_dir'] = args.pfitre_dir.absolute()
        code_paths[BEAMLINE_PFITRE] = defaults['pfitre_dir']

    jobs = [(ROOT / folder / (name + '.json'), env)
            for folder, operators in OPERATORS.items() for name, env in operators.items()]

    args.out.mkdir(parents=True, exist_ok=True)
    left_out = {}
    for source, env in jobs:
        if env and env.endswith('?'):
            env = env[:-1] if env[:-1] in ready else None
        if env is not None and env not in ready:
            left_out.setdefault(env, []).append(source.stem)
            for suffix in ('.json', '.py'):
                (args.out / (source.stem + suffix)).unlink(missing_ok=True)
            continue
        spec = json.loads(source.read_text(encoding='utf-8'))
        for key in ('widget', 'preview', 'tomviz_pipeline_env'):
            spec.pop(key, None)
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
        print('%-15s %-26s %s' % (source.parent.name, source.stem, env or 'Tomviz Python'))

    for name, operators in left_out.items():
        print('\nLeft out, because they need the "%s" environment: %s\n'
              '  To add them: install.bat (or sh install.sh) --envs %s'
              % (name, ', '.join(operators), name))
    print('\nStart Tomviz with TOMVIZ_CUSTOM_TRANSFORMS_PATH=%s' % args.out.absolute())


if __name__ == '__main__':
    main()
