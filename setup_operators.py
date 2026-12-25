"""Make the operators in this repo runnable on this machine.

Copies the operators from alignment/, reconstruction/ and the other folders into
local-operators/ (ignored by git; one flat folder, because Tomviz does not look in
subfolders) and fills in the machine-specific parts of its json:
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

# Folder -> operators and the pixi env each runs in. None = Tomviz's own Python.
# Operators not listed here need the beamline's servers or files.
OPERATORS = {
    'preprocessing': {
        'NormalizeProjections': None,
        'NormalizeFrameSums': 'tomobar',
        'CleanTiltSeries': 'tomobar',
        'SelfAbsorption': 'tomobar',
        'ProbeDeconvolution': 'tomobar',
        'FuseModalities': 'tomobar',
        'FuseHAADF': 'tomobar',
        'SparseInpainting': 'tomobar',
        'DiffusionFusion': 'pfitre',
        'NAFNetRestore': 'nafnet',
        'SCUNetDenoise': 'scunet',
        'transpose': None,
    },
    'alignment': {
        'MLLStageFix': None,
        'AlignCoMCrossCorrelation': 'tomobar',
        'AlignTomographyStack': 'tomobar',
        'ResampleSavedTransforms': 'tomobar',
        'GenfireAngularRefinement': 'tomobar',
        'ProjectionMatching': 'tomobar',
        'FindRotationCenter': 'tomobar',
        'FindRotationAxis': 'tomobar',
    },
    'reconstruction': {
        'ReconstructTiltedTV': 'tomobar',
        'ReconstructRESIRE': 'tomobar',
        'ReconstructPFITRE': 'pfitre',
        'PFITRE_150': 'pfitre',
        'PFITRE_2d_centers': 'pfitre',
        'tomobar_slab2': 'tomobar',
        'ReconstructToMoBAR': 'tomobar',
        'FuseTomography': 'tomobar',
        'FuseTomographyHAADF': 'tomobar',
    },
    'segmentation': {
        'mask_above_threshold': 'pfitre',
        'sam3v0': 'sam',
        'SeparateParticles': 'tomobar',
        'LatticePeaks': 'tomobar',
        'BondOrder': 'tomobar',
    },
    'other': {
        'SinogramMetrics': 'tomobar',
        'BrisqueScore': 'pfitre',
        'OpenOperatorTester': 'tomobar',
        'OpenAssistant': 'tomobar',
    },
}

# Operators that no longer exist: their generated copies are deleted.
RETIRED = ('MLLStageCorrection',)      # the same as MLLStageFix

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
    defaults['model_dir'] = ROOT / 'weights' / 'fusion'          # comes with the repository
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

    jobs = [(ROOT / folder / (name + '.json'), env)
            for folder, operators in OPERATORS.items() for name, env in operators.items()]

    args.out.mkdir(parents=True, exist_ok=True)
    for name in RETIRED:
        for suffix in ('.json', '.py'):
            (args.out / (name + suffix)).unlink(missing_ok=True)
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
        print('%-15s %-26s %s' % (source.parent.name, source.stem, env or 'Tomviz Python'))

    for name, path in envs.items():
        if not path.is_dir():
            print('WARNING: %s env not found: %s\n  run "pixi install" in envs/%s, or pass --%s-env'
                  % (name, path, name, name))
    print('\nStart Tomviz with TOMVIZ_CUSTOM_TRANSFORMS_PATH=%s' % args.out.absolute())


if __name__ == '__main__':
    main()
