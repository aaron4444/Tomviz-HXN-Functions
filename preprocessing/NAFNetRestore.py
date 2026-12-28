"""NAFNet denoising or deblurring (github.com/megvii-research/NAFNet) of an image or stack.

The published networks were trained on colour photographs. Gray images are passed as
three equal channels and the result averaged.
"""
import os
import sys

import tomviz.nodes

# weights file, width, encoder blocks, middle blocks, decoder blocks, local pooling;
# from options/test in the NAFNet repo.
MODELS = [
    ('NAFNet-SIDD-width64', 64, [2, 2, 4, 8], 12, [2, 2, 2, 2], False),
    ('NAFNet-SIDD-width32', 32, [2, 2, 4, 8], 12, [2, 2, 2, 2], False),
    ('NAFNet-GoPro-width64', 64, [1, 1, 1, 28], 1, [1, 1, 1, 1], True),
    ('NAFNet-GoPro-width32', 32, [1, 1, 1, 28], 1, [1, 1, 1, 1], True),
]


def _add_path(folder, label):
    folder = (folder or '').strip()
    if folder:
        if not os.path.isdir(folder):
            raise ValueError('%s folder not found: %s' % (label, folder))
        if folder not in sys.path:
            sys.path.insert(0, folder)


def load_network(nafnet_dir, weights, width, encoder, middle, decoder, local):
    import types
    import torch
    _add_path(nafnet_dir, 'NAFNet')
    # Importing the repo's basicsr package normally loads its whole training code and
    # dependencies. Empty parent packages let the network file load on its own.
    if 'basicsr' not in sys.modules:
        for name in ('basicsr', 'basicsr.models', 'basicsr.models.archs', 'basicsr.utils'):
            package = types.ModuleType(name)
            package.__path__ = [os.path.join(nafnet_dir, *name.split('.'))]
            sys.modules[name] = package
        sys.modules['basicsr.utils'].get_root_logger = None
    from basicsr.models.archs.NAFNet_arch import NAFNet, NAFNetLocal
    net = (NAFNetLocal if local else NAFNet)(
        img_channel=3, width=width, middle_blk_num=middle,
        enc_blk_nums=encoder, dec_blk_nums=decoder)
    state = torch.load(weights, map_location='cpu', weights_only=True)
    net.load_state_dict(state.get('params', state))
    return net



class NAFNetRestore(tomviz.nodes.TransformNode):
    def transform(self, inputs, model=0, axis=2, image_index=-1, strength=1.0,
                  batch_size=4, tile=512, nafnet_dir='', weights_dir='', code_dir=''):
        import torch
        _add_path(code_dir, 'Code')
        import scan_ids
        scan_ids.restore(inputs)
        from image_restoration import restore

        name, width, encoder, middle, decoder, local = MODELS[int(model)]
        weights = os.path.join(weights_dir, name + '.pth')
        if not os.path.isfile(weights):
            raise ValueError('Weights not found: %s' % weights)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net = load_network(nafnet_dir, weights, width, encoder, middle, decoder, local).to(device).eval()
        dataset = inputs['volume']
        images = 1 if int(image_index) >= 0 else dataset.active_scalars.shape[int(axis)]
        print('NAFNetRestore: %s on %s, %d image(s)' % (name, device, images))
        self.progress.maximum = images

        def progress(done, total):
            self.progress.value = done

        result = restore(dataset.active_scalars, net, device, channels=3,
                         axis=int(axis), image_index=int(image_index),
                         strength=float(strength), batch_size=int(batch_size),
                         tile=int(tile), margin=0.25 if local else 0.0,
                         progress=progress, canceled=lambda: self.canceled)
        if result is None:
            return None
        output = dataset.empty_copy()
        for scalars in dataset.scalars_names:
            output.set_scalars(scalars, dataset.scalars(scalars))
        output.set_scalars(dataset.active_name, result)
        output.active_name = dataset.active_name
        return {'volume': output}
