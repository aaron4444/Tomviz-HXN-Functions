"""SCUNet denoising (github.com/cszn/SCUNet) of an image or stack.

The gray models each expect one noise level: sigma 15, 25 or 50 on a 0-255 scale.
"""
import os
import sys

import tomviz.nodes

MODELS = [                               # weights file, input channels
    ('scunet_gray_15', 1),
    ('scunet_gray_25', 1),
    ('scunet_gray_50', 1),
    ('scunet_color_real_psnr', 3),
]


def _add_path(folder, label):
    folder = (folder or '').strip()
    if folder:
        if not os.path.isdir(folder):
            raise ValueError('%s folder not found: %s' % (label, folder))
        if folder not in sys.path:
            sys.path.insert(0, folder)


def load_network(scunet_dir, weights, channels):
    import torch
    _add_path(os.path.join(scunet_dir, 'models') if scunet_dir else '', 'SCUNet models')
    from network_scunet import SCUNet
    net = SCUNet(in_nc=channels, config=[4] * 7, dim=64)
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return net



class SCUNetDenoise(tomviz.nodes.TransformNode):
    def transform(self, inputs, model=0, axis=2, image_index=-1, strength=1.0,
                  batch_size=4, tile=512, scunet_dir='', weights_dir='', code_dir=''):
        import torch
        _add_path(code_dir, 'Code')
        import scan_ids
        scan_ids.restore(inputs)
        from image_restoration import restore

        name, channels = MODELS[int(model)]
        weights = os.path.join(weights_dir, name + '.pth')
        if not os.path.isfile(weights):
            raise ValueError('Weights not found: %s' % weights)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net = load_network(scunet_dir, weights, channels).to(device).eval()
        dataset = inputs['volume']
        images = 1 if int(image_index) >= 0 else dataset.active_scalars.shape[int(axis)]
        print('SCUNetDenoise: %s on %s, %d image(s)' % (name, device, images))
        self.progress.maximum = images

        def progress(done, total):
            self.progress.value = done

        result = restore(dataset.active_scalars, net, device, channels=channels,
                         axis=int(axis), image_index=int(image_index),
                         strength=float(strength), batch_size=int(batch_size),
                         tile=int(tile), progress=progress, canceled=lambda: self.canceled)
        if result is None:
            return None
        output = dataset.empty_copy()
        for scalars in dataset.scalars_names:
            output.set_scalars(scalars, dataset.scalars(scalars))
        output.set_scalars(dataset.active_name, result)
        output.active_name = dataset.active_name
        return {'volume': output}
