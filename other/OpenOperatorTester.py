"""Open the operator tester window (operator_tester.py) with a copy of this data."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import tomviz.nodes


class OpenOperatorTester(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir=''):
        from tomviz_pipeline.io.emd import _write_emd
        script = Path(code_dir).parent / 'operator_tester.py'
        if not code_dir or not script.is_file():
            raise ValueError('Set "Code folder" to the tomo_recon folder of '
                             'Tomviz-HXN-Functions (operator_tester.py is next to it)')
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        import scan_ids
        scan_ids.restore(inputs)
        data = next(iter(inputs.values()))
        # The window deletes this copy once it has loaded it.
        handle, path = tempfile.mkstemp(prefix='operator-tester-', suffix='.emd')
        os.close(handle)
        _write_emd(path, data)
        detached = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                         | subprocess.CREATE_NO_WINDOW) if os.name == 'nt'
                    else dict(start_new_session=True))
        # No shared pipes: Tomviz must not wait for the window to close.
        subprocess.Popen([sys.executable, str(script), path, '--from-tomviz'],
                         cwd=str(script.parent), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **detached)
        print('Opened the operator tester with', ', '.join(data.scalars_names))
        return {'volume': data}
