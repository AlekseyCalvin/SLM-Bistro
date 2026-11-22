"""R1 runtime-update boundary checks without installing packages or loading models."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from .. import runtime_updates as U
from . import build_runtime as B


class RuntimeTests(unittest.TestCase):
    def test_failed_verification_keeps_selection(self):
        with tempfile.TemporaryDirectory() as td:
            selection=Path(td)/'selection.json'
            selection.write_text('{"root":"previous"}')
            before=selection.read_bytes()
            with patch.object(U,'selection_file',return_value=selection), patch.object(B,'verify',side_effect=ValueError('bad runtime')):
                with self.assertRaisesRegex(ValueError,'bad runtime'):U._activate(Path(td)/'broken')
            self.assertEqual(selection.read_bytes(),before)

    def test_update_selects_the_export_built_by_new_builder(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);current=root/'running'
            (current/'app-ui/bin').mkdir(parents=True)
            (current/'app-ui/bin/python').touch()
            staged=root/'updates/slot-a/_export_next'
            seen=[]
            def run(command,env):
                seen.append(command)
                if 'bistro_local.lean.build_runtime' in command:
                    (staged/'app-ui/bin').mkdir(parents=True)
                    (staged/'app-ui/bin/python').touch()
                yield 'build complete'
            def activate(export):
                self.assertEqual(export,staged)
                self.assertTrue((export/'app-ui/bin/python').is_file())
                return {'mlx-vlm':'checked'}
            with patch.dict(U.os.environ,{'BISTRO_LAYER_ROOT':str(current)}), patch.object(U,'selected',return_value=None), \
                 patch.object(U,'_versions',return_value={}), patch.object(U,'_builder',return_value=iter(())), \
                 patch.object(U,'_source',return_value=root/'source'), patch.object(U,'_run',side_effect=run), \
                 patch.object(U,'_activate',side_effect=activate), patch('bistro_local.native.unload'):
                self.assertTrue(any('Replacement verified' in line for line in U.update([],work=str(root/'updates'))))
            self.assertEqual(len(seen),1)

    def test_latest_refreshes_all_layers_in_the_inactive_folder(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);seen=[]
            def run(command,env):
                seen.append((command,env))
                yield 'locked'
            with patch.object(B,'specification',side_effect=lambda path,updates:path),patch.object(U,'_run',side_effect=run):
                list(B.build(work=td,lock_only=True,latest=True))
            command,env=seen[0]
            self.assertEqual(command[command.index('--reset-lock')+1],'*')
            self.assertEqual(Path(env['PDM_CACHE_DIR']),folder/'.cache/pdm')


if __name__=='__main__':unittest.main(verbosity=2)
