"""Archived resume imports survive a preloaded package and a symlinked volume."""
import ast
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

from looped_moe.replication import RuntimeBudget


class CapacityContinuationTest(unittest.TestCase):
    def test_archived_import_replaces_cached_uploaded_package(self):
        tree=ast.parse(Path('cloud/continue_capacity.py').read_text())
        helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='archived_imports')
        script='import sys\nfrom pathlib import Path\nimport tempfile\n'+ast.unparse(helper)+'\n'
        script+=textwrap.dedent('''
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                uploaded=root/'uploaded/looped_moe'
                archived=root/'real/source/looped_moe'
                uploaded.mkdir(parents=True)
                archived.mkdir(parents=True)
                (root/'alias').symlink_to(root/'real',target_is_directory=True)
                for folder,value in [(uploaded,'uploaded'),(archived,'archived')]:
                    (folder/'__init__.py').write_text('')
                    (folder/'train.py').write_text('def run(): return '+repr(value))
                sys.path.insert(0,str(root/'uploaded'))
                import looped_moe.train
                assert looped_moe.train.run()=='uploaded'
                STUDY=root/'alias'
                run=archived_imports()
                assert run()=='archived'
        ''')
        result=subprocess.run([sys.executable,'-c',script],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_allowance_admits_all_five_full_gpu_timeouts(self):
        tree=ast.parse(Path('cloud/continue_capacity.py').read_text())
        names={'NAMES','TARGET','ALLOWANCE','HARD','SOFT'}
        settings={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names}
        self.assertEqual(settings['TARGET'],1000)
        self.assertLess(settings['SOFT'],settings['HARD'])
        ledger=RuntimeBudget(settings['ALLOWANCE'],.00095,.35,60)
        for _ in settings['NAMES']:
            self.assertTrue(ledger.can_start(settings['HARD']))
            ledger.charge(settings['HARD']+60)
        self.assertLess(2.7+settings['ALLOWANCE'],50)


if __name__=='__main__':
    unittest.main()
