"""Checkpoint recovery trims only uncommitted tails and keeps original prefixes."""
import ast
import json
from pathlib import Path
import tempfile
import unittest


class CapacityRecoveryTest(unittest.TestCase):
    def helper(self):
        tree=ast.parse(Path('cloud/recover_capacity.py').read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='trim_jsonl')
        namespace={'json':json}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'recovery-helper','exec'),namespace)
        return namespace['trim_jsonl']

    def test_trim_removes_post_checkpoint_records_and_partial_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'history.jsonl'
            path.write_text('\n'.join(json.dumps({'step':s,'value':s*3}) for s in range(1,6))+'\n{"step":')
            self.helper()(path,3)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows,[{'step':s,'value':s*3} for s in range(1,4)])

    def test_trim_preserves_metadata_and_uses_metric_step_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metrics.jsonl'
            rows=[{'note':'header'},{'optimizer_step':200},{'optimizer_step':800},{'optimizer_step':810}]
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            self.helper()(path,800,'optimizer_step')
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()],rows[:3])

    def test_corruption_before_final_line_is_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'history.jsonl'
            original='{"step":1}\ninvalid\n{"step":3}\n';path.write_text(original)
            with self.assertRaises(json.JSONDecodeError):self.helper()(path,2)
            self.assertEqual(path.read_text(),original)


if __name__=='__main__':
    unittest.main()
