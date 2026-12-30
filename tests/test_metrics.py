"""Cross-entropy must use target-token denominators, including historical logs."""
import json
from pathlib import Path
import tempfile
import unittest

from looped_moe.metrics import read_metrics,validation_loss


class ValidationMetricTest(unittest.TestCase):
    def test_unequal_domains_are_token_weighted(self):
        row={'validation/bpb':1.2,'validation/a/loss':2.,'validation/b/loss':5.,
             'validation/a/tokens':30,'validation/b/tokens':10}
        self.assertEqual(validation_loss(row),2.75)
        self.assertNotEqual(validation_loss(row),row['validation/bpb'])

    def test_bpb_alone_cannot_be_relabelled(self):
        with self.assertRaises(ValueError):validation_loss({'validation/bpb':1.2})
        with self.assertRaises(ValueError):validation_loss({'validation/a/loss':2.})

    def test_legacy_config_counts_recover_loss_without_rewriting_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config={'data':{'validation_tokens_per_domain':16,'sources':[{'domain':'a'},{'domain':'b'}]}}
            (root/'config.json').write_text(json.dumps(config))
            path=root/'metrics.jsonl';original=json.dumps({'optimizer_step':100,'validation/bpb':1.,'validation/a/loss':2.,'validation/b/loss':4.})+'\n'
            path.write_text(original)
            self.assertEqual(read_metrics(path)[0]['validation/loss'],3.)
            self.assertEqual(path.read_text(),original)

    def test_native_loss_does_not_require_byte_metric(self):
        self.assertEqual(validation_loss({'validation/loss':2.5}),2.5)


if __name__=='__main__':unittest.main()
