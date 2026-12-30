"""Routing counts remain exact across padding, accumulation and resumed writes."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from looped_moe.model import LoopedMoE
from looped_moe.experiments.routing_history import RoutingHistory
from looped_moe.experiments.plot_routing_history import render


class RoutingHistoryTest(unittest.TestCase):
    def test_mask_accumulation_resume_and_plots(self):
        model = LoopedMoE(vocab_size=32, context_len=3, seq_len=3, num_layers=1,
                         d=8, num_heads=2, mlp_dim=32, num_experts=4,
                         active_experts=2, num_loops=2, execution_schedule=['AM', 'A'])
        with tempfile.TemporaryDirectory() as directory:
            history = RoutingHistory(model, ['a', 'b', 'absent'], directory)
            history.begin('cpu')
            valid = torch.tensor([[True, True, False], [True, False, False]])
            domains = torch.tensor([0, 1])
            expected = torch.zeros(3, 4, dtype=torch.int64)
            for _ in range(2):
                history.batch(domains, valid)
                out = model(torch.tensor([[1, 2, 3], [4, 5, 6]]), valid_mask=valid, return_router=True)
                history.detach()
                for d in range(2):
                    expected[d] += torch.bincount(out.selections[0][d][valid[d]].flatten(), minlength=4)
                history.batch_loss(torch.ones(2, 3))
            history.write(1, 6)
            path = Path(directory) / 'routing_history.jsonl'
            row = json.loads(path.read_text())
            self.assertEqual(row['valid_tokens'], [4, 2, 0])
            self.assertEqual(row['lm_loss_sum'], [4, 2, 0])
            self.assertEqual(torch.tensor(row['selection_count'])[:, 0].tolist(), expected.tolist())
            self.assertEqual(row['executed_depths'], [True, False])
            self.assertEqual(torch.tensor(row['selection_count'])[:, 1].sum().item(), 0)
            for d, n in enumerate(row['valid_tokens']):
                self.assertAlmostEqual(sum(row['router_probability_sum'][d][0]), n, places=5)
            with path.open('a') as stream:
                stream.write(json.dumps({**row, 'step': 2}) + '\n' + '{"step":')
            RoutingHistory(model, ['a', 'b', 'absent'], directory, resume_step=1)
            self.assertEqual(len(path.read_text().splitlines()), 1)
            output = render(directory)
            self.assertEqual(len(list(output.glob('*.png'))), 3)
            self.assertTrue((output / 'expert_timeseries.csv').exists())


if __name__ == '__main__':
    unittest.main()
