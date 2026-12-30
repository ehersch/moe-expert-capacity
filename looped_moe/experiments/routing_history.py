"""Exact, valid-target routing aggregates from each training optimizer step."""
import json
from pathlib import Path

import torch


class RoutingHistory:
    def __init__(self, model, domains, output, resume_step=None):
        self.model = model
        self.path = Path(output) / 'routing_history.jsonl'
        self.domains = domains
        self.modules = [(i, m) for i, m in model.routing_modules() if m.num_experts > 1]
        self.depths = model.effective_depth
        self.experts = self.modules[0][1].num_experts if self.modules else 0
        # Discard diagnostics beyond the checkpoint after interruption, before appending.
        if resume_step is None:
            self.path.write_text('')
        elif self.path.exists():
            retained = []
            for line in self.path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # A final interrupted write is not a completed measurement.
                if row['step'] <= resume_step:
                    retained.append(line)
            self.path.write_text(''.join(line + '\n' for line in retained))
        metadata = dict(schema_version=1, domains=domains,
                        axes=['domain', 'effective_depth', 'expert'],
                        banks=[dict(layer=i, shared_expert_ids=list(m.shared_expert_ids),
                                    expert_parameters=[sum(p.numel() for p in e.parameters()) for e in m.experts])
                               for i,m in self.modules],
                        shared_expert_weight='one; router probability is zero; gate sums reflect actual contribution weights',
                        depth_order='loop-major: loop * layers_per_loop + layer',
                        execution_trace=model.execution_trace(),
                        selection_frequency='selection_count / valid_tokens; sums to top-k',
                        timing='training forwards before the optimizer update, including all accumulation microbatches',
                        missing='zero counts with zero valid_tokens means no observations; unexecuted depths are masked by executed_depths')
        (Path(output) / 'routing_history_metadata.json').write_text(json.dumps(metadata, indent=2))

    def begin(self, device):
        shape = (len(self.domains), self.depths, self.experts)
        self.counts = torch.zeros(shape, device=device, dtype=torch.int64)
        self.probability = torch.zeros(shape, device=device, dtype=torch.float64)
        self.selected_gate = torch.zeros_like(self.probability)
        self.entropy = torch.zeros(shape[:2], device=device, dtype=torch.float64)
        self.tokens = torch.zeros(len(self.domains), device=device, dtype=torch.int64)
        self.loss = torch.zeros(len(self.domains), device=device, dtype=torch.float64)

    def batch(self, domains, valid):
        self.domain_ids = domains[:, None].expand_as(valid).reshape(-1)
        self.valid = valid.reshape(-1)
        self.tokens.scatter_add_(0, self.domain_ids, self.valid.long())
        for index, module in self.modules:
            def observe(probabilities, indices, index=index, module=module):
                depth = module.current_loop * len(self.model.layers) + index
                p = probabilities.double()
                ids = indices
                destinations = self.domain_ids[:, None] * self.experts + ids
                counts = torch.zeros(len(self.domains) * self.experts, device=p.device, dtype=torch.int64)
                counts.scatter_add_(0, destinations.flatten(), self.valid[:, None].expand_as(ids).reshape(-1).long())
                self.counts[:, depth] += counts.reshape(len(self.domains), self.experts)
                self.probability[:, depth].index_add_(0, self.domain_ids, p * self.valid[:, None])
                gates = p.gather(1, ids)
                for expert in module.shared_expert_ids:
                    gates = torch.where(ids == expert, 1., gates)
                gate_sums = torch.zeros(len(self.domains) * self.experts, device=p.device, dtype=p.dtype)
                gate_sums.scatter_add_(0, destinations.flatten(), (gates * self.valid[:, None]).flatten())
                self.selected_gate[:, depth] += gate_sums.reshape(len(self.domains), self.experts)
                entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
                self.entropy[:, depth].index_add_(0, self.domain_ids, entropy * self.valid)
            module.routing_observer = observe

    def batch_loss(self, losses):
        self.loss.scatter_add_(0, self.domain_ids, losses.detach().reshape(-1).double() * self.valid)

    def detach(self):
        for _, module in self.modules:
            module.routing_observer = None

    def write(self, step, tokens_seen):
        self.detach()
        executed = [False] * self.depths
        for loop, index, module in self.model.execution_steps():
            executed[loop * len(self.model.layers) + index] = 'M' in self.model.execution_schedule[loop] and module.num_experts > 1
        row = dict(step=step, tokens_seen=tokens_seen, executed_depths=executed)
        for name, tensor in [('valid_tokens', self.tokens), ('lm_loss_sum', self.loss),
                             ('selection_count', self.counts), ('router_probability_sum', self.probability),
                             ('selected_gate_sum', self.selected_gate), ('router_entropy_sum', self.entropy)]:
            row[name] = tensor.cpu().tolist()
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
