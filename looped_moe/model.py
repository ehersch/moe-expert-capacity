import torch
from dataclasses import dataclass
import torch.nn as nn
from .layer import Layer
from .embeddings import Embed


@dataclass
class MoEOutput:
    logits: torch.Tensor
    balance_loss: torch.Tensor
    z_loss: torch.Tensor
    selections: list


class LoopedMoE(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_len,
        num_layers,
        d,
        num_heads,
        seq_len,
        dropout=0.1,
        mlp_dim=None,
        num_experts=1,
        active_experts=1,
        num_loops=1,
        execution_schedule=None,
        recurrence_unit='core',
        ffn_sharing='shared',
        expert_hidden_dims=None,
        shared_expert_ids=None,
    ):
        super().__init__()
        if type(num_loops) is not int or num_loops < 1:
            raise ValueError("num_loops must be a positive integer")
        if execution_schedule is None:
            execution_schedule=['AM']*num_loops
        if not isinstance(execution_schedule,list) or len(execution_schedule)!=num_loops:
            raise ValueError('execution_schedule must contain one entry per loop')
        if any(op not in ('A','M','AM') for op in execution_schedule):
            raise ValueError('Only A, M and AM passes are supported')
        self.execution_schedule=tuple(execution_schedule)
        if recurrence_unit not in ('core','block'):
            raise ValueError('recurrence_unit must be core or block')
        if ffn_sharing not in ('shared','independent'):
            raise ValueError('ffn_sharing must be shared or independent')
        if ffn_sharing=='independent' and execution_schedule!=['AM','M']:
            raise ValueError('Independent FFNs require the AM M schedule')
        self.recurrence_unit=recurrence_unit
        self.ffn_sharing=ffn_sharing
        self.num_loops = num_loops
        self.effective_depth = num_layers * num_loops

        # NEW EXPERIMENT: specify initialization explicitly (including embeddings and
        # router), rather than assuming nn.Embedding/nn.Linear defaults match an HF LM.
        # This affects early loss; save the chosen policy with the new configuration.
        self.embedding = Embed(vocab_size, d, context_len, dropout)

        # Keep module names/checkpoint keys; forward optionally collects routing stats.
        self.layers = nn.Sequential(
            *[
                Layer(
                    d,
                    num_heads,
                    context_len,
                    dropout,
                    mlp_dim,
                    num_experts,
                    active_experts,
                    expert_hidden_dims,
                    shared_expert_ids,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(d, eps=1e-6)
        if ffn_sharing=='independent':
            self.additional_ffns=nn.ModuleList()
            for _ in range(num_layers):
                branch=Layer(d,num_heads,context_len,dropout,mlp_dim,num_experts,active_experts,expert_hidden_dims,shared_expert_ids)
                # An independent expert bank needs no additional attention parameters.
                del branch.attention
                del branch.layer_norm_1
                self.additional_ffns.append(branch)
        self.lm_head = nn.Linear(d, vocab_size)

        # Share input/output token weights; count this parameter only once.
        self.lm_head.weight = self.embedding.embedding_layer.weight

    def forward(self, x, valid_mask=None, return_router=False):
        hidden = self.embedding(x)
        if not return_router:
            for loop,index,layer in self.execution_steps():
                layer.current_loop = loop
                hidden = layer(hidden,execute_ffn='M' in self.execution_schedule[loop],
                               execute_attention='A' in self.execution_schedule[loop])
            return self.lm_head(self.final_norm(hidden))
        valid = torch.ones_like(x, dtype=torch.bool) if valid_mask is None else valid_mask
        if not valid.any():
            raise ValueError("Batch has no valid targets")
        balances, zs, selections = [], [], [None]*self.effective_depth
        for loop,index,layer in self.execution_steps():
            layer.current_loop = loop
            hidden, balance, z, selected = layer(hidden, valid, return_router=True,
                                                execute_ffn='M' in self.execution_schedule[loop],
                                                execute_attention='A' in self.execution_schedule[loop])
            if 'M' in self.execution_schedule[loop]:
                balances.append(balance); zs.append(z)
            selections[loop*len(self.layers)+index]=selected
        return MoEOutput(self.lm_head(self.final_norm(hidden)),
                         torch.stack(balances).mean() if balances else hidden.sum()*0,
                         torch.stack(zs).mean() if zs else hidden.sum()*0, selections)

    def execution_trace(self):
        return [dict(loop=loop,layer=index,attention='A' in self.execution_schedule[loop],
                     moe='M' in self.execution_schedule[loop])
                for loop,index,_ in self.execution_steps()]

    def execution_steps(self):
        pairs=((loop,index) for loop in range(self.num_loops) for index in range(len(self.layers)))
        if self.recurrence_unit=='block':
            pairs=((loop,index) for index in range(len(self.layers)) for loop in range(self.num_loops))
        for loop,index in pairs:
            module=self.additional_ffns[index] if self.ffn_sharing=='independent' and loop==1 else self.layers[index]
            yield loop,index,module

    def routing_modules(self):
        yield from enumerate(self.layers)
        if self.ffn_sharing=='independent':
            yield from enumerate(self.additional_ffns)

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        experts = sum(p.numel() for _,layer in self.routing_modules() if layer.num_experts > 1
                      for p in layer.experts.parameters())
        active = 0.
        active_min = active_max = 0
        for _, layer in self.routing_modules():
            if layer.num_experts <= 1:
                continue
            sizes = [sum(p.numel() for p in expert.parameters()) for expert in layer.experts]
            shared = sum(sizes[i] for i in layer.shared_expert_ids)
            routed = sorted(size for i, size in enumerate(sizes) if i not in layer.shared_expert_ids)
            slots = layer.active_experts - len(layer.shared_expert_ids)
            active += shared + slots * sum(routed) / len(routed)
            active_min += shared + sum(routed[:slots])
            active_max += shared + sum(routed[-slots:])
        result = {'total': total, 'active_per_token': int(total - experts + active), 'experts': experts}
        if active_min != active_max:
            result.update(active_per_token_min=total-experts+active_min,
                          active_per_token_max=total-experts+active_max)
        return result
