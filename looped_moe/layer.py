import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import Attention


class Layer(nn.Module):
    def __init__(
        self,
        d,
        num_heads,
        seq_len,
        dropout=0.1,
        mlp_dim=None,
        num_experts=1,
        active_experts=1,
        expert_hidden_dims=None,
        shared_expert_ids=None,
    ):
        super().__init__()
        if type(num_experts) is not int or num_experts < 1:
            raise ValueError("num_experts must be a positive integer")
        if type(active_experts) is not int or not 1 <= active_experts <= num_experts:
            raise ValueError("Require 1 <= active_experts <= num_experts")
        self.shared_expert_ids = tuple(shared_expert_ids or [])
        if len(set(self.shared_expert_ids)) != len(self.shared_expert_ids) or any(
                type(i) is not int or not 0 <= i < num_experts for i in self.shared_expert_ids):
            raise ValueError('shared_expert_ids must be unique valid expert indices')
        if self.shared_expert_ids and (num_experts == 1 or len(self.shared_expert_ids) >= active_experts):
            raise ValueError('Shared experts require at least one learned routing slot')
        if expert_hidden_dims is not None and (num_experts == 1 or len(expert_hidden_dims) != num_experts or any(
                type(w) is not int or w < 1 for w in expert_hidden_dims)):
            raise ValueError('expert_hidden_dims must contain a positive integer for every expert')
        self.num_experts = num_experts
        self.layer_norm_1 = nn.RMSNorm(d, eps=1e-6)

        self.attention = Attention(d, num_heads, seq_len, dropout)

        self.layer_norm_2 = nn.RMSNorm(d, eps=1e-6)

        mlp_dim = mlp_dim if mlp_dim is not None else 4 * d

        if num_experts > 1:
            if expert_hidden_dims is None:
                assert mlp_dim % num_experts == 0
            # NEW EXPERIMENT: mlp_dim currently means AGGREGATE expert width.
            # For 16 experts each 512 wide, this API needs mlp_dim=8192. Prefer
            # an explicit expert_hidden_dim=512 field in the future experiment.
            widths = expert_hidden_dims or [mlp_dim // num_experts] * num_experts
            # KEEP CUSTOM: token routing and expert diagnostics are the research target.
            # nn.Linear/nn.Softmax are already standard. The new trainer needs raw
            # FP32 router logits for z-loss and probabilities/assignments for balancing.
            self.expert_router = nn.Sequential(
                nn.Linear(d, num_experts), nn.Softmax(dim=-1)
            )
            self.experts = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d, width),
                        nn.GELU(),
                        nn.Linear(width, d),
                    )
                    for width in widths
                ]
            )

        else:
            self.mlp = nn.Sequential(
                nn.Linear(d, mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, d),
            )

        self.attn_dropout = nn.Dropout(dropout)
        self.mlp_dropout = nn.Dropout(dropout)
        self.active_experts = active_experts

    def forward(self, x, valid_mask=None, return_router=False, execute_ffn=True, execute_attention=True):
        if execute_attention:
            x = x + self.attn_dropout(self.attention(self.layer_norm_1(x)))

        if not execute_ffn:
            if return_router:
                zero=x.sum()*0
                return x,zero,zero,None
            return x

        if self.num_experts == 1:
            x = x + self.mlp_dropout(self.mlp(self.layer_norm_2(x)))

        else:
            h = self.layer_norm_2(x)
            flat = h.reshape(-1, h.size(-1))  # [batch * sequence, d]

            # FP32 routing supports balancing/z-loss; domains remain metrics only.
            with torch.autocast(device_type=x.device.type, enabled=False):
                router_logits = F.linear(flat.float(), self.expert_router[0].weight,
                                         self.expert_router[0].bias)
                if self.shared_expert_ids:
                    mask = torch.zeros(self.num_experts, device=flat.device, dtype=torch.bool)
                    mask[list(self.shared_expert_ids)] = True
                    router_logits = router_logits.masked_fill(mask, float('-inf'))
                probabilities = self.expert_router[1](router_logits)
            routed_slots = self.active_experts - len(self.shared_expert_ids)
            weights, indices = torch.topk(probabilities, routed_slots, dim=-1)
            if self.shared_expert_ids:
                shared = torch.tensor(self.shared_expert_ids, device=flat.device).expand(flat.size(0), -1)
                indices = torch.cat([shared, indices], dim=-1)
                weights = torch.cat([torch.ones_like(shared, dtype=weights.dtype), weights], dim=-1)
            routing_observer=getattr(self,'routing_observer',None)
            if routing_observer is not None:
                routing_observer(probabilities.detach(),indices.detach())
            output = torch.zeros_like(flat)

            for expert_id, expert_mlp in enumerate(self.experts):
                token_ids, slots = torch.where(indices == expert_id)

                if token_ids.numel() == 0:
                    continue

                expert_output = expert_mlp(flat[token_ids])
                weighted_output = (
                    expert_output * weights[token_ids, slots].unsqueeze(-1)
                ).to(output.dtype)

                observer = getattr(self, 'experiment_observer', None)
                if observer is not None:
                    observer(expert_id, token_ids, weights[token_ids, slots], expert_output, weighted_output)
                if getattr(self, 'ablated_expert', None) == expert_id:
                    continue  # Evaluation intervention: keep assignments and gate weights fixed.

                # KEEP DEFAULT: index_add_ is the standard differentiable scatter-sum.
                # No stock nn.MoE drop-in supplies this exact research architecture.
                output.index_add_(0, token_ids, weighted_output)

            x = x + self.mlp_dropout(output.reshape_as(h))

        if return_router:
            if self.num_experts == 1:
                zero = x.sum() * 0
                return x, zero, zero, None
            valid = (torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
                     if valid_mask is None else valid_mask)
            selected = indices[valid.reshape(-1)]
            frequencies = F.one_hot(selected[:, len(self.shared_expert_ids):], self.num_experts).float().mean((0, 1))
            balance = (self.num_experts - len(self.shared_expert_ids)) * (frequencies * probabilities[valid.reshape(-1)].mean(0)).sum()
            z_loss = router_logits[valid.reshape(-1)].logsumexp(-1).square().mean()
            return x, balance, z_loss, indices.detach().reshape(*valid.shape, self.active_experts)
        return x
