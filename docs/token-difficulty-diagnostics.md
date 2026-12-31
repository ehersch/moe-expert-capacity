# Token difficulty and output interventions

I evaluated twelve step-1000 checkpoints on the same 32 held-out documents per
dataset, with 128 target tokens per document.

A seed-42 uniform model assigns each token a next-token loss. I split tokens
into five within-dataset rank bins and reuse those bins across models. Here,
“difficulty” means reference-model surprisal.

I record selected expert IDs, selection counts, gate mass, and raw and gated
output energy for every layer. Equal-sized models use the paired mixed model's
four expert IDs as a control subset.

## Interventions

For each mixed model, I change one layer at a time:

- Zero the four large experts' outputs.
- Zero one of three disjoint groups of four small experts.
- Multiply the large experts' outputs by 0.5.

Eight layers, three seeds and five conditions give 120 paired tests. Routing and
gates stay unchanged at the intervened bank; later layers can react to the change.
The small-expert controls match expert count. Large experts have more parameters
and output energy, so this comparison does not measure usefulness per parameter.

Loss differences use identical targets and whole-document paired bootstrap
intervals. The three training seeds are the replication units. These tests measure
the contribution of trained outputs; testing a new normalization or gate requires
training that alternative.

## Reproduction

Settings are in `configs/capacity_token_diagnostics.json`; the evaluator is
`looped_moe/experiments/token_diagnostics.py`. The Modal launcher is
`cloud/capacity_token_diagnostics.py` and uses my saved checkpoint volume.
Reports contain CSV summaries and five figures. Source and checkpoint hashes
identify the evaluated models; compressed per-token arrays remain on Modal.
