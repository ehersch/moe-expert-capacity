# Proposed replication before a final capacity-study blog post

Recommendation: replicate at the existing model/data scale before increasing
model size. The user subsequently authorized the two-seed stage; see
[the launch protocol](capacity-replication.md). This file preserves the proposal
and does not itself establish that any run completed.

## Core comparison

Use normal (84.4M parameters), mixed sizes (101.2M), uniform capacity (101.2M), and
always-on large (101.2M). Existing seed 42 already has 1000-step results. Add fresh
seeds 43 and 44 for these four variants: eight new runs, each stopped at step 1000.
The double-width 151.6M model remains useful context but is not necessary to resolve
the central unequal-size/shared-expert question in the next low-budget stage.

Normal versus mixed shows the architectural routing change but also changes total
capacity. Mixed versus uniform capacity isolates unequal allocation at matched
stored parameters. Mixed versus always-on tests the explicit shared pathway, with
its weighting/active-compute differences reported rather than hidden.

Keep the cached 10M-token corpus, tokenizer, reserved validation sets and the
original 50M-presentation learning-rate schedule unchanged. Each 1000-step run
processes 32.76M token presentations. Initialize each seed freshly; share backbone
initialization and data order within each paired seed. Do not clone seed-42 weights
or resume its checkpoints for a different seed.

Before launching, counterbalance which expert IDs receive larger widths across
new seeds and adapt analysis to read widths/shared IDs from configuration instead
of assuming IDs 12–15 are always large. Use the corresponding ID subset in the
uniform control to assess expert-index/initialization effects. Always-on and mixed
must use the same size assignment and matched initial bank within each seed.

## Measurements and interpretation

Retain every-update counts, gate/probability sums and token denominators by dataset,
layer and expert. Evaluate full validation routing every 100 steps. Keep fixed small
probes for dense trends, then evaluate a shared 16–32-document-per-domain output
panel at the final checkpoint for all seeds, including the existing seed 42.
Measure final native inference latency on the same GPU/workloads and display full
validation BPB with every routing comparison.

Report per-seed points and paired differences, plus mean/sample SD across seeds.
Compare final large-minus-small selection, its change from initialization, and the
same expert-ID subset in the uniform control. Show all five domains. Separate
selection frequency, conditional gates, output magnitude proxies and quality.
Three seeds support preliminary replication; they do not make a 0.0006 BPB gap
reliable automatically or establish a general scaling law.

The existing normal-versus-mixed comparison is in
[the routing comparison report](../results/capacity/expert-capacity-1000-20261229/routing_comparison/README.md).
It includes an equal-parameter uniform control and retains layer-specific grids;
averaging banks must not imply identical learned functions at the same expert ID.

## Budget estimate

Current Modal list rates imply about $3.13/hour for one A100-80GB with four CPU
cores and 32 GiB requested host RAM. Source: [Modal pricing](https://modal.com/pricing),
checked 2026-12-29: GPU $0.000747/s, CPU $0.0000131/core/s, memory
$0.00000222/GiB/s. Based on measured study throughput, eight fresh 1000-step runs
plus final diagnostics are estimated at roughly $15–$20 additional compute.
A proposed $24 scheduling allowance leaves room for full-call admission and
startup/final diagnostics. This is not an account billing cap or a guaranteed
completion price. The existing study conservatively accounts about $12, so the
proposal should remain within the original $50 target if runtime stays near the
observed range. No new jobs were launched while preparing this recommendation.

## Scaling after replication

If the main observations recur across seeds, spend the next increment on more
unique training data for the key variants. More passes over the same 10M-token
cache test repeated-data optimization. Increasing model size first introduces
another capacity and compute change before the current effect is replicated.
The blog can honestly report the current-scale replicated learning dynamics even
without claiming fully converged or compute-optimal architectures.
