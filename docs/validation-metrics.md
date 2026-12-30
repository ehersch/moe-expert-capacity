# Validation metric

Current training summaries, capacity figures, and the blog use **cross-entropy in
nats per target token**, with lower values indicating better predictions. Every
comparison in this study uses the same tokenizer and validation text.

The aggregate is the sum of negative log-probabilities divided by the count of
non-padding target tokens. Domain losses are weighted by their target-token
counts, rather than averaged without regard to dataset size. Perplexity is the
exponential of this loss, so it would rank these models identically; reporting
the loss directly matches the training objective and avoids an extra transform.

`looped_moe.metrics.read_metrics` reads historical logs without rewriting them.
It recovers aggregate cross-entropy from the saved per-domain token losses and
the configured validation quotas. New logs record `validation/loss`, the total
target-token count, and each domain's target-token count directly. It refuses to
infer cross-entropy from a byte-normalized score alone.

Best-checkpoint selection now uses token cross-entropy. Existing checkpoints
remain resumable: legacy `best_bpb` fields are retained alongside
`best_validation_loss`, and older checkpoints recover their best token loss from
the checkpoint-consistent log prefix. Raw byte-normalized metrics remain as
compatibility data; their original numeric values are never relabeled as loss.

The original remote source snapshots, checkpoint hashes, raw JSONL logs, and
historical run narratives retain their original metrics for provenance. Current
renderers regenerate tables, exports and plot axes from actual token losses.
The completed three-seed study has a separate `cross_entropy_summary.json` and
results-only blog exports. No new training or GPU evaluation is needed for this
reporting change.
