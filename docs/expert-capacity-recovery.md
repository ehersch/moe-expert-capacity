# Recovering the interrupted step-1000 stage

The user reported an unexpected cancellation and confirmed they did not cancel the
run. Modal application `ap-wV7HXIi0dJBINidcXx9RSe` stopped on 2026-12-29 at
17:48:53 UTC, with zero tasks remaining. The worker log reports a cancellation,
not a nonfinite loss or CUDA error. The original trigger is not established.
The persisted coordinator JSON still says `running`; it is stale after this stop.

Verified saved checkpoints at interruption:

| Variant | Latest archived step | Recovery action |
| --- | ---: | --- |
| normal | 1000 | Preserve completed model; skip training |
| wide | 800 | Resume at step 801 |
| mixed | 200 | Resume at step 201 |
| shared_large | 200 | Resume at step 201 |
| uniform_capacity | 200 | Resume at step 201 |

Normal's step-1000 validation BPB is 1.75068494. Wide's step-800 BPB is 1.76349850;
these are unequal-token results and must not be treated as a matched comparison.
The latest checkpoints remain on Modal volume `looped-moe-training`, under
`studies/expert-capacity-200-20261229-154429/<variant>/step_<step>.pt`.

[Recovery run](https://modal.com/apps/herschethan/main/ap-DYfLEpPiJxCxKcRy911pUg)
was launched with `cloud/recover_capacity.py::launch`. It has CPU preflight before
GPU work: recheck the archived source and cache hashes, discover the latest
checkpoint, verify saved optimizer/config/data identity and checkpoint-prefix
routing rows, and compute admission for all remaining jobs.

Pre-recovery logs are copied into the recovery stage's `before_recovery/` folder.
Before each resume, JSONL records beyond its checkpoint are trimmed in routing,
training block order, metrics and expert measurements. This avoids duplicate step
and data-order records after interrupted writes. A malformed trailing write can be
discarded; corruption earlier in a log aborts recovery instead of silently deleting
measurements. All model/optimizer/RNG/data and learning-rate state come from the
same checkpoint/configuration and archived trainer.

The coordinator carries the recorded continuation accounting ($3.3351) plus $0.20
of interruption/preflight headroom into the same $14 stage allowance. Full remaining
call reservations total approximately $12.60 including earlier spend. Wide's short
call is capped at 1200 seconds; each other call at 2700 seconds, with conservative
startup margins. No completed model is retrained, no new seeds are launched, and
nothing continues beyond step 1000. These are scheduling reservations, not a final
billing statement or an account spending cap.

There are 47 passing offline tests, including regression tests for preloaded
archive imports, symlinked volume paths, post-checkpoint log trimming and interrupted
JSONL tails. The recovery remains active until its own progress record confirms
completion; launch is not evidence that all models reached step 1000.

## Completion update

The recovery subsequently completed all five variants at step 1000. The earlier
status descriptions above are historical snapshots. All final checkpoints are
retained and no training remains active. The completed analysis is in
`results/capacity/expert-capacity-1000-20261229/README.md`.
