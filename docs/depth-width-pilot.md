# Expert depth versus width: 10M-token pilot

Each model traverses eight physical blocks once. Every block applies one attention
residual update, then either two narrow M residual updates or one double-width M
residual update. Unlike the earlier whole-core recurrence pilot, both narrow M
updates occur immediately after the same attention operation before the next block.

| Variant | Per-block computation | Parameters | Expert hidden width |
| --- | --- | ---: | ---: |
| shared_deep | A, M, same M again | 84,386,432 | 512 per expert |
| independent_deep | A, M1, independently parameterized M2 | 151,696,128 | 512 per expert per bank |
| wide | A, Mwide | 151,560,832 | 1024 per expert |

Every M is a full pre-norm residual MoE update, with 16 experts/top-4. Independent
M layers have their own router, RMSNorm and expert bank. Shared layers recompute
routing on the updated hidden state. Wide retains one router and one residual
update. The independent-versus-wide parameter difference is 135,296 (about 0.09%),
from additional routers, norms and output biases. Approximate expert matrix FLOPs
match across all three variants; shared depth has fewer stored parameters.
Depth versus width therefore also changes routing and residual-update count; it
is not an isolated test of the expert MLP's internal activation depth.

Recipe: configs/depth_width_pilot.json. Each variant trains on the cached 10M-token
five-domain corpus, using seed 42 and identical data order and optimizer schedule.
Attention, token/position embeddings and final readout have identical initial
weights. Shared depth and the first independent bank also share initial weights;
the second independent bank has independent random weights. Wider expert matrices
use seeded normal draws with the existing 0.02 standard deviation, not cloned or
tiled narrow weights. Full initialization hashes differ by architecture, while
backbone hashes must match; both are recorded and verified.

Three discarded smoke updates precede each fresh run. Three sequential A100-80GB
calls retain 30-minute hard timeouts and 1,450-second training soft limits, with no
automatic continuation or restart. At the previously checked resource rate this
is roughly $2–$3 expected and $4.70 in GPU-call resource charges if all calls hit
their hard limits, plus preparation/storage overhead. Runtime limits are not an
account billing cap. Larger banks increase checkpoint size; intermediate archive
frequency is reduced to 1,000 updates, keeping first/final and best/last states.

Final native model forwards (not the legacy whole-core intervention evaluator)
score the same 160 reserved documents in FP32 with TF32 disabled. Quality and
latency are compared on one GPU, using 12 complete randomized timing rounds of
four 128-token sequences. Routing and expert gradients cover both independent
banks. Expert-index overlap across independent banks is not reuse of identical
weights. Diagnostic arrays retain loop-major storage indices even though actual
execution is block-major; execution_trace.json records the true call order.

Report cache validation BPB, paired document losses, measured batch latency and
training-update/process times. This is one seed, short training and reused
validation data. Compare the fresh variants to each other; the old AM M model
uses a different recurrence order and is not a matched baseline for this pilot.

Launch:

```sh
python -m modal run --profile herschethan --detach cloud/train_schedules.py::depth_width_pilot
```

Download measurements (excluding weights):

```sh
python scripts/fetch_screening.py <study-id>
```
