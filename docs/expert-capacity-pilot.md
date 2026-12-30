# Five-configuration 200-step capacity pilot

Run `python -m modal run --profile herschethan --detach cloud/train_capacity.py::launch`.
This launches exactly one seed (42) of five sequential A100-80GB calls, each stopped
at optimizer step 200. It does not schedule further training. A conservative $5
initial admission ledger reserves preparation overhead and the full 900-second
hard timeout of every admitted GPU call. It is not an account-level spending cap.
The broader target is $50, with an $80 user maximum; neither is authorization to
continue beyond this initial stage.

Variants: 16 width-512 experts; 16 width-1024 experts; 12 width-512 and four
width-1024 experts; the same mixed bank with expert 12 always active; and 16
width-640 experts matching the mixed bank's stored parameters. All use eight
physical blocks once, top-4 total executions, identical backbone initialization,
matching equal-shaped expert/router tensors, and the same data order.

For the shared variant, expert 12 contributes with fixed coefficient one and
learns normally. It is excluded from the router softmax and balance objective;
three of the other 15 experts are selected with their original full-softmax
weights (no top-k renormalization). Other variants learn all four choices. This
explicit shared-expert reference also changes output weighting, not just execution
frequency; record output RMS and gate weights when interpreting it. Router
probability is zero for the shared expert, while selection frequency and actual
contribution weight are one. Its unused router output row remains in the stored
parameter count to match the other mixed-size bank exactly.

Mixed-size `active_per_token` is the uniform-routing expectation, with min/max
bounds saved separately. Actual cost depends on learned routing. No parameter
cloning creates additional depth.

The existing 10M-token five-domain cache and tokenizer are reused without downloads.
The full learning-rate schedule is defined for five independently shuffled passes,
50M token presentations in total, from the start. These are not 50M unique tokens.
The initial 200 updates consume approximately 6.55M tokens. Warmup and decay do not
restart at step 201. A stop at 200 is a pause, not completion of that schedule.

Every-step routing data and periodic fixed held-out probes (steps 0, 100, 200)
are retained, along with validation and expert gradients. Expensive ablations are
disabled for the pilot. `pilot_progress.json` records completion of the 200-step
stage; each trainer's `progress.json.complete` remains false because 50M token
presentations have not completed.

Each variant stores `last.pt`, the immutable `step_00000200.pt`, config, and
`resume.json` with the checkpoint SHA256 and a sample continuation command.
Checkpoints include model weights, AdamW moments, optimizer groups, RNG states,
data cursor, token count, full config and cache identity. Remote paths are under
`/artifacts/studies/<study-id>/` in Modal volume `looped-moe-training`.
No automatic retries, continuation or overwrites are allowed. Failed/partial stages
are explicitly reported. Resume the exact stored config and cache, passing a larger
absolute `--max-steps`, e.g. 400, without changing the training schedule.

A local replica of the implementation and recipe is retained in the remote study
source directory to support future checkpoint loading.
