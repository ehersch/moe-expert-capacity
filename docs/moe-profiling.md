# Inference profiling: width versus repeated M

Use the seed-42 completed replication checkpoints for all four architectures.
Load all four on one A100 and benchmark fixed validation inputs, without training,
auxiliary routing outputs, observer hooks or optimizer work. TF32 is disabled.
FP32 and BF16 autocast are separate cases. Batch sizes are 1, 4, 8 and 16, with
sequence lengths 128 and 512. Each case has three warmups per model followed by
12 complete randomized paired timing rounds, with device synchronization.

Ordinary native forwards are measured before profiling. CUDA event elapsed time
and synchronized host wall time are both recorded; event elapsed time can include
idle gaps between kernel submissions and is not GPU busy time.

Scoped instance-only wrappers add disjoint record_function ranges for attention,
FFN normalization, router/top-k, output allocation, per-expert selection, gather,
MLP, gate weighting, scatter, and the residual update. Embedding/final norm/readout
are also marked. Wrappers preserve the exact inference operations and parameter
keys, restore themselves even on failure, and reject training/auxiliary outputs.
Local tests require exact CPU parity for all four architectures. CUDA parity is
checked at each profiled precision with explicit tolerances before traces run.

Representative profiles cover FP32 batch 4/length 128 and BF16 batch 8/length 512,
three forwards each. Each profile records CPU elapsed in marked scopes, attributed
GPU activity, launch API counts, synchronization events, top GPU operators and a
compressed Chrome trace. Zero GPU activity is marked unavailable rather than
interpreted as zero compute. Instrumented forwards are timed separately to expose
record_function overhead. CPU and GPU times overlap and must not be added, nor
should instrumented scope sums be presented as a decomposition of ordinary native
latency. These are inference profiles, not training/backward profiles.

One GPU invocation has a 600-second hard timeout, a 420-second work budget and no
continuation, retries or restarts. At the previously checked A100/4-core/32-GiB
rate, 600 seconds is about $0.52 compute plus storage overhead. No weights or token
caches are downloaded. Trace files remain on the Modal Volume and may optionally
be downloaded separately from summary JSON files.

```sh
python -m modal run --profile herschethan --detach cloud/profile_moe.py::profile
python scripts/fetch_profiling.py <run-id>
python -m looped_moe.experiments.plot_profile results/profiling/<run-id>
```

Optional raw traces: `python scripts/fetch_profiling.py <run-id> --traces`.
The principal question is whether the repeated stacks' latency penalty coincides
with repeated selection/dispatch and launch work, or with expert matrix compute,
and how the balance changes with batch size and precision. Attribution alone
does not establish a causal speedup from a proposed implementation change; an
equivalent optimized implementation would require its own parity and timing tests.
