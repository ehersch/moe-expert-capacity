# Project history

I started this project with the MoE implementation from my
[SopranosGPT repository](https://github.com/ehersch/SopranosGPT), at commit
`25fe028702766816eb4a2df14c1364a0162d7101`.

I moved `moe_model/` into `looped_moe/` and renamed the model class to
`LoopedMoE`, keeping parameter keys compatible with the existing checkpoints.
The training and routing code grew from that implementation into the capacity
experiments reported here. Historical configs and source hashes accompany the
results; current launch configs live in `configs/`.
