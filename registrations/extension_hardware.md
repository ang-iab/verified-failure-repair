# Decision upweighting extension: launch authorization and GPU amendment

Recorded before extension training at `2026-09-05T02:03:07-07:00`.

The user's post-preflight instruction authorizes automatic training:

> You may monitor GPU 1-9 every 5 minutes using a script. Once a GPU become
> available, use that GPU for training.

This supersedes the GPU-9-only restriction and the pending launch approval in
the original extension preregistration and preflight. Those documents remain
unchanged as historical records. The scientific protocol remains unchanged.

Monitor physical GPUs 1–9 every 300 seconds, in tmux `vlm-repair4`. A launch
candidate must have strictly more than 30 GiB free (the user's earlier memory
threshold) and no active compute processes. Prefer most free memory, then the
lowest index on a tie; recheck immediately before launch. Never use GPU 0,
terminate another job, or use tensor parallelism. Set CUDA_VISIBLE_DEVICES to
exactly one selected physical GPU for every training/evaluation subprocess.

Run U6, U8, U4b sequentially, rechecking availability before each. Each run
includes the registered VAL generation, sighted logprob and black-image logprob
evaluation. Resume matching checkpoints/predictions; skip matching completed
runs. A failed subprocess stops the queue and leaves a resumable failure
record. The finalizer writes the seven-row report and curve automatically
after all three runs finish. Frozen TEST remains unopened.

Runtime estimate: about 13.71 hours centrally, or 14–17 hours planning time
after a GPU becomes available, based on the measured U2/U4 runs on GPU 9.
Record the actual GPU on each run, since the extension can now use different
devices. All currently inspected devices are RTX 6000 Ada GPUs.

Two backward-compatible orchestration changes are allowed after preflight:
the existing runner accepts an already validated resolved config and a stable
GPU allowlist; the existing summary helper accepts an explicit training seed.
These support U4b and resume on another authorized GPU. The trainer, losses,
samplers, masking, templates and evaluation scoring functions remain fixed.
The launch manifest records old/new orchestration hashes and requires every
other preflight code hash to match.

The training-spec GPU allowlist is consistently 1–9 for all extension runs;
the actual device is pinned by CUDA_VISIBLE_DEVICES and recorded separately.
This keeps the resume fingerprint independent of which permitted GPU is free.
