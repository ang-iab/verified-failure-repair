# Decision-Upweight Probe: Hardware Amendment

Recorded at: `2026-09-04T00:24:08-07:00`

The user authorized replacing the preregistered GPU-3-only launch with a
resource-gated dynamic launch across physical GPUs 1 through 9.

- Poll interval: 300 seconds.
- Eligibility: reported free VRAM must be strictly greater than 30 GiB
  (`30,720 MiB`).
- Selection: choose the eligible GPU with the most free VRAM, breaking ties by
  lower physical GPU index.
- Execution: one independent model on the selected GPU with explicit
  `CUDA_VISIBLE_DEVICES`; no tensor parallelism.
- Queue: U2 followed by U4 sequentially in tmux session `vlm-repair4`.
- Safety: never terminate or modify another process; if the launched command
  fails, stop the queue and preserve resumable artifacts and logs.

This changes only operational placement and queue timing. It does not change
any scientific configuration, input, seed, objective, evaluation protocol, or
decision rule registered in `PREREGISTRATION.md`.
