# Stage-local placement amendment

Recorded 2026-10-26 01:20 PDT (08:20 UTC), before LR1e4 RePOPE inference
and before provisional Stage-1 selection or any Stage-2 training.

Owner-authorized infrastructure change only. Predictive configuration, data,
scorers, pins, results, selection, cost and adoption rules are unchanged.

Each fresh stage may use any allowed RTX 6000 Ada GPU with sufficient headroom,
selected by current free memory and rechecked after acquiring the shared GPU
reservation. Allowed physical devices remain 1, 2, 3, 4, 5, 7, 9; this session
uses at most two. The legacy run-wide GPU records are retained, not overwritten.
Stage attempts record the actual physical GPU. Completed native benchmark
artifacts are located per benchmark, not by assuming one GPU directory per run.

A stage with saved outputs stays on its source GPU unless a destination
reproduction of exactly 20 saved rows has identical generated token IDs under
the same protocol. String equality and retokenizing saved text do not qualify.
The gate binds both token records and the resumed output files by SHA-256.
A mismatch or missing token evidence causes a wait on the original GPU, not
deletion or regeneration of completed predictions. Legacy text-only caches
cannot authorize migration by themselves. No cached stage is moved by this
amendment's initial launch: LR1e4 RePOPE has no saved outputs.

Shared GPU locks and the parallel session's Muse-priority records are observed
at launch. The loaded Muse pair is protected; when Muse is waiting, do not take
a GPU completing its next usable pair. This session never loads Muse.

The second-backbone probe may use a spare session slot while Stage 2 is not
ready; HP-sweep stages take launch priority. Download/storage readiness is
separate from GPU availability. No frozen TEST or gold contents are read.
