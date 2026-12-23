# R0 and UV44: immutable gold/TEST evaluation extension

Registered 2026-11-04T04:32:00Z (November 3, 20:32 PST), before either
checkpoint has been published to this session. Owner decision: November 3.
Training belongs to session 1. This session does not train or alter either arm.

R0 is VFR seed 42 without replay: the published completion must identify 750
updates of 16 repair pairs. UV44 is the seed-44 current-recipe Unverified
replication. Before binding an arm, require final adapter weight/config hashes,
resolved training config, seed, completion receipt and immutable data/recipe
provenance from the producer. Do not guess from an intermediate checkpoint.

Reuse the unchanged registered reviewer-response pipeline and
question_only_strata_v1 definitions. Gold: human labels, primary P0
REAL/ZEROED, secondary P1 REAL; full set primary and `agrees` sensitivity.
TEST: all 1,500 frozen pairs, P0 REAL/ZEROED only, exactly once per final
adapter/prompt/condition identity. Preserve partial predictions on interruption
and resume missing cells; complete predictions are immutable and reused for
all reports. Never rerun TEST because of a result. No TEST/gold result may
change a recipe or configuration.

Report cell/pair accuracy, regressions among BASE-correct and fixes among
BASE-wrong pairs, per type/overall, on full and fixed cue-consistent versus
cue-conflicting parts (QO pair correct/incorrect under the applicable labels).
Gold labels remain the owner's answers; TEST labels remain stored answers.
Both cells stay together. Include all six gold negation operators and explicit
present versus absent object-existence negation, without treating the words
in the question as an annotation.

Use existing paired image-cluster bootstrap: gold 2,000 draws, seed 20261026;
TEST 2,000 draws, seed 20261014. Preserve the same global draw order, masks and
conditional denominators. No training-seed resampling. Compare UV42/43's
two-seed mean to UV42/43/44's three-seed mean side by side; calculate each mean
within every draw. Include the previously requested seed-mean contrasts versus
BASE and five-seed VFR, for all and QO-incorrect gold overall/spatial/negation.
Do not overwrite the two-seed report.

Add R0 to a new versioned recipe-ablation gold table. When RP42 is available,
report BASE, VFR (individual seeds and mean), RO42, R0 and RP42 together by
negation operator. Missing arms are explicitly pending. The owner decides
whether to pursue a negation fix only after reviewing these data; no fix is
designed or run by this extension.

Only newly missing inference enters the shared four-GPU coordinated scheduler,
under existing placement/headroom/Muse rules and this session's two-slot limit.
Use the unchanged binary scorer, model/processor pins and wrappers from the
parent registration. No external benchmark or training launch is authorized
here. Do not modify prior manifests, frozen files, annotations, adapters,
templates, recipes or recorded outputs. New versioned manifests/predictions
and reports live under `outputs/reviewer_response/nov3_checkpoint_extension_v1/`
and `reports/reviewer_response/nov3_checkpoint_extension_v1/`.
