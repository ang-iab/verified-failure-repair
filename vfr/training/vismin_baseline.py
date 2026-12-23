"""Isolated nonbinary VisMin repair path. The VFR collator/loss are unchanged."""

from vfr.training.pair_collator import Qwen3VLPairCollator
from vfr.training.pair_replay_trainer import PairReplayTrainer
from vfr.training.pair_objective import reduce_repair_pair_objective
from vfr.training.per_example_ce import per_example_shifted_causal_ce

NATIVE_ARM = "VisMin-native"


class VisMinNativeCollator(Qwen3VLPairCollator):
    """Two choice rows per unit; retain their released ordered images/targets."""

    def collate_units(self, units):
        if not units:
            raise ValueError("cannot collate empty native units")
        if self.supervise_turn_end:
            raise ValueError("VisMin baseline turn-end supervision must stay false")
        rows = []
        for unit in units:
            if unit["arm"] != NATIVE_ARM or len(unit["rows"]) != 2:
                raise ValueError("native repair requires two choice rows per unit")
            count = {"IMAGE": 2, "TEXT": 1}[unit["task"]]
            for index, row in enumerate(unit["rows"]):
                if len(row["image_paths"]) != count or not row["target"] or not row["instruction"]:
                    raise ValueError("malformed native choice row")
                rows.append(
                    dict(
                        record_id=f"{unit['unit_id']}:q{index + 1}",
                        instruction=row["instruction"],
                        answer=row["target"],
                        image_paths=list(row["image_paths"]),
                        pair_id=unit["unit_id"],
                        cell_id=f"q{index + 1}",
                        category=unit["vismin_category"],
                        source="VisMin",
                        sample_kind="repair",
                    )
                )
        return self._collate_rows(rows)


class VisMinNativeTrainer(PairReplayTrainer):
    """Uniform repair CE, averaged per row then unit; unchanged replay and mix."""

    def __init__(self, *args, decision_token_weight=1.0, **kwargs):
        if float(decision_token_weight) != 1.0:
            raise ValueError("VisMin-native requires uniform token weighting")
        super().__init__(*args, decision_token_weight=1.0, **kwargs)

    def _component_loss(self, model, batch, sample_kind):
        if sample_kind != "repair":
            return super()._component_loss(model, batch, sample_kind)
        if float(getattr(self, "decision_token_weight", 1.0)) != 1.0:
            raise ValueError("VisMin-native requires uniform token weighting")
        if any(kind != "repair" for kind in batch.sample_kinds):
            raise ValueError("native repair batch contains non-repair metadata")
        outputs = model(
            **batch.model_inputs,
            use_cache=False,
            logits_to_keep=int(batch.answer_token_counts.max().item()) + 1,
        )
        ce = per_example_shifted_causal_ce(outputs.logits, batch.labels)
        pairs = reduce_repair_pair_objective(
            ce.losses,
            pair_ids=batch.pair_ids,
            cell_ids=batch.cell_ids,
            supervised_token_counts=ce.supervised_token_counts,
        )
        return pairs.repair_loss, dict(
            sample_kind="repair",
            example_losses=ce.losses,
            q1_losses=pairs.q1_losses,
            q2_losses=pairs.q2_losses,
            pair_losses=pairs.pair_losses,
            pair_ids=pairs.ordered_pair_ids,
            pair_count=len(pairs.ordered_pair_ids),
            cell_count=int(ce.losses.numel()),
            supervised_token_counts=ce.supervised_token_counts,
            decision_token_weight=1.0,
            model_outputs=outputs,
        )
