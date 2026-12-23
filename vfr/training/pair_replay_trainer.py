"""Custom Hugging Face Trainer loss for repair pairs and replay examples."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping

from transformers import Trainer

from vfr.training.mixed_objective import mixed_objective
from vfr.training.pair_objective import reduce_repair_pair_objective
from vfr.training.per_example_ce import (
    decision_weighted_shifted_causal_ce,
    per_example_shifted_causal_ce,
)


class PairReplayTrainer(Trainer):
    """Trainer whose scalar objective never globally averages answer tokens.

    The public ``compute_loss`` accepts either one component batch:

    ``{"sample_kind": "repair"|"replay", "batch": CollatedAnswerBatch}``

    or a two-forward mixed batch:

    ``{"sample_kind": "mixed", "repair_batch": ..., "replay_batch": ...}``.

    The production loop uses component calls for memory-safe weighted backward
    accumulation. The mixed form is retained and numerically tested as the
    explicit reference objective.
    """

    def __init__(
        self,
        *args: Any,
        decision_token_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        weight = float(decision_token_weight)
        if not math.isfinite(weight) or weight < 1.0:
            raise ValueError("decision_token_weight must be finite and at least 1.0")
        self.decision_token_weight = weight
        super().__init__(*args, **kwargs)

    def compute_loss(
        self,
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any | None = None,
    ) -> Any:
        del num_items_in_batch
        sample_kind = str(inputs.get("sample_kind"))
        if sample_kind == "mixed":
            component_order = tuple(inputs.get("component_order", ("repair", "replay")))
            if set(component_order) != {"repair", "replay"} or len(component_order) != 2:
                raise ValueError("mixed component_order must contain repair and replay once")
            computed = {}
            for component in component_order:
                computed[component] = self._component_loss(model, inputs[f"{component}_batch"], component)
            repair_loss, repair_details = computed["repair"]
            replay_loss, replay_details = computed["replay"]
            objective = mixed_objective(
                repair_pair_losses=repair_loss.reshape(1),
                replay_example_losses=replay_loss.reshape(1),
                repair_weight=float(inputs.get("repair_weight", 0.5)),
                replay_weight=float(inputs.get("replay_weight", 0.5)),
            )
            details = {
                "sample_kind": "mixed",
                "repair": repair_details,
                "replay": replay_details,
                "repair_loss": repair_loss,
                "replay_loss": replay_loss,
                "combined_loss": objective.total,
            }
            return (objective.total, details) if return_outputs else objective.total
        if sample_kind not in {"repair", "replay"}:
            raise ValueError(f"unknown sample_kind: {sample_kind!r}")
        loss, details = self._component_loss(model, inputs["batch"], sample_kind)
        return (loss, details) if return_outputs else loss

    def _component_loss(self, model: Any, batch: Any, sample_kind: str) -> tuple[Any, dict[str, Any]]:
        import torch

        if any(value != sample_kind for value in batch.sample_kinds):
            raise ValueError(f"{sample_kind} sub-batch contains mismatched sample_kind metadata")
        model_outputs = model(
            **batch.model_inputs,
            use_cache=False,
            logits_to_keep=int(batch.answer_token_counts.max().item()) + 1,
        )
        if sample_kind == "repair":
            ce = decision_weighted_shifted_causal_ce(
                model_outputs.logits,
                batch.labels,
                decision_token_weight=float(getattr(self, "decision_token_weight", 1.0)),
            )
            pair = reduce_repair_pair_objective(
                ce.losses,
                pair_ids=batch.pair_ids,
                cell_ids=batch.cell_ids,
                supervised_token_counts=ce.supervised_token_counts,
            )
            details = {
                "sample_kind": "repair",
                "example_losses": ce.losses,
                "q1_losses": pair.q1_losses,
                "q2_losses": pair.q2_losses,
                "pair_losses": pair.pair_losses,
                "pair_ids": pair.ordered_pair_ids,
                "pair_count": len(pair.ordered_pair_ids),
                "cell_count": int(ce.losses.numel()),
                "supervised_token_counts": ce.supervised_token_counts,
                "decision_token_weight": float(getattr(self, "decision_token_weight", 1.0)),
                "model_outputs": model_outputs,
            }
            return pair.repair_loss, details

        # Replay is intentionally never decision-token weighted.
        ce = per_example_shifted_causal_ce(model_outputs.logits, batch.labels)
        category_values: dict[str, list[Any]] = defaultdict(list)
        for category, value in zip(batch.categories, ce.losses):
            if category is None:
                raise ValueError("replay rows require category metadata")
            category_values[category].append(value)
        category_losses = {
            category: values[0] if len(values) == 1 else torch.stack(values).mean()
            for category, values in sorted(category_values.items())
        }
        details = {
            "sample_kind": "replay",
            "example_losses": ce.losses,
            "replay_example_count": int(ce.losses.numel()),
            "supervised_token_counts": ce.supervised_token_counts,
            "category_losses": category_losses,
            "categories": tuple(batch.categories),
            "model_outputs": model_outputs,
        }
        return ce.losses.mean(), details
