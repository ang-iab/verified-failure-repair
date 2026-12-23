"""Teacher-forced complete-string Yes/No scoring for Qwen3-VL."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image


ANSWER_CANDIDATES = ("Yes", "No")
ALLOWED_STATUSES = {
    "ok",
    "tie",
    "non_finite_score",
    "tokenization_error",
    "missing_image",
    "forward_error",
}


@dataclass(frozen=True)
class BinaryAnswerScore:
    answer_candidates: tuple[str, str] = ANSWER_CANDIDATES
    yes_logprob: float | None = None
    no_logprob: float | None = None
    yes_minus_no_logprob: float | None = None
    prediction_margin: float | None = None
    predicted_answer: str | None = None
    candidate_token_ids: dict[str, list[int]] | None = None
    candidate_token_counts: dict[str, int | None] | None = None
    scoring_status: str = "forward_error"
    error: str | None = None
    image_grid_thw: list[int] | None = None
    processed_image_dimensions: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def candidate_token_span(
    prompt_token_ids: Sequence[int], full_token_ids: Sequence[int]
) -> tuple[int, list[int]]:
    """Return a verified continuation span from separately tokenized strings."""
    prompt = list(prompt_token_ids)
    full = list(full_token_ids)
    if len(full) <= len(prompt) or full[: len(prompt)] != prompt:
        raise ValueError("full prompt tokens do not have the prompt tokens as an exact prefix")
    continuation = full[len(prompt) :]
    if not continuation:
        raise ValueError("candidate answer tokenization is empty")
    return len(prompt), continuation


def score_candidate_tokens_from_logits(
    logits: Any,
    input_ids: Any,
    candidate_starts: Sequence[int],
    candidate_lengths: Sequence[int],
) -> list[float]:
    """Sum causal token logprobs for candidate spans only.

    ``candidate_starts`` are absolute token indices in each padded input row.
    The token at index ``j`` is scored from logits at index ``j - 1``.
    """
    import torch

    if logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("expected logits [batch, sequence, vocab] and input_ids [batch, sequence]")
    if logits.shape[:2] != input_ids.shape:
        raise ValueError("logits and input_ids batch/sequence shapes differ")
    if len(candidate_starts) != input_ids.shape[0] or len(candidate_lengths) != input_ids.shape[0]:
        raise ValueError("one candidate span is required per batch row")

    log_probs = torch.log_softmax(logits.float(), dim=-1)
    scores: list[float] = []
    for row, (start, length) in enumerate(zip(candidate_starts, candidate_lengths)):
        if length <= 0 or start <= 0 or start + length > input_ids.shape[1]:
            raise ValueError(f"invalid candidate span for row {row}: start={start}, length={length}")
        positions = torch.arange(start, start + length, device=input_ids.device)
        target_ids = input_ids[row, positions]
        values = log_probs[row, positions - 1, :].gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        scores.append(float(values.sum(dtype=torch.float32).item()))
    return scores


def finalize_binary_score(
    yes_logprob: float,
    no_logprob: float,
    token_ids: Mapping[str, Sequence[int]],
    *,
    tie_tolerance: float = 1e-8,
    image_grid_thw: Sequence[int] | None = None,
    processed_image_dimensions: Sequence[int] | None = None,
) -> BinaryAnswerScore:
    ids = {"yes": list(token_ids["yes"]), "no": list(token_ids["no"])}
    counts = {key: len(value) for key, value in ids.items()}
    if not math.isfinite(yes_logprob) or not math.isfinite(no_logprob):
        return BinaryAnswerScore(
            yes_logprob=yes_logprob if math.isfinite(yes_logprob) else None,
            no_logprob=no_logprob if math.isfinite(no_logprob) else None,
            candidate_token_ids=ids,
            candidate_token_counts=counts,
            scoring_status="non_finite_score",
            error="one or both complete-answer scores are non-finite",
            image_grid_thw=list(image_grid_thw) if image_grid_thw else None,
            processed_image_dimensions=(
                list(processed_image_dimensions) if processed_image_dimensions else None
            ),
        )
    difference = yes_logprob - no_logprob
    if abs(difference) <= tie_tolerance:
        status = "tie"
        prediction = None
    else:
        status = "ok"
        prediction = "yes" if difference > 0 else "no"
    return BinaryAnswerScore(
        yes_logprob=yes_logprob,
        no_logprob=no_logprob,
        yes_minus_no_logprob=difference,
        prediction_margin=abs(difference),
        predicted_answer=prediction,
        candidate_token_ids=ids,
        candidate_token_counts=counts,
        scoring_status=status,
        image_grid_thw=list(image_grid_thw) if image_grid_thw else None,
        processed_image_dimensions=(list(processed_image_dimensions) if processed_image_dimensions else None),
    )


class BinaryAnswerScorer:
    """Qwen3-VL scorer using deterministic single-example model forwards.

    Qwen3-VL bf16 scores can vary with padded batch shape. Keeping each model
    forward to one image-question makes scores independent of outer runner
    batching and ordering. The fast path still scores both one-token answer
    candidates from the same prompt forward.
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        prompt_template: str,
        tie_tolerance: float = 1e-8,
        answer_candidates: tuple[str, str] = ANSWER_CANDIDATES,
        validate_finite_tensors: bool = False,
        input_observer: Any | None = None,
    ) -> None:
        if answer_candidates != ANSWER_CANDIDATES:
            raise ValueError("the frozen answer candidates are exactly ('Yes', 'No')")
        self.model = model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.prompt_template = prompt_template
        self.tie_tolerance = tie_tolerance
        self.answer_candidates = answer_candidates
        self.validate_finite_tensors = validate_finite_tensors
        self.input_observer = input_observer
        self.tokenizer.padding_side = "left"
        self.model.eval()

    def render_prompt(self, question: str) -> str:
        instruction = self.prompt_template.format(question=question)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": instruction},
                ],
            }
        ]
        return str(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    def tokenize_candidates(self, prompt: str) -> dict[str, list[int]]:
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        result: dict[str, list[int]] = {}
        for key, answer in (("yes", "Yes"), ("no", "No")):
            full_ids = self.tokenizer(prompt + answer, add_special_tokens=False).input_ids
            _, result[key] = candidate_token_span(prompt_ids, full_ids)
        return result

    def score_binary_answers(self, image_path: str, question: str) -> BinaryAnswerScore:
        return self.score_batch([image_path], [question])[0]

    def score_binary_answers_image(self, image: Image.Image, question: str) -> BinaryAnswerScore:
        """Score an already-loaded RGB image through the normal processor path.

        This is the in-memory counterpart of :meth:`score_binary_answers`.
        It exists for pixel-space ablations that must preserve each source
        image's dimensions without materializing replacement images on disk.
        """
        try:
            prompt = self.render_prompt(question)
            tokens = self.tokenize_candidates(prompt)
        except Exception as exc:
            return BinaryAnswerScore(
                candidate_token_ids={"yes": [], "no": []},
                candidate_token_counts={"yes": None, "no": None},
                scoring_status="tokenization_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        try:
            if len(tokens["yes"]) == len(tokens["no"]) == 1:
                return self._score_single_token_images([image], [prompt], [tokens])[0]
            return self._score_complete_sequences_image(image, prompt, tokens)
        except Exception as exc:
            return BinaryAnswerScore(
                candidate_token_ids=tokens,
                candidate_token_counts={key: len(value) for key, value in tokens.items()},
                scoring_status="forward_error",
                error=f"{type(exc).__name__}: {exc}",
            )

    def score_batch(self, image_paths: Sequence[str], questions: Sequence[str]) -> list[BinaryAnswerScore]:
        if len(image_paths) != len(questions):
            raise ValueError("image_paths and questions must have the same length")
        if not image_paths:
            return []

        results: list[BinaryAnswerScore | None] = [None] * len(image_paths)
        valid_indices: list[int] = []
        prompts: list[str] = []
        tokenizations: list[dict[str, list[int]]] = []
        for index, (image_path, question) in enumerate(zip(image_paths, questions)):
            if not Path(image_path).is_file():
                results[index] = BinaryAnswerScore(
                    candidate_token_ids={"yes": [], "no": []},
                    candidate_token_counts={"yes": None, "no": None},
                    scoring_status="missing_image",
                    error=f"image does not exist: {image_path}",
                )
                continue
            try:
                prompt = self.render_prompt(question)
                tokens = self.tokenize_candidates(prompt)
            except Exception as exc:
                results[index] = BinaryAnswerScore(
                    candidate_token_ids={"yes": [], "no": []},
                    candidate_token_counts={"yes": None, "no": None},
                    scoring_status="tokenization_error",
                    error=f"{type(exc).__name__}: {exc}",
                )
                continue
            valid_indices.append(index)
            prompts.append(prompt)
            tokenizations.append(tokens)

        if valid_indices:
            try:
                if all(len(tokens["yes"]) == len(tokens["no"]) == 1 for tokens in tokenizations):
                    scored = [
                        self._score_single_token_batch([image_paths[index]], [prompt], [tokens])[0]
                        for index, prompt, tokens in zip(valid_indices, prompts, tokenizations)
                    ]
                else:
                    scored = [
                        self._score_complete_sequences(image_paths[index], prompt, tokens)
                        for index, prompt, tokens in zip(valid_indices, prompts, tokenizations)
                    ]
                for index, score in zip(valid_indices, scored):
                    results[index] = score
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                for index, tokens in zip(valid_indices, tokenizations):
                    results[index] = BinaryAnswerScore(
                        candidate_token_ids=tokens,
                        candidate_token_counts={key: len(value) for key, value in tokens.items()},
                        scoring_status="forward_error",
                        error=error,
                    )
        return [
            result if result is not None else BinaryAnswerScore(error="internal missing score")
            for result in results
        ]

    def _score_single_token_batch(
        self,
        image_paths: Sequence[str],
        prompts: Sequence[str],
        tokenizations: Sequence[Mapping[str, Sequence[int]]],
    ) -> list[BinaryAnswerScore]:
        images = _load_rgb_images(image_paths)
        try:
            return self._score_single_token_images(images, prompts, tokenizations)
        finally:
            for image in images:
                image.close()

    def _score_single_token_images(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        tokenizations: Sequence[Mapping[str, Sequence[int]]],
    ) -> list[BinaryAnswerScore]:
        import torch

        inputs = self.processor(text=list(prompts), images=list(images), padding=True, return_tensors="pt")
        if self.validate_finite_tensors:
            _assert_finite_tensor_mapping(inputs, context="processed model inputs")
        if self.input_observer is not None:
            self.input_observer(inputs)
        inputs = _move_to_model_device(inputs, self.model)
        with torch.inference_mode():
            output = self.model(**inputs, use_cache=False, logits_to_keep=1)
            logits = output.logits[:, -1, :]
            if self.validate_finite_tensors:
                _assert_finite_tensor(logits, context="decision logits")
            log_probs = torch.log_softmax(logits.float(), dim=-1)
        grids = _image_grids(inputs, len(prompts))
        results = []
        for row, tokens in enumerate(tokenizations):
            yes_score = float(log_probs[row, int(tokens["yes"][0])].item())
            no_score = float(log_probs[row, int(tokens["no"][0])].item())
            grid, dimensions = _grid_metadata(grids[row], self.processor)
            results.append(
                finalize_binary_score(
                    yes_score,
                    no_score,
                    tokens,
                    tie_tolerance=self.tie_tolerance,
                    image_grid_thw=grid,
                    processed_image_dimensions=dimensions,
                )
            )
        return results

    def _score_complete_sequences(
        self,
        image_path: str,
        prompt: str,
        tokenizations: Mapping[str, Sequence[int]],
    ) -> BinaryAnswerScore:
        texts = [prompt + "Yes", prompt + "No"]
        images = _load_rgb_images([image_path, image_path])
        try:
            return self._score_complete_sequences_images(images, texts, tokenizations)
        finally:
            for image in images:
                image.close()

    def _score_complete_sequences_image(
        self,
        image: Image.Image,
        prompt: str,
        tokenizations: Mapping[str, Sequence[int]],
    ) -> BinaryAnswerScore:
        return self._score_complete_sequences_images(
            [image, image], [prompt + "Yes", prompt + "No"], tokenizations
        )

    def _score_complete_sequences_images(
        self,
        images: Sequence[Image.Image],
        texts: Sequence[str],
        tokenizations: Mapping[str, Sequence[int]],
    ) -> BinaryAnswerScore:
        import torch

        inputs = self.processor(text=list(texts), images=list(images), padding=True, return_tensors="pt")
        if self.validate_finite_tensors:
            _assert_finite_tensor_mapping(inputs, context="processed model inputs")
        if self.input_observer is not None:
            self.input_observer(inputs)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        lengths = [len(tokenizations["yes"]), len(tokenizations["no"])]
        non_padding = attention_mask.sum(dim=1).tolist()
        left_padding = [input_ids.shape[1] - int(length) for length in non_padding]
        starts = [
            padding + int(sequence_length) - candidate_length
            for padding, sequence_length, candidate_length in zip(left_padding, non_padding, lengths)
        ]
        inputs = _move_to_model_device(inputs, self.model)
        with torch.inference_mode():
            output = self.model(**inputs, use_cache=False)
        if self.validate_finite_tensors:
            _assert_finite_tensor(output.logits, context="candidate logits")
        scores = score_candidate_tokens_from_logits(output.logits, inputs["input_ids"], starts, lengths)
        grids = _image_grids(inputs, 2)
        grid, dimensions = _grid_metadata(grids[0], self.processor)
        return finalize_binary_score(
            scores[0],
            scores[1],
            tokenizations,
            tie_tolerance=self.tie_tolerance,
            image_grid_thw=grid,
            processed_image_dimensions=dimensions,
        )


def _load_rgb_images(paths: Sequence[str]) -> list[Image.Image]:
    images: list[Image.Image] = []
    try:
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
    except Exception:
        for image in images:
            image.close()
        raise
    return images


def _move_to_model_device(inputs: Any, model: Any) -> Any:
    device = getattr(model, "device", None)
    return inputs.to(device) if device is not None and hasattr(inputs, "to") else inputs


def _assert_finite_tensor(value: Any, *, context: str) -> None:
    import torch

    if isinstance(value, torch.Tensor) and value.is_floating_point():
        invalid = int((~torch.isfinite(value)).sum().item())
        if invalid:
            raise FloatingPointError(f"{context} contains {invalid} NaN/inf values")


def _assert_finite_tensor_mapping(values: Mapping[str, Any], *, context: str) -> None:
    for key, value in values.items():
        _assert_finite_tensor(value, context=f"{context}.{key}")


def _image_grids(inputs: Mapping[str, Any], expected: int) -> list[list[int] | None]:
    grids = inputs.get("image_grid_thw")
    if grids is None:
        return [None] * expected
    values = grids.detach().cpu().tolist() if hasattr(grids, "detach") else list(grids)
    return [list(map(int, value)) for value in values]


def _grid_metadata(grid: Sequence[int] | None, processor: Any) -> tuple[list[int] | None, list[int] | None]:
    if grid is None:
        return None, None
    patch_size = int(getattr(processor.image_processor, "patch_size", 16))
    values = list(map(int, grid))
    return values, [values[2] * patch_size, values[1] * patch_size]
