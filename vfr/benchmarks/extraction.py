"""Frozen zero-shot extractor with explicit final-channel parsing."""

import json
import os
import random
from vfr.io import ROOT
from .routing import run_checkpoint

NONE_RUBRIC = (
    "Output NONE when the response (i) ends or is cut off before committing to a single option, "
    "or (ii) states that no option is correct or declines to choose. "
    "A letter mentioned in reasoning is not a commitment."
)


def messages_for(item, cfg):
    template = (ROOT / cfg["prompt_files"][item["benchmark"]]).read_text()
    assert NONE_RUBRIC in template
    assert "Example" not in template and "similar" not in template and "Answer:" not in template
    # Never silently escape, truncate or delete supplied text to fit delimiters.
    for text in [item["question"], item["response"], *item["options"].values()]:
        if any(
            tag in text
            for tag in ("<question>", "</question>", "<options>", "</options>", "<response>", "</response>")
        ):
            raise RuntimeError("Input collides with reserved delimiters; stop rather than rewrite it")
    prompt = template.format(
        question=item["question"],
        response=item["response"],
        options="\n".join(f"{k}. {v}" for k, v in item["options"].items()),
        allowed_labels=", ".join(item["options"]),
    )
    return [dict(role="system", content=cfg["system_prompt"]), dict(role="user", content=prompt)]


def parse_final(ids, tokenizer, allowed):
    parsed = parse_generated(ids, tokenizer, allowed)
    parsed["status"] = "PARSE_FAIL" if parsed["parse_error"] else "OK"
    if parsed["parse_error"]:
        parsed["label"] = "PARSE_FAIL"
    return parsed


def parse_generated(ids, tokenizer, allowed):
    """Parse ATEM channels; only a whole final user label can be accepted.

    The chat template ends in '<|start|>assistant'. Header tokens are generated;
    to=self bodies are counted, never searched for a choice. Invalid final
    formats remain errors, not NONE. No choice letter is extracted from prose.
    """
    special = {
        s: tokenizer.convert_tokens_to_ids(s)
        for s in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>")
    }
    message, start = special["<|message|>"], special["<|start|>"]
    ends = {special[s] for s in ("<|eom|>", "<|eot|>", "<|end_of_text|>")}
    cursor, reasoning, final = 0, 0, None
    error = None
    while cursor < len(ids):
        try:
            body_start = ids.index(message, cursor)
        except ValueError:
            error = "incomplete_header"
            break
        header = tokenizer.decode(ids[cursor:body_start], skip_special_tokens=False).strip()
        header = header.removeprefix("assistant").strip()
        recipient = "self" if header == "to=self" else "user" if header in ("", "to=user") else "invalid"
        body_end = next((i for i in range(body_start + 1, len(ids)) if ids[i] in ends), len(ids))
        body_ids = ids[body_start + 1 : body_end]
        if recipient == "self":
            reasoning += len(body_ids)
        elif recipient == "user":
            if final is not None:
                error = "multiple_final_answers"
                break
            final = tokenizer.decode(body_ids, skip_special_tokens=False).strip()
        else:
            error = f"unexpected_header:{header}"
            break
        if body_end == len(ids):
            error = "unterminated_message"
            break
        ending = ids[body_end]
        cursor = body_end + 1
        if ending in (special["<|eot|>"], special["<|end_of_text|>"]):
            if cursor != len(ids):
                error = "trailing_tokens_after_turn_end"
            break
        if cursor < len(ids) and ids[cursor] == start:
            cursor += 1
    if not error and final not in [*allowed, "NONE"]:
        error = "final_not_exact_allowed_label"
    return dict(
        label=final if not error else None, parse_error=error, final_text=final, reasoning_tokens=reasoning
    )


class Muse:
    def __init__(self, snapshot=None):
        import torch
        from transformers import AutoTokenizer, GenerationConfig, MuseGlimmerForConditionalGeneration

        self.cfg = cfg = json.loads((ROOT / "configs/muse.json").read_text())
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(cfg["seed"])
        random.seed(cfg["seed"])
        source = snapshot or cfg["model_id"]
        revision = None if snapshot else cfg["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
        self.model = MuseGlimmerForConditionalGeneration.from_pretrained(
            source,
            revision=revision,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=cfg["attention_implementation"],
        )
        self.model.eval()
        self.model.requires_grad_(False)
        assert all(not p.is_floating_point() or p.dtype == torch.bfloat16 for p in self.model.parameters())
        self.generation = GenerationConfig(
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            max_new_tokens=cfg["max_new_tokens"],
            use_cache=True,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.model.generation_config.pad_token_id,
            bos_token_id=self.model.generation_config.bos_token_id,
        )

    def infer(self, items):
        import torch

        answers = []
        for item in items:
            torch.manual_seed(self.cfg["seed"])
            prompt = self.tokenizer.apply_chat_template(
                messages_for(item, self.cfg),
                tokenize=False,
                add_generation_prompt=True,
                reasoning_strength=self.cfg["reasoning_strength"],
            )
            encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            assert not set(encoded) - {"input_ids", "attention_mask", "token_type_ids"}
            encoded.pop("token_type_ids", None)
            encoded = encoded.to(self.model.get_input_embeddings().weight.device)
            n = encoded.input_ids.shape[1]
            if n + self.cfg["max_new_tokens"] > self.model.config.text_config.max_position_embeddings:
                raise RuntimeError("Context overflow; never truncate supplied text")
            # Verify complete question/response delivery before every inference.
            decoded_input = self.tokenizer.decode(
                encoded.input_ids[0].tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            assert item["question"] in decoded_input and item["response"] in decoded_input
            with torch.inference_mode():
                output = self.model.generate(**encoded, generation_config=self.generation, logits_to_keep=1)
            ids = output[0, n:].cpu().tolist()
            parsed = parse_final(ids, self.tokenizer, list(item["options"]))

            answers.append(dict(request_id=item["request_id"], **parsed))
        return answers


def extract(rows, snapshot=None, uniform=False):
    items = [
        dict(
            request_id=r["request_id"],
            benchmark=r["benchmark"],
            question=r["question"],
            options=r["options"],
            response=r["response"],
        )
        for r in rows
    ]
    model = Muse(snapshot)
    if uniform:
        results = model.infer(items)
    else:
        results, _ = run_checkpoint(items, model.infer)
    for row, result in zip(rows, results, strict=True):
        assert row["request_id"] == result["request_id"]
        yield dict(result, correct=result["label"] == row["gold"])
