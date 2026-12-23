"""Single-question calls with bounded retries and categorical output only."""

import base64
from http.client import HTTPException
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request

from .prompt import JUDGE_INSTRUCTION, build_judge_prompt, normalize_question
from .committee import normalize_answer, ALLOWED_ANSWERS

JUDGES = ("claude", "gemini", "seed")
MAX_ATTEMPTS = 5


class ProviderError(RuntimeError):
    """A safe diagnostic. Never forward a provider body, URL or request headers."""


def post(url, headers, payload):
    request = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def parse(judge, data):
    """Mirror the original finish-reason checks. An empty string is a final missing vote."""
    if judge == "claude":
        reason = data.get("stop_reason")
        if reason == "refusal":
            return ""
        texts = [
            p.get("text") for p in data.get("content", []) if isinstance(p, dict) and p.get("type") == "text"
        ]
        normal, truncated = ("end_turn", "stop_sequence"), ("max_tokens",)
    elif judge == "gemini":
        if (data.get("promptFeedback") or {}).get("blockReason"):
            return ""
        (candidate,) = data["candidates"]
        reason = candidate.get("finishReason")
        if reason in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION", "MALFORMED_FUNCTION_CALL"):
            return ""
        parts = (candidate.get("content") or {}).get("parts", [])
        texts = [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
        normal, truncated = ("STOP",), ("MAX_TOKENS",)
    else:
        (choice,) = data["choices"]
        reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        if reason in ("content_filter", "safety") or message.get("refusal") or message.get("tool_calls"):
            return ""
        texts = [message.get("content")]
        normal, truncated = ("stop", "end_turn"), ("length", "max_tokens")

    if reason is None:
        raise ValueError("Missing finish reason")
    if reason not in normal + truncated:
        return ""
    try:
        (text,) = texts
        if not isinstance(text, str):
            raise ValueError("Missing text")
        return normalize_answer(text).answer
    except ValueError:
        # A truncated reply is usable only if it already contains the exact enum.
        if reason in truncated:
            return ""
        raise


def ask(judge, url, headers, payload):
    malformed = False
    for attempt in range(MAX_ATTEMPTS):
        try:
            data = post(url, headers, payload)
            return parse(judge, data)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and not 500 <= exc.code < 600:
                raise ProviderError(f"{judge} rejected the request (HTTP {exc.code})") from None
        except (OSError, HTTPException):
            # Includes timeouts, connection resets, URLError and incomplete reads.
            pass
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
            # The original committee allowed one retry for a malformed answer.
            if malformed or attempt + 1 == MAX_ATTEMPTS:
                return ""
            malformed = True
        except Exception:
            raise ProviderError(f"{judge} request failed") from None
        if attempt + 1 < MAX_ATTEMPTS:
            time.sleep(2**attempt)
    raise ProviderError(f"{judge} unavailable after {MAX_ATTEMPTS} attempts")


def requests_for(auth, image, mime, question):
    text = build_judge_prompt(question)[len(JUDGE_INSTRUCTION) :]
    block = dict(type="image", source=dict(type="base64", media_type=mime, data=image))
    yield (
        "claude",
        "https://api.anthropic.com/v1/messages",
        {"x-api-key": auth["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
        dict(
            model="claude-sonnet-5",
            max_tokens=8,
            system=[dict(type="text", text=JUDGE_INSTRUCTION)],
            messages=[dict(role="user", content=[block, dict(type="text", text=text)])],
        ),
    )

    parts = [dict(inlineData=dict(mimeType=mime, data=image)), dict(text=question)]
    yield (
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent",
        {"x-goog-api-key": auth["GOOGLE_API_KEY"]},
        dict(
            systemInstruction=dict(parts=[dict(text=JUDGE_INSTRUCTION)]),
            contents=[dict(role="user", parts=parts)],
            generationConfig=dict(
                maxOutputTokens=128,
                responseMimeType="text/x.enum",
                responseSchema=dict(type="STRING", enum=list(ALLOWED_ANSWERS)),
                thinkingConfig=dict(thinkingLevel="MINIMAL", includeThoughts=False),
            ),
        ),
    )

    block = dict(type="image_url", image_url=dict(url=f"data:{mime};base64,{image}", detail="high"))
    yield (
        "seed",
        "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
        {"Authorization": "Bearer " + auth["BYTEDANCE_API_KEY"]},
        dict(
            model=auth["SEED_MODEL"],
            stream=False,
            max_completion_tokens=1024,
            thinking=dict(type="disabled"),
            messages=[
                dict(role="system", content=JUDGE_INSTRUCTION),
                dict(role="user", content=[block, dict(type="text", text=question)]),
            ],
        ),
    )


def votes(path, questions, results=None, checkpoint=None):
    """Save each cell before advancing, including terminal refusals."""
    if results is None:
        results = {judge: [None, None] for judge in JUDGES}
    if checkpoint is None:

        def checkpoint(_):
            pass

    if all(value is not None for pair in results.values() for value in pair):
        return results
    mime = mimetypes.guess_type(path)[0]
    image = base64.b64encode(path.read_bytes()).decode("ascii")
    auth = {
        k: os.environ.get(k)
        for k in ("ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "BYTEDANCE_API_KEY", "SEED_MODEL")
    }
    if not all(auth.values()):
        raise ProviderError("Set all four committee environment variables")
    for i, slot in enumerate(("q1", "q2")):
        question = normalize_question(questions[slot])
        for judge, url, headers, payload in requests_for(auth, image, mime, question):
            if results[judge][i] is not None:
                continue
            # Reserve before sending. After a hard interruption the provider may
            # have charged for the call, so an unknown outcome goes to review.
            results[judge][i] = ""
            checkpoint(results)
            try:
                results[judge][i] = ask(judge, url, headers, payload)
            except ProviderError:
                results[judge][i] = None
                checkpoint(results)
                raise
            checkpoint(results)
    return results
