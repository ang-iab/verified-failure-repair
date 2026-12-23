"""Uncached single-question calls. Only the normalized vote leaves this module."""

import base64
import json
import mimetypes
import os
import urllib.request

from .prompt import JUDGE_INSTRUCTION, build_judge_prompt, normalize_question
from .committee import normalize_answer, ALLOWED_ANSWERS


def post(url, headers, payload):
    request = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def votes(path, questions):
    mime = mimetypes.guess_type(path)[0]
    image = base64.b64encode(path.read_bytes()).decode("ascii")
    auth = {
        k: os.environ[k] for k in ("ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "BYTEDANCE_API_KEY", "SEED_MODEL")
    }
    if not all(auth.values()):
        raise ValueError("Set all four committee environment variables")
    results = {"claude": [], "gemini": [], "seed": []}
    for slot in ("q1", "q2"):
        question = normalize_question(questions[slot])
        text = build_judge_prompt(question)[len(JUDGE_INSTRUCTION) :]
        block = dict(type="image", source=dict(type="base64", media_type=mime, data=image))
        data = post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": auth["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            dict(
                model="claude-sonnet-5",
                max_tokens=8,
                system=[dict(type="text", text=JUDGE_INSTRUCTION)],
                messages=[dict(role="user", content=[block, dict(type="text", text=text)])],
            ),
        )
        answer = "".join(p["text"] for p in data["content"] if p["type"] == "text")
        results["claude"].append(normalize_answer(answer).answer)

        parts = [dict(inlineData=dict(mimeType=mime, data=image)), dict(text=question)]
        data = post(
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
        answer = data["candidates"][0]["content"]["parts"][-1]["text"]
        results["gemini"].append(normalize_answer(answer).answer)

        block = dict(type="image_url", image_url=dict(url=f"data:{mime};base64,{image}", detail="high"))
        data = post(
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
        results["seed"].append(normalize_answer(data["choices"][0]["message"]["content"]).answer)
    return results
