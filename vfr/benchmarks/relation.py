from copy import deepcopy
from .whatsup import CONFIG

APPEND_REASONING = CONFIG["describe_suffix"]
CHOICES = {"First", "Second"}
SWAP = {"First": "Second", "Second": "First"}


def intervene(task, probe):
    result = deepcopy(task)
    assert task["task"] == "image" and task["label"] in CHOICES
    assert [m["type"] for m in task["messages"]] == ["image", "image", "text"]
    assert task["messages"][2]["value"].endswith("Choices: First, Second.")
    if probe == "reasoning":
        result["messages"][2]["value"] += " " + APPEND_REASONING
    elif probe == "swapped":
        result["messages"][:2] = list(reversed(result["messages"][:2]))
        result["label"] = SWAP[task["label"]]
    else:
        raise ValueError(probe)
    return result
