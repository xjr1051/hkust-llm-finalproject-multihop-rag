"""Tolerant JSON extraction for model outputs.

Models occasionally wrap their JSON in markdown fences or add a trailing
sentence.  We extract the first balanced JSON object (or array) from the text.
"""

from __future__ import annotations

import json
import re
from typing import Any


def extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    # Strip markdown fences if present.
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    # Fast path: whole string is JSON.
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list):
            return {"value": obj}
    except json.JSONDecodeError:
        pass

    # Fall back to scanning for the first balanced {...} or [...].
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        while start != -1:
            depth = 0
            in_str = False
            esc = False
            for i in range(start, len(cleaned)):
                c = cleaned[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                    continue
                if c == '"':
                    in_str = True
                elif c == open_ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cleaned[start : i + 1])
                            if isinstance(obj, (dict, list)):
                                if isinstance(obj, list):
                                    return {"value": obj}
                                return obj
                        except json.JSONDecodeError:
                            break
                        break
            start = cleaned.find(open_ch, start + 1)
    return None
