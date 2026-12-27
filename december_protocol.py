"""与 12 月评测发布一致的答题 prompt 与客观题判分（独立拷贝，不依赖平台）。"""
from __future__ import annotations

import json
import re
from typing import Any

from fill_in_blank_score import fill_in_is_correct, score_fill_in_blank

MAX_TOKENS_DEFAULT = 16384

_BASE = (
    "你是材料领域专家。独立解答用户给出的题目，用中文作答。"
    "保留 LaTeX 数学公式，用 $...$ 或 $$...$$ 定界。"
)

_TAILS = {
    "single_choice": (
        "本题为单选题：正文只写最终选项，不要解题过程。"
        "最后一行单独写「最终答案：」后接一个选项字母，例如「最终答案：A」。"
    ),
    "multiple_choice": (
        "本题为多选题：正文只写最终选项，不要解题过程。"
        "最后一行单独写「最终答案：」后接全部正确项字母，英文逗号分隔，例如「最终答案：A,C」。"
    ),
    "true_false": (
        "本题为判断题：正文只写结论，不要解题过程。"
        "最后一行单独写「最终答案：」后写 正确 或 错误。"
    ),
    "fill_in_blank": (
        "本题为填空题：正文只写各空答案，不要解题过程。"
        "最后一行单独写「最终答案：」后给出填空结果（多空用英文逗号或按空序说明）。"
    ),
    "short_answer": "本题为简答题：写出答案与必要推导或计算过程。",
}

_FINAL_ANSWER_LINE_RE = re.compile(r"最终答案[：:]\s*(.+?)\s*$", re.MULTILINE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_ANSWER_JSON_RE = re.compile(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)"', re.DOTALL)

_TRUE = {"true", "yes", "正确", "是", "对", "t", "correct", "right", "√", "✓"}
_FALSE = {"false", "no", "错误", "否", "错", "f", "incorrect", "wrong", "×", "✗"}


def system_prompt(qtype: str) -> str:
    return _BASE + _TAILS.get(qtype, "写出答案与必要推导。")


def _regex_extract_json_answer(text: str) -> str | None:
    m = _ANSWER_JSON_RE.search(text)
    if m:
        return m.group(1).strip() or None
    m = re.search(r'"answer"\s*:\s*(true|false)\b', text, re.IGNORECASE)
    return m.group(1) if m else None


def _iter_json_candidates(text: str):
    yield text
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        yield fence.group(1)
    i, j = text.find("{"), text.rfind("}")
    if i != -1 and j > i:
        yield text[i : j + 1]


def extract_answer_fields(content: str) -> tuple[str | None, str | None]:
    raw = (content or "").strip()
    if not raw:
        return None, None
    for candidate in _iter_json_candidates(raw):
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            a, e = data.get("answer"), data.get("explanation")
            return (
                str(a).strip() if a is not None else None,
                str(e).strip() if e is not None else None,
            )
    got = _regex_extract_json_answer(raw)
    if got:
        return got[:2000], None
    return raw[:2000], None


def extract_december_answer(content: str) -> tuple[str | None, str | None]:
    raw = (content or "").strip()
    if not raw:
        return None, None
    matches = [m.group(1).strip() for m in _FINAL_ANSWER_LINE_RE.finditer(raw) if m.group(1).strip()]
    if matches:
        return matches[-1][:2000], None
    parsed = extract_answer_fields(raw)
    if parsed[0] is not None:
        return parsed
    return raw[:2000], None


def _infer_bool(text: str) -> bool | None:
    inner = _regex_extract_json_answer(text)
    if inner:
        low = inner.strip().lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
    low = text.strip().lower()
    head = re.split(r"[^a-z\u4e00-\u9fff]+", low, maxsplit=1)[0]
    if head in _TRUE:
        return True
    if head in _FALSE:
        return False
    has_t = any(len(t) > 1 and t in low for t in _TRUE)
    has_f = any(len(t) > 1 and t in low for t in _FALSE)
    if has_t and not has_f:
        return True
    if has_f and not has_t:
        return False
    return None


def _norm_choice(raw: str, allowed: list[str]) -> list[str]:
    allowed_set = {a.upper() for a in allowed if a}
    keys = [t for t in re.split(r"[^A-Z]+", raw.upper()) if t in allowed_set]
    seen: set[str] = set()
    out: list[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _split_reference_keys(reference: str) -> list[str]:
    if not reference:
        return []
    return [part.strip().upper() for part in reference.split(",") if part.strip()]


def score_objective(snapshot: dict[str, Any], parsed: str | None) -> tuple[bool | None, dict[str, Any] | None]:
    if parsed is None:
        return None, None
    actual = str(parsed).strip()
    if not actual:
        return None, None
    qtype = snapshot.get("type")
    ref = snapshot.get("reference_answer") or ""
    if qtype == "single_choice":
        keys = _norm_choice(actual, snapshot.get("option_keys", []))
        exp = _split_reference_keys(ref)
        actual_key = keys[0] if keys else None
        ok = bool(exp) and actual_key == exp[0]
        return ok, {
            "kind": "single_choice",
            "expected": ",".join(exp),
            "actual": actual_key or "",
            "match": "exact" if ok else ("empty" if not actual_key else "wrong"),
            "points": 1.0 if ok else 0.0,
            "max_points": 1.0,
        }
    if qtype == "multiple_choice":
        keys = set(_norm_choice(actual, snapshot.get("option_keys", [])))
        expected_set = set(_split_reference_keys(ref))
        if not expected_set:
            return None, None
        if keys == expected_set:
            match = "exact"
        elif keys and keys.issubset(expected_set):
            match = "partial"
        elif keys and keys & expected_set:
            match = "overlap"
        else:
            match = "wrong"
        if match == "exact":
            points = 1.0
        elif match == "partial":
            points = 0.5
        else:
            points = 0.0
        return match == "exact", {
            "kind": "multiple_choice",
            "expected": ",".join(sorted(expected_set)),
            "actual": ",".join(sorted(keys)),
            "match": match,
            "points": points,
            "max_points": 1.0,
        }
    if qtype == "true_false":
        a_norm = actual.strip().lower()
        r_norm = ref.strip().lower()
        ab = None
        rb = None
        if a_norm in _TRUE:
            ab = True
        elif a_norm in _FALSE:
            ab = False
        else:
            ab = _infer_bool(actual)
        if r_norm in _TRUE:
            rb = True
        elif r_norm in _FALSE:
            rb = False
        if ab is None or rb is None:
            return None, {"kind": "true_false", "expected": ref, "actual": actual, "match": "unparseable"}
        ok = ab == rb
        return ok, {
            "kind": "true_false",
            "expected": "正确" if rb else "错误",
            "actual": "正确" if ab else "错误",
            "match": "exact" if ok else "wrong",
            "points": 1.0 if ok else 0.0,
            "max_points": 1.0,
        }
    if qtype == "fill_in_blank":
        score, detail = score_fill_in_blank(ref, actual)
        if detail is None:
            return None, None
        return fill_in_is_correct(score), detail
    return None, None