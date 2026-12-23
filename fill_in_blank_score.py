from __future__ import annotations

import re
from typing import Any

_BLANK_SEP_RE = re.compile(r"[;；]+")
_NUM_PREFIX_RE = re.compile(r"^[（(]\s*\d+\s*[）)]\s*")
_NUM_SPLIT_RE = re.compile(r"[（(]\s*\d+\s*[）)]")
_LATEX_WRAP_RE = re.compile(
    r"\\(?:mathrm|text|operatorname|mathbf|mathit|textrm)\{([^{}]*)\}"
)
_NUMERIC_BLANK_RE = re.compile(
    r"^[+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?[a-z0-9%°℃μµ/.\-+]*$",
    re.I,
)
_NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_TERM_OPTIONAL_SUFFIXES = ("型位错", "位错", "型")


def _clean_part(text: str) -> str:
    return _NUM_PREFIX_RE.sub("", (text or "").strip()).strip()


def split_fill_in_parts(text: str) -> list[str]:
    t = (text or "").strip()
    if not t:
        return []
    parts = [_clean_part(p) for p in _BLANK_SEP_RE.split(t) if _clean_part(p)]
    if len(parts) <= 1:
        numbered = [_clean_part(p) for p in _NUM_SPLIT_RE.split(t) if _clean_part(p)]
        if len(numbered) > 1:
            parts = numbered
    return parts if parts else [t]


def _split_commas_outside_parens(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text or "":
        if ch in "（([【":
            depth += 1
            buf.append(ch)
        elif ch in "）)]】":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ",，" and depth == 0:
            item = _clean_part("".join(buf))
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    item = _clean_part("".join(buf))
    if item:
        parts.append(item)
    return parts


def _align_actual_parts(expected: list[str], actual_text: str) -> list[str]:
    actual = split_fill_in_parts(actual_text)
    n = len(expected)
    if n > 1 and len(actual) != n:
        comma_parts = _split_commas_outside_parens(actual_text)
        if len(comma_parts) == n:
            return comma_parts
    return actual


def _normalize_punctuation(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"\s+", "", t)
    return t.replace("／", "/").replace("％", "%").replace("（", "(").replace("）", ")")


def _normalize_term_for_equivalence(text: str) -> str:
    t = _normalize_punctuation(text)
    changed = True
    while changed and t:
        changed = False
        for suffix in _TERM_OPTIONAL_SUFFIXES:
            if len(t) > len(suffix) and t.endswith(suffix):
                t = t[: -len(suffix)]
                changed = True
                break
    return t.casefold()


def terms_equivalent(reference: str, actual: str) -> bool:
    ref = (reference or "").strip()
    act = (actual or "").strip()
    if not act:
        return False
    if _normalize_punctuation(ref) == _normalize_punctuation(act):
        return True
    return _normalize_term_for_equivalence(ref) == _normalize_term_for_equivalence(act)


def _normalize_blank(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^空\s*\d+\s*[:：]\s*", "", t)
    t = t.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    t = t.replace("$", "").replace("*", "")
    t = t.replace("\\>", ">").replace("\\<", "<").replace("\\=", "=")
    for _ in range(6):
        nxt = _LATEX_WRAP_RE.sub(r"\1", t)
        nxt = re.sub(r"\\(?:mathrm|text|operatorname|mathbf|mathit|textrm)\s*", "", nxt)
        if nxt == t:
            break
        t = nxt
    t = t.replace("\\cdot", "").replace("\\times", "").replace("·", "")
    t = t.replace("\\,", "").replace("\\;", "").replace("\\!", "").replace("\\ ", "")
    t = t.replace("{", "").replace("}", "").replace("_", "").replace("^", "")
    t = t.replace("\\", "")
    t = re.sub(r"\s+", "", t)
    t = t.replace("＞", ">").replace("＜", "<").replace("＝", "=")
    t = t.replace("／", "/").replace("％", "%").replace("（", "(").replace("）", ")")
    return t.casefold()


def _numeric_blank_equal(expected: str, actual: str) -> bool:
    left = _normalize_blank(expected)
    right = _normalize_blank(actual)
    if not (_NUMERIC_BLANK_RE.match(left) and _NUMERIC_BLANK_RE.match(right)):
        return False
    left_n = _NUMBER_RE.search(left)
    right_n = _NUMBER_RE.search(right)
    if left_n is None or right_n is None:
        return False
    try:
        a = float(left_n.group(0))
        b = float(right_n.group(0))
    except ValueError:
        return False
    if abs(a - b) > max(0.05, 0.02 * max(abs(a), abs(b))):
        return False
    left_unit = left[left_n.end() :]
    right_unit = right[right_n.end() :]
    return left_unit == right_unit or not left_unit or not right_unit


def _blank_correct(expected: str, actual: str) -> bool:
    if not (actual or "").strip():
        return False
    if actual == expected:
        return True
    left = _normalize_blank(expected)
    right = _normalize_blank(actual)
    if left and left == right:
        return True
    if terms_equivalent(left, right):
        return True
    return _numeric_blank_equal(expected, actual)


def score_fill_in_blank(
    reference_answer: str,
    model_answer: str,
) -> tuple[float | None, dict[str, Any] | None]:
    expected = split_fill_in_parts(reference_answer)
    if not expected:
        return None, None
    actual = _align_actual_parts(expected, model_answer)
    n = len(expected)
    correct_n = sum(
        1 for i in range(n) if i < len(actual) and _blank_correct(expected[i], actual[i])
    )
    score = round(correct_n / n, 4)
    is_exact = correct_n == n
    return score, {
        "kind": "fill_in_blank",
        "score": score,
        "points": float(correct_n),
        "max_points": float(n),
        "blanks_total": n,
        "blanks_correct": correct_n,
        "expected": expected,
        "actual": actual[:n] if len(actual) >= n else actual + [""] * (n - len(actual)),
        "match": "exact" if is_exact else "partial",
    }


def numbers_equivalent(reference: str, actual: str, *, rel_tol: float = 0.02, abs_tol: float = 0.05) -> bool:
    import math

    def _num(text: str) -> float | None:
        m = _NUMBER_RE.search((text or "").replace(",", ""))
        if not m:
            return None
        try:
            return float(m.group(0))
        except ValueError:
            return None

    a, b = _num(reference), _num(actual)
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def blank_answers_equivalent(reference: str, actual: str) -> tuple[bool, str]:
    ref = (reference or "").strip()
    act = (actual or "").strip()
    if not act:
        return False, ""
    if _normalize_punctuation(ref) == _normalize_punctuation(act):
        return True, "与标准一致"
    if terms_equivalent(ref, act):
        return True, "术语简写/全称等价"
    if numbers_equivalent(ref, act):
        return True, "数值在舍入容差内"
    return False, ""


def fill_in_is_correct(score: float | None) -> bool | None:
    if score is None:
        return None
    if score >= 1.0:
        return True
    if score <= 0.0:
        return False
    return None