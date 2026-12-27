#!/usr/bin/env python3
"""汇总 december-eval-pack 评测结果，同时输出严格全对率（strict）与按点部分分（mean_norm）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

QTYPES = ("single_choice", "multiple_choice", "true_false", "fill_in_blank", "short_answer")


def score_row(row: dict[str, Any]) -> tuple[float | None, float | None, float | None, bool | None]:
    """Return (norm_score, points, max_points, strict_correct) for one result row."""
    if row.get("error"):
        return None, None, None, None
    qtype = row.get("type")
    if qtype == "short_answer":
        se = row.get("short_eval") or {}
        if se.get("status") != "done":
            return None, None, None, None
        pts = float(se.get("ai_total") or 0.0)
        mx = float(se.get("ai_max") or 0.0)
        norm = (pts / mx) if mx > 0 else 0.0
        strict = mx > 0 and abs(pts - mx) < 1e-6
        return norm, pts, mx, strict
    detail = row.get("score_detail")
    if not isinstance(detail, dict) or "points" not in detail or "max_points" not in detail:
        return 0.0, 0.0, 1.0, False
    pts = float(detail["points"])
    mx = float(detail["max_points"])
    norm = (pts / mx) if mx > 0 else 0.0
    strict = bool(row.get("is_correct") is True)
    return norm, pts, mx, strict


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    norms: list[float] = []
    stricts: list[float] = []
    pts_sum = 0.0
    mx_sum = 0.0
    for row in rows:
        norm, pts, mx, strict = score_row(row)
        if norm is not None and pts is not None and mx is not None and strict is not None:
            norms.append(norm)
            stricts.append(1.0 if strict else 0.0)
            pts_sum += pts
            mx_sum += mx
    n = len(norms)
    return {
        "total": len(rows),
        "graded": n,
        "strict_accuracy": round(sum(stricts) / n, 6) if n else None,
        "mean_norm": round(sum(norms) / n, 6) if n else None,
        "point_rate": round(pts_sum / mx_sum, 6) if mx_sum > 0 else None,
        "points": round(pts_sum, 2),
        "max_points": round(mx_sum, 2),
    }


def _has_images(q: dict[str, Any]) -> bool:
    if q.get("is_multimodal") or q.get("image_files") or q.get("prompt_images"):
        return True
    stem = str(q.get("stem") or "")
    return "![" in stem and "](" in stem


def summarize_model_rows(
    model_id: str,
    rows: list[dict[str, Any]],
    question_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    meta_map = question_meta or {}
    retried_x2 = sum(1 for r in rows if (r.get("meta") or {}).get("first_finish_reason") == "length")
    still_trunc = sum(
        1
        for r in rows
        if (r.get("meta") or {}).get("finish_reason") == "length" or r.get("finish_reason") == "length"
    )
    empty_content = sum(1 for r in rows if not (r.get("raw_content") or "").strip())
    api_errors = sum(1 for r in rows if r.get("error"))
    blocked = sum(
        1
        for r in rows
        if r.get("type") == "short_answer"
        and (r.get("short_eval") or {}).get("reason") == "question_check_failed"
    )
    judge_errors = sum(
        1
        for r in rows
        if r.get("type") == "short_answer" and (r.get("short_eval") or {}).get("status") == "error"
    )

    out: dict[str, Any] = {
        "model": model_id,
        "overall": aggregate(rows),
        "by_qtype": {qt: aggregate([r for r in rows if r.get("type") == qt]) for qt in QTYPES},
        "diagnostics": {
            "api_errors": api_errors,
            "agent1_blocked": blocked,
            "judge_errors": judge_errors,
            "retried_x2": retried_x2,
            "still_truncated": still_trunc,
            "empty_content": empty_content,
        },
    }
    if meta_map:
        mm_rows = [r for r in rows if _has_images(meta_map.get(str(r.get("id")), {}))]
        txt_rows = [r for r in rows if not _has_images(meta_map.get(str(r.get("id")), {}))]
        if mm_rows and txt_rows:
            out["text_only"] = aggregate(txt_rows)
            out["multimodal"] = aggregate(mm_rows)
    return out


def _fmt(v: float | None) -> str:
    return f"{v * 100:.2f}%" if v is not None else "—"


def render_markdown(summaries: list[dict[str, Any]]) -> str:
    ordered = sorted(
        summaries,
        key=lambda s: (s["overall"]["strict_accuracy"] or -1.0, s["overall"]["mean_norm"] or -1.0),
        reverse=True,
    )
    has_mm = any("multimodal" in s for s in ordered)

    lines = [
        "# Evaluation Summary (Strict Accuracy & Partial-Credit Mean)",
        "",
        "- **严格全对率 (`strict_accuracy`)**：客观题全对、填空全空对、简答全部评分点 1/1 记 1，否则记 0。",
        "- **按点部分分均分 (`mean_norm`)**：多选漏选 0.5、填空按空得分比例、简答按 `ai_total / ai_max` 后对所有有效题求均值。",
        "- **按点总分率 (`point_rate`)**：`sum(points) / sum(max_points)`。",
        "",
        "## 1. Overall",
        "",
    ]
    if has_mm:
        lines.append(
            "| Model | Graded | **Strict Acc** | **Mean Norm** | Point Rate | Text (Strict / Norm) | Multimodal (Strict / Norm) | Trunc (x2 / still) | Blocked | Errors |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        lines.append(
            "| Model | Graded | **Strict Acc** | **Mean Norm** | Point Rate | Trunc (x2 / still) | Blocked | Errors |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for s in ordered:
        o = s["overall"]
        d = s["diagnostics"]
        errs = d["api_errors"] + d["judge_errors"]
        if has_mm:
            tx = s.get("text_only") or {}
            mm = s.get("multimodal") or {}
            lines.append(
                f"| `{s['model']}` | {o['graded']}/{o['total']} | **{_fmt(o['strict_accuracy'])}** "
                f"| **{_fmt(o['mean_norm'])}** | {_fmt(o['point_rate'])} "
                f"| {_fmt(tx.get('strict_accuracy'))} / {_fmt(tx.get('mean_norm'))} "
                f"| {_fmt(mm.get('strict_accuracy'))} / {_fmt(mm.get('mean_norm'))} "
                f"| {d['retried_x2']} / {d['still_truncated']} | {d['agent1_blocked']} | {errs} |"
            )
        else:
            lines.append(
                f"| `{s['model']}` | {o['graded']}/{o['total']} | **{_fmt(o['strict_accuracy'])}** "
                f"| **{_fmt(o['mean_norm'])}** | {_fmt(o['point_rate'])} "
                f"| {d['retried_x2']} / {d['still_truncated']} | {d['agent1_blocked']} | {errs} |"
            )

    lines.extend(
        [
            "",
            "## 2. By Question Type (Strict / Mean Norm)",
            "",
            "| Model | single_choice | multiple_choice | true_false | fill_in_blank | short_answer |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in ordered:
        bq = s["by_qtype"]
        cells = [
            f"{_fmt(bq[qt]['strict_accuracy'])} / {_fmt(bq[qt]['mean_norm'])}"
            if bq[qt]["total"] > 0
            else "—"
            for qt in QTYPES
        ]
        lines.append(f"| `{s['model']}` | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def summarize_files(
    result_files: list[Path],
    *,
    questions_path: Path | None = None,
    output_md: Path | None = None,
    output_json: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    q_meta: dict[str, dict[str, Any]] = {}
    if questions_path and questions_path.is_file():
        for line in questions_path.open(encoding="utf-8"):
            line = line.strip()
            if line:
                rec = json.loads(line)
                q_meta[str(rec["id"])] = rec

    summaries: list[dict[str, Any]] = []
    for path in result_files:
        rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        if not rows:
            continue
        model_id = str(rows[0].get("model") or path.stem)
        summaries.append(summarize_model_rows(model_id, rows, q_meta or None))

    md = render_markdown(summaries)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(md, encoding="utf-8")
    return summaries, md


def main() -> None:
    p = argparse.ArgumentParser(description="汇总 results_*.jsonl，同时输出严格全对率与按点部分分")
    p.add_argument("--results-dir", default="out", help="包含 results_*.jsonl 的目录")
    p.add_argument("--files", nargs="*", help="显式指定一个或多个结果 JSONL 文件（优先于 --results-dir）")
    p.add_argument("--input", default="", help="可选：原题库 JSONL 路径，用于拆分纯文本与多模态子集")
    p.add_argument("--output-md", default="", help="可选：导出 Markdown 汇总路径（默认写到 results-dir/summary.md）")
    p.add_argument("--output-json", default="", help="可选：导出 JSON 汇总路径（默认写到 results-dir/summary.json）")
    args = p.parse_args()

    if args.files:
        files = [Path(f) for f in args.files]
        out_root = files[0].parent
    else:
        out_root = Path(args.results_dir)
        files = sorted(out_root.glob("results_*.jsonl"))

    if not files:
        raise SystemExit("No results_*.jsonl files found.")

    out_md = Path(args.output_md) if args.output_md else out_root / "summary.md"
    out_json = Path(args.output_json) if args.output_json else out_root / "summary.json"
    q_path = Path(args.input) if args.input else None

    _, md = summarize_files(files, questions_path=q_path, output_md=out_md, output_json=out_json)
    print(md)
    print(f"wrote {out_md} and {out_json}")


if __name__ == "__main__":
    main()
