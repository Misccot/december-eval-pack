#!/usr/bin/env python3
"""汇总 Agent1 未 PASS 的题，供材料专家抽检。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rubrics-dir", default="out/rubrics")
    p.add_argument("--output", default="out/agent1_expert_review.jsonl")
    args = p.parse_args()
    rub_dir = Path(args.rubrics_dir)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as fo:
        for path in sorted(rub_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("status") != "blocked":
                continue
            check = data.get("check") or {}
            fo.write(
                json.dumps(
                    {
                        "question_id": path.stem,
                        "agent1_status": check.get("status"),
                        "checks": check.get("checks"),
                        "problems": check.get("problems"),
                        "suggestions": check.get("suggestions"),
                        "reason": check.get("reason"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            n += 1
    print(f"exported {n} -> {out}")


if __name__ == "__main__":
    main()