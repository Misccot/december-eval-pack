# december-eval-pack（对齐 12 月评测发布 · 开源复现）

在**自备验证集 JSONL** 上复现：答题 prompt、客观题判分、**多模态附图**、简答 Agent1→细则→人工/默认通过→Agent3、**填空 DeepSeek V4.1 Flash LLM 裁决**（与平台 `rubric_score` 填空口径一致）。**本平台 Web 暂不启用填空 LLM 裁决，仅本仓库启用。**

## 参数

| 项 | 默认 |
|----|------|
| `max_tokens` | **16384** |
| `finish_reason=length` | 同题 **×2** 重跑 |
| `reasoning_effort` | **medium**；`glm-5.3` / `glm-5.4` / Flash → **low** |
| 豆包 | `medium` 映射 `thinking.type: enabled` |
| 并发 | **24**，**按题轮番**（一题上跑完所有待测模型，再下一题） |
| 裁判 | `judge.model`（如 `deepseek-v4.1-flash`），简答三 Agent + 填空裁决 |
| 模型级覆盖 | `answer_models` 每项可按需覆盖 `temperature`、`top_p`、`max_tokens`、`reasoning_effort`、`supports_images`（默认 `true`，纯文本模型可设 `false`） |

## 题库 JSONL

- 纯文本：`stem`、`options`、`reference_answer`、`type`
- 多模态：题干/选项内 `![](url)`，或 `image_files: ["images/..."]`（相对 `--pack-root`）

## 运行

```bash
pip install -r requirements.txt
export JUDGE_API_KEY=... ANSWER_API_KEY=...
python run_december_eval.py --config models.example.yaml --input your.jsonl --pack-root .
```

Agent1 未 PASS 题导出给专家：`python export_agent1_for_expert.py --rubrics-dir out/rubrics`

结果汇总（同时输出**严格全对率**与**按点部分分**，`run_december_eval.py` 结束时也会自动生成 `summary_<ts>.md/json`）：`python summarize_results.py --results-dir out --input your.jsonl`

## 与 MatBD 587 报告

见仓库根 `december_eval_587_full_report.md` 文首「我方现行口径」。