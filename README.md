# 12 月评测开源流程包

不含真实 400 题；`demo_questions.jsonl` 仅为格式示例。与平台 `12月评测发布` 对齐：同款 system、客观题判分、简答题 Agent1→细则→（人工或默认通过）→Agent3 给分。

## 待测模型可调参数

仅配置 **`max_tokens`（默认 16348）**、**`reasoning_effort`（默认 medium）**；由 `model_call.py` 按网关翻译成真实字段（**能走思考的 OpenAI 兼容网关**）：

| 模型族 | 你配的 `reasoning_effort` | 实际请求 |
|--------|---------------------------|----------|
| 多数（GPT/Qwen/DeepSeek/Kimi…） | `medium` | `reasoning_effort: medium` |
| GLM-5.3-Flash | `medium` → 自动 **low** | `reasoning_effort: low`（API 无 medium） |
| 豆包 Seed 2.1 Pro | `medium` / `low` / `high` | **`thinking.type: enabled`**（豆包不认 reasoning_effort，只认 thinking 开关） |
| 豆包 | `none` | `thinking.type: disabled` |

Claude 5.5 需 Anthropic `/messages`（`output_config.effort`），本包默认只实现 `/chat/completions`。

## 调度

- `models.example.yaml` 中 **`answer_models` 按顺序串行**：单模型答完并评完简答，再下一个。
- 单模型内 **`concurrency: 24`** 并发答题。
- 简答细则按题缓存到 `out/rubrics/<question_id>.json`；无专家时默认 `--auto-approve-rubric`（可用 `--no-auto-approve-rubric` 阻断）。

## 运行

```bash
cd training-eval-pack
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export JUDGE_API_KEY=... ANSWER_API_KEY=...
python run_december_eval.py --config models.example.yaml --input demo_questions.jsonl
```

单模型简易答题（不含简答评卷）：`python run_eval.py --base-url ... --model ... --reasoning-effort medium --max-tokens 16348`

## 推送到 GitHub

本目录可单独建仓：

```bash
cd training-eval-pack
git init -b main && git add -A && git commit -m "December eval open protocol"
git remote add origin git@github.com:<org>/december-eval-pack.git
git push -u origin main
```