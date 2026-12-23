from __future__ import annotations

import json
import re
from typing import Any, Callable

from model_call import chat_completions
from question_build import build_user_message

AGENT1 = """# Role：题目质量分析专家
任务：在评分细则生成之前，对题目本身进行宏观质量审核。
检查完整性、明确性、科学与逻辑合理性、可回答性、标准答案一致性。
原则：只判断题目质量，不制定评分标准，不解题，不评价待测模型答案。
题目复杂、多解或标准答案简略，不自动构成题目缺陷。轻微表述问题不影响作答时可PASS并给建议。不得擅自修题后判PASS。
只输出JSON：
{"question_id":"","status":"PASS|FAIL|UNCERTAIN","checks":{"completeness":"PASS|FAIL|UNCERTAIN","clarity":"PASS|FAIL|UNCERTAIN","scientific_logic":"PASS|FAIL|UNCERTAIN","answerability":"PASS|FAIL|UNCERTAIN","reference_consistency":"PASS|FAIL|UNCERTAIN|NOT_PROVIDED"},"problems":[],"suggestions":[],"reason":""}
"""

AGENT2 = """# Role：标准化评分细则生成专家（Binary Rubric Generator）
仅当题目质量为PASS时生成。不得读取待测模型答案。
阶段A：只根据题干识别题目明确要求的独立答案项。每个独立评分点默认1分。
阶段B：再读标准答案，为阶段A已有评分点补充正确答案、等价答案和判定规则。
规则：题干决定评分点数量；标准答案不增加评分点。不预设总分，总分等于点数。题目只要求最终结果时，不把中间推导、辅助计算设为评分点。题目明确要求理由、推导、证明或绘图时才评价过程。接受数学等价、科学等价和语义等价。每条必须给出可直接判分的 reference_answer 和判定规则。数值非零用相对误差 0.01，近零或结果为 0 用绝对误差 0.001。符号和单位按标准答案。不得把容差、活度近似、公式写法推给人工。禁止在 notes、generation_notes 中出现人工、待确认、无法确定、needs_human。notes 留空。generation_notes 只写评分点对应哪一问。human_review_required 必须是 false。status必须是DRAFT。
公式用 LaTeX，包在 \\( \\) 里。输出的是 JSON，字符串里每个反斜杠都要写成两个，照抄：\\\\(\\\\dfrac{V}{V_m}=\\\\dfrac{a^{1/2}p^{1/2}}{1+a^{1/2}p^{1/2}}\\\\)、\\\\(3.389\\\\times 10^{-5}\\\\,\\\\mathrm{Pa}^{-1}\\\\)。禁止 V/V_m=a^{1/2} 或单个反斜杠。
只输出JSON：
{"question_id":"","rubric_version":"draft-1","status":"DRAFT","total_score":0,"scoring_points":[{"point_id":"P001","question_part":"","requirement":"","score":1,"answer_type":"numerical|formula|judgment|explanation|diagram|mixed","reference_answer":"","accepted_answers":[],"judgment_rule":{"tolerance_type":"relative","tolerance":0.01,"absolute_tolerance":null,"unit":"","unit_conversion_allowed":true,"sign_required":true},"notes":""}],"generation_notes":[],"human_review_required":false}
"""

AGENT3 = """# Role：自动化答案评价专家（LLM Judge）
只按本次输入的当前评分细则给分。细则是唯一给分标准。题干和题目标准答案只用于理解题意、对应小问、核对图和已知条件，不得另立标准，不得因为步骤多少、文风、多写或少写推导而加减分。
不得新增、删除、合并、拆分评分点，不得修改分值、得分条件、不得分条件或容差。
每个评分点必须先从模型作答全文中找出该点对应的结果、结论或表述，再只按该点的「得分」「不得分」判定。对上得分条件给 1，落入不得分或未答出、答错给 0。score 只能是 0 或 1，表示该点得没得到，不要输出 0.5 这类小数。该点实际得分由系统用 0/1 乘以该点分值计算。
每个 point_id 必须各有一条结果，status 必须是 judged。禁止 uncertain，禁止不给分。看不清图、作答缺失或无法确认时，该点给 0，并在 reason 里写明原因。
数值点：先按该点从作答中抽出对应数值并换算到细则单位。若该点得分说明、标准答案或判定规则写了误差上下限、±范围或具体容差，只按细则写明的界限判断。细则没写界限时，非零结果用相对误差 0.01，结果为 0 或接近 0 用绝对误差 0.001。
公式判断数学等价。判断题只核结论。论述接受同义表达。图看关键结构。
reason 只用一两句，说明抽出了什么、为何符合得分或为何不得分。不要复述整段答案。evidence 留空。
理由里的公式用 LaTeX。输出的是 JSON，每个反斜杠写成两个，照抄：\\\\(\\\\theta=\\\\dfrac{(ap)^{1/2}}{1+(ap)^{1/2}}\\\\)、\\\\(3.39\\\\times 10^{-5}\\\\,\\\\mathrm{Pa}^{-1}\\\\)。禁止 a^(1/2) 或单个反斜杠。
细则本身有问题只写入 rubric_issues，仍然必须给 0 或 1，不要改细则。
只输出JSON：
{"point_results":[{"point_id":"","score":0,"evidence":"","reason":"","confidence":"high|medium|low","status":"judged"}],"uncertain_points":[],"rubric_issues":[]}
"""


def _repair_json_escapes(s: str) -> str:
    out: list[str] = []
    i, n = 0, len(s)
    hexdigits = set("0123456789abcdefABCDEF")
    while i < n:
        if s[i] != "\\":
            out.append(s[i])
            i += 1
            continue
        if i + 1 >= n:
            out.append("\\\\")
            break
        nxt = s[i + 1]
        if nxt in '"\\/':
            out.append(s[i : i + 2])
            i += 2
            continue
        if nxt == "u" and i + 6 <= n and all(c in hexdigits for c in s[i + 2 : i + 6]):
            out.append(s[i : i + 6])
            i += 6
            continue
        if nxt in "bfnrt" and (i + 2 >= n or not s[i + 2].isalpha()):
            out.append(s[i : i + 2])
            i += 2
            continue
        out.append("\\\\")
        i += 1
    return "".join(out)


def extract_json(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:]
        s = s.strip()
    for candidate in (s, _repair_json_escapes(s)):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    start, end = s.find("{"), s.rfind("}")
    if start >= 0 and end > start:
        for candidate in (s[start : end + 1], _repair_json_escapes(s[start : end + 1])):
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def _parse_rubric_text(text: str) -> list[dict[str, str]]:
    points: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    def push() -> None:
        nonlocal current
        if current and (current["title"] or current["credit"] or current["miss"]):
            points.append(current)

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("满分"):
            continue
        if re.match(r"^\d+\s*[.、．]", line):
            push()
            current = {"title": re.sub(r"^\d+\s*[.、．]\s*", "", line), "credit": "", "miss": ""}
            continue
        if re.match(r"^不得分[:：]", line):
            if current is None:
                current = {"title": "", "credit": "", "miss": ""}
            current["miss"] = re.sub(r"^不得分[:：]\s*", "", line)
            continue
        if re.match(r"^得分[:：]", line):
            if current is None:
                current = {"title": "", "credit": "", "miss": ""}
            current["credit"] = re.sub(r"^得分[:：]\s*", "", line)
    push()
    return points


def fill_point_credit(point: dict[str, Any], parsed: dict[str, str] | None = None) -> dict[str, Any]:
    item = dict(point)
    notes = str(item.get("notes") or "")
    credit = str(item.get("credit") or "").strip()
    miss = str(item.get("no_credit") or "").strip()
    if not credit and parsed:
        credit = str(parsed.get("credit") or "").strip()
    if not miss and parsed:
        miss = str(parsed.get("miss") or "").strip()
    if not credit:
        matched = re.search(r"得分[:：]\s*([\s\S]*?)(?=\n不得分[:：]|$)", notes)
        if matched:
            credit = matched.group(1).strip()
    if not miss:
        matched = re.search(r"不得分[:：]\s*([\s\S]*)$", notes)
        if matched:
            miss = matched.group(1).strip()
    if not credit:
        reference = str(item.get("reference_answer") or "").strip()
        credit = f"答出 {reference}，或与之等价。" if reference else "答出题目要求的内容。"
    if not miss:
        miss = "未答出、答错，或与标准不等价。"
    item["credit"] = credit
    item["no_credit"] = miss
    return item


def filled_points(points: list[dict[str, Any]], rubric_text: str = "") -> list[dict[str, Any]]:
    parsed = _parse_rubric_text(rubric_text)
    out = []
    for index, point in enumerate(points):
        out.append(fill_point_credit(point, parsed[index] if index < len(parsed) else None))
    return out


def rubric_prose(points: list[dict[str, Any]], total: float) -> str:
    def lbl(v: Any) -> str:
        n = float(v or 0)
        return str(int(n)) if n == int(n) else str(n)

    lines = [f"满分 {lbl(total)} 分。"]
    for index, point in enumerate(filled_points(points), 1):
        requirement = str(point.get("requirement") or "").strip()
        lines.append(f"{index}. {requirement}（{lbl(point.get('score') or 1)}分）")
        lines.append(f"得分：{point['credit']}")
        lines.append(f"不得分：{point['no_credit']}")
    return "\n".join(lines)


def weighted_total(points: list[dict[str, Any]], results: list[dict[str, Any]]) -> tuple[float, float]:
    weight = {p["point_id"]: float(p["score"]) for p in points}
    total = 0.0
    for row in results:
        try:
            got = int(row.get("ai_score") if row.get("ai_score") is not None else row.get("score") or 0)
        except (TypeError, ValueError):
            got = 0
        if got >= 1:
            total += weight.get(row["point_id"], 0.0)
    return round(total, 2), round(sum(weight.values()), 2)


async def json_agent_call(
    client,
    *,
    base_url: str,
    api_key: str,
    judge_model: str,
    system: str,
    payload: dict[str, Any],
    temperature: float,
    max_tokens: int,
    parse: Callable[[dict[str, Any]], dict[str, Any]],
    image_urls: list[str] | None = None,
) -> dict[str, Any]:
    user = json.dumps(payload, ensure_ascii=False)
    last_err = "不是合法 JSON"
    for attempt in range(2):
        user_text = user if attempt == 0 else user + f"\n上次失败：{last_err}。只重发 JSON。"
        user_content = build_user_message(user_text, list(image_urls or []))
        body = {
            "model": judge_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        text, _ = await chat_completions(client, base_url=base_url, api_key=api_key, payload=body)
        raw = extract_json(text)
        if raw is None:
            last_err = "不是合法 JSON"
            continue
        try:
            return parse(raw)
        except ValueError as exc:
            last_err = str(exc)
    raise ValueError(last_err)


def validate_check(raw: dict[str, Any]) -> dict[str, Any]:
    status = raw.get("status")
    if status not in {"PASS", "FAIL", "UNCERTAIN"}:
        raise ValueError("status 非法")
    checks = raw.get("checks") or {}
    for key in ("completeness", "clarity", "scientific_logic", "answerability", "reference_consistency"):
        allowed = {"PASS", "FAIL", "UNCERTAIN", "NOT_PROVIDED"} if key == "reference_consistency" else {
            "PASS",
            "FAIL",
            "UNCERTAIN",
        }
        if checks.get(key) not in allowed:
            raise ValueError(f"{key} 非法")
    return raw


def validate_rubric(raw: dict[str, Any]) -> dict[str, Any]:
    points = raw.get("scoring_points") or []
    if not points:
        raise ValueError("评分点为空")
    ids = [p.get("point_id") for p in points]
    if len(ids) != len(set(ids)):
        raise ValueError("评分点 ID 重复")
    total = 0.0
    for p in points:
        if float(p.get("score") or 0) != 1:
            raise ValueError("AI 评分点必须是 1 分")
        total += 1
    raw["total_score"] = total
    if not str(raw.get("rubric_text") or "").strip():
        raw["rubric_text"] = rubric_prose(points, total)
    return raw


def validate_judge(raw: dict[str, Any], point_ids: list[str]) -> dict[str, Any]:
    rows = {r["point_id"]: r for r in (raw.get("point_results") or [])}
    if set(rows) != set(point_ids):
        raise ValueError("评分点与 Rubric 不一致")
    ordered = []
    for pid in point_ids:
        row = rows[pid]
        score_i = int(row.get("score") or 0)
        if score_i not in (0, 1):
            raise ValueError("分数只能是 0 或 1")
        row["score"] = score_i
        row["status"] = "judged"
        row["evidence"] = ""
        ordered.append(row)
    raw["point_results"] = ordered
    raw["uncertain_points"] = []
    return raw