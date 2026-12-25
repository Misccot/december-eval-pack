from __future__ import annotations

from typing import Any

import httpx

from december_protocol import MAX_TOKENS_DEFAULT

REASONING_EFFORT_LOW_MODELS = frozenset({
    "zai-org/GLM-5.3-Flash",
    "zai-org/GLM-5.3",
    "glm-5.3-flash",
    "glm-5.3",
    "glm-5.4",
    "GLM-5.3-Flash",
    "GLM-5.3",
    "GLM-5.4",
})

DOUBAO_MODELS = frozenset({"doubao-seed-2-1-pro-260915", "doubao-seed-2-1-pro"})
_NO_THINK_EFFORT = frozenset({"none", "off", "false", ""})


def resolve_reasoning_effort(platform_model_id: str, default: str = "medium") -> str:
    mid = (platform_model_id or "").strip()
    if mid in REASONING_EFFORT_LOW_MODELS:
        return "low"
    return default


def answer_temperature(platform_model_id: str) -> float:
    return 1.0 if (platform_model_id or "").startswith("kimi") else 0.2


def build_answer_payload(
    *,
    upstream_model: str,
    platform_model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    reasoning_effort: str,
    temperature: float | None = None,
    top_p: float | None = None,
) -> dict[str, Any]:
    effort = resolve_reasoning_effort(platform_model_id, reasoning_effort)
    payload: dict[str, Any] = {
        "model": upstream_model,
        "messages": messages,
        "stream": False,
        "temperature": float(temperature) if temperature is not None else answer_temperature(platform_model_id),
        "max_tokens": int(max_tokens),
    }
    if top_p is not None:
        payload["top_p"] = float(top_p)
    if platform_model_id in DOUBAO_MODELS:
        payload["thinking"] = {
            "type": "disabled" if effort in _NO_THINK_EFFORT else "enabled",
        }
    else:
        payload["reasoning_effort"] = effort
    return payload


async def chat_completions(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    resp = await client.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
    )
    resp.raise_for_status()
    data = resp.json()
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = (msg.get("content") or "").strip()
    finish = choice.get("finish_reason")
    return content, {
        "usage": data.get("usage"),
        "raw": data,
        "finish_reason": finish if isinstance(finish, str) else None,
    }


async def answer_question(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    platform_model_id: str,
    upstream_model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = MAX_TOKENS_DEFAULT,
    reasoning_effort: str = "medium",
    temperature: float | None = None,
    top_p: float | None = None,
) -> tuple[str, dict[str, Any]]:
    payload = build_answer_payload(
        upstream_model=upstream_model,
        platform_model_id=platform_model_id,
        messages=messages,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        top_p=top_p,
    )
    content, meta = await chat_completions(client, base_url=base_url, api_key=api_key, payload=payload)
    if meta.get("finish_reason") == "length" and max_tokens > 0:
        payload["max_tokens"] = int(max_tokens) * 2
        content2, meta2 = await chat_completions(
            client, base_url=base_url, api_key=api_key, payload=payload
        )
        meta2["retried_max_tokens"] = payload["max_tokens"]
        meta2["first_finish_reason"] = "length"
        return content2, meta2
    return content, meta


def safe_result_basename(model_id: str) -> str:
    return model_id.replace("/", "__").replace("\\", "__")