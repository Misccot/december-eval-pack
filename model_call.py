from __future__ import annotations

from typing import Any

import httpx

from december_protocol import MAX_TOKENS_DEFAULT

REASONING_EFFORT_LOW_MODELS = frozenset({
    "zai-org/GLM-5.3-Flash",
    "glm-5.3-flash",
    "GLM-5.3-Flash",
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
) -> dict[str, Any]:
    effort = resolve_reasoning_effort(platform_model_id, reasoning_effort)
    payload: dict[str, Any] = {
        "model": upstream_model,
        "messages": messages,
        "stream": False,
        "temperature": answer_temperature(platform_model_id),
        "max_tokens": int(max_tokens),
    }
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
    content = (
        ((((data.get("choices") or [{}])[0]).get("message") or {}).get("content")) or ""
    ).strip()
    return content, {"usage": data.get("usage"), "raw": data}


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
) -> tuple[str, dict[str, Any]]:
    payload = build_answer_payload(
        upstream_model=upstream_model,
        platform_model_id=platform_model_id,
        messages=messages,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )
    return await chat_completions(client, base_url=base_url, api_key=api_key, payload=payload)