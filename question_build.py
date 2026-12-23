from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from markdown_images import extract_and_placeholder

_ROOT = Path(__file__).resolve().parent


def build_december_user(
    rec: dict[str, Any],
    *,
    pack_root: Path | None = None,
    include_images: bool = True,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    root = pack_root or _ROOT
    image_urls: list[str] = []
    next_idx = 1

    def _proc(text: str | None) -> str:
        nonlocal next_idx
        if not include_images:
            return (text or "").strip()
        ext = extract_and_placeholder(text, start_index=next_idx)
        for u in ext.urls:
            if u not in image_urls:
                image_urls.append(u)
                next_idx += 1
        return ext.text.strip()

    lines: list[str] = []
    if rec.get("stem"):
        lines.append(_proc(str(rec["stem"])))
    for opt in rec.get("options") or []:
        if not isinstance(opt, dict):
            continue
        key = str(opt.get("key") or "").strip()
        content = _proc(str(opt.get("content") or ""))
        if content:
            lines.append(f"{key}. {content}" if key else content)
    user_text = "\n".join(lines).strip()

    file_paths: list[Path] = []
    for rel in rec.get("image_files") or []:
        p = root / str(rel)
        if p.is_file():
            file_paths.append(p)
    if include_images and file_paths:
        for i, _ in enumerate(file_paths, 1):
            if f"[图片 #{i}]" not in user_text:
                user_text += f"\n[图片 #{i}]"
        image_urls = [str(p) for p in file_paths]

    attachments = [
        {"index": i, "type": "image", "label": f"[图片 #{i}]"}
        for i in range(1, len(image_urls) + 1)
    ]
    return user_text, image_urls, attachments


def _image_block(path_or_url: str) -> dict[str, Any]:
    if path_or_url.startswith(("http://", "https://", "data:")):
        return {"type": "image_url", "image_url": {"url": path_or_url}}
    p = Path(path_or_url)
    raw = p.read_bytes()
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    b64 = base64.standard_b64encode(raw).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def build_user_message(
    user_text: str,
    image_urls: list[str],
) -> str | list[dict[str, Any]]:
    if not image_urls:
        return user_text
    blocks: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for url in image_urls:
        blocks.append(_image_block(url))
    if image_urls:
        hint = f"（本题包含 {len(image_urls)} 张图片，按 [图片 #1]…顺序附在消息后。）\n"
        blocks[0] = {"type": "text", "text": hint + user_text}
    return blocks