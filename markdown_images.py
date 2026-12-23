from __future__ import annotations

import re
from dataclasses import dataclass

_MD_IMAGE_RE = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\((?P<url>[^\s)]+)(?:\s+\"[^\"]*\")?\)"
)


@dataclass
class ExtractedImages:
    text: str
    urls: list[str]


def extract_and_placeholder(text: str | None, *, start_index: int = 1) -> ExtractedImages:
    if not text:
        return ExtractedImages(text=text or "", urls=[])
    urls: list[str] = []
    url_to_index: dict[str, int] = {}

    def _replace(match: re.Match[str]) -> str:
        url = match.group("url").strip()
        if not url:
            return match.group(0)
        if url in url_to_index:
            idx = url_to_index[url]
        else:
            idx = start_index + len(urls)
            urls.append(url)
            url_to_index[url] = idx
        return f"[图片 #{idx}]"

    return ExtractedImages(text=_MD_IMAGE_RE.sub(_replace, text), urls=urls)