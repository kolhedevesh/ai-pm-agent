import re
from typing import List

import requests
from bs4 import BeautifulSoup


def _extract_readable_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    def normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def is_useful_text(text: str) -> bool:
        normalized = normalize_text(text)
        if len(normalized) < 40:
            return False

        lowered = normalized.lower()
        if lowered.startswith(("title:", "url source:", "markdown content:")):
            return False

        text_without_links = re.sub(r"\[[^\]]+\]\([^\)]+\)", "", normalized).strip()
        if normalized.startswith(("*", "-", "[", "#")) and len(text_without_links) < 20:
            return False

        if normalized.count("](") >= 1 and len(text_without_links) < 20:
            return False

        if len(text_without_links.split()) < 8:
            return False

        return True

    def collect_paragraphs(container: BeautifulSoup) -> List[str]:
        paragraphs: List[str] = []
        for p in container.find_all("p"):
            text = normalize_text(p.get_text(separator=" ", strip=True))
            if is_useful_text(text):
                paragraphs.append(text)
        return paragraphs

    content_container = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", attrs={"role": "main"})
        or soup.find("section")
    )

    paragraphs = collect_paragraphs(content_container) if content_container else []

    if not paragraphs:
        paragraphs = collect_paragraphs(soup)

    if not paragraphs:
        body_text = soup.get_text(separator="\n", strip=True)
        lines = [
            normalize_text(line)
            for line in body_text.splitlines()
            if is_useful_text(line)
        ]
        if not lines:
            return "No readable content found on the page."
        content = "\n\n".join(lines[:20])
    else:
        content = "\n\n".join(paragraphs[:20])

    max_len = 4000
    if len(content) > max_len:
        content = content[:max_len] + "..."

    return content


def _fetch_with_reader_proxy(url: str, headers: dict[str, str]) -> str:
    proxy_url = f"https://r.jina.ai/http://{url.removeprefix('https://').removeprefix('http://')}"
    response = requests.get(url=proxy_url, headers=headers, timeout=10)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or response.encoding
    return response.text


def read_webpage(url: str) -> str:
    """
    Fetch a webpage and return extracted readable text.
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Pragma": "no-cache",
            "Referer": "https://www.google.com/",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "sec-ch-ua": '"Chromium";v="122", "Not(A:Brand";v="24", "Google Chrome";v="122"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"macOS"',
            "Upgrade-Insecure-Requests": "1",
            "DNT": "1",
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        response.encoding = response.apparent_encoding or response.encoding
        html = response.text
    except Exception as e:
        try:
            html = _fetch_with_reader_proxy(url, headers)
        except Exception:
            return f"Failed to fetch webpage: {str(e)}"

    return _extract_readable_text(html)

