import json
import os
from typing import Any, Dict, List

from serpapi import GoogleSearch


def search_web(query: str) -> str:
    params = {
        "engine": "google",
        "q": query,
        "api_key": os.getenv("SERPAPI_KEY"),
        "num": 5,
    }

    search = GoogleSearch(params)
    results = search.get_dict()

    organic: List[Dict[str, Any]] = results.get("organic_results") or []
    structured: List[Dict[str, str]] = []

    for idx, result in enumerate(organic[:3], start=1):
        title = result.get("title", "") or ""
        url = result.get("link") or result.get("url") or ""
        snippet = result.get("snippet", "") or ""

        if not url and not title and not snippet:
            continue

        structured.append(
            {
                "index": str(idx),
                "title": title,
                "url": url,
                "snippet": snippet,
            }
        )

    # Return a JSON-formatted string so the agent can reliably
    # extract URLs and other fields.
    return json.dumps(structured, indent=2)

