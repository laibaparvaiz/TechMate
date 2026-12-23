"""
File: TechMate/app/tools/web_search.py

Description:
Web search fallback used by the CRAG pipeline in study_agent.py.
Retries a few times. Never raises: returns [] on failure.
"""

import time
from typing import List

from langchain_core.documents import Document


def web_search_fallback(
    query: str,
    max_results: int = 5,
) -> List[Document]:
    """Search the web and return results as Documents ([] on failure)."""

    try:
        from ddgs import DDGS
    except ImportError:
        print("No web search package installed. Run: pip install ddgs")
        return []

    results = []

    for attempt in range(1, 4):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
        except Exception as e:
            print(f"Web search error (attempt {attempt}/3):", str(e))

        if results:
            break

        if attempt < 3:
            time.sleep(2)

    docs: List[Document] = []

    for result in results:

        body = (result.get("body") or "").strip()

        if not body:
            continue

        title = (result.get("title") or "").strip()
        url = (result.get("href") or "").strip()

        # Keep only real web addresses, not internal redirect paths.
        if not url.startswith(("http://", "https://")):
            url = ""

        docs.append(
            Document(
                page_content=f"{title}\n{body}" if title else body,
                metadata={"source": url or title or "web", "title": title},
            )
        )

    return docs