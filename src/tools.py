import time
from ddgs import DDGS
from langchain_core.tools import tool
from src.logger import logger


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the live web using DuckDuckGo and return formatted titles,
    URLs, and snippets for research synthesis.
    """
    logger.info(f"Running DuckDuckGo search for: '{query}'")

    for attempt in range(2):
        try:
            results = DDGS().text(query, max_results=max_results)

            if results:
                formatted = []
                for idx, item in enumerate(results, start=1):
                    title = item.get("title", "No Title")
                    href = item.get("href", "No URL")
                    body = item.get("body", "No snippet available.")
                    formatted.append(
                        f"{idx}. **{title}**\n   URL: {href}\n   Summary: {body}"
                    )
                return "\n\n".join(formatted)

        except Exception as e:
            logger.warning(f"Search attempt {attempt + 1} failed for '{query}': {e}")
            time.sleep(1.5)

    # Return a string instead of raising so the sub-agent can retry with a simpler query
    return (
        f"No web results found for '{query}'. "
        "Try searching again with fewer, broader keywords."
    )