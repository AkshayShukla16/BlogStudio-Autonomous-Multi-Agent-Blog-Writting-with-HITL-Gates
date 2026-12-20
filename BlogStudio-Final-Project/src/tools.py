"""External tool definitions for BlogStudio."""

from __future__ import annotations

from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode

_tavily_client = TavilySearch(max_results=3)


@tool
def tavily(query: str) -> str:
    """Search the web using Tavily and return formatted titles, URLs, and content snippets."""
    res = _tavily_client.invoke({"query": query})
    formatted = []
    for item in res.get("results", []):
        formatted.append(
            f"Title: {item.get('title', '')}\n"
            f"URL: {item.get('url', '')}\n"
            f"Content: {item.get('content', '')}"
        )
    return "\n\n".join(formatted) if formatted else "No results found."


TOOLS = [tavily]
tool_node = ToolNode(TOOLS)
