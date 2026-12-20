"""Pydantic schemas and LangGraph state definition."""

from __future__ import annotations

import operator
from typing import Annotated, List, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class Task(BaseModel):
    """Schema for an individual blog section assigned to a worker agent."""

    id: int
    title: str
    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="3-5 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(
        ...,
        description="Target word count for this section (120-450).",
    )
    section_type: Literal[
        "intro", "core", "examples", "checklist", "common_mistakes", "conclusion"
    ] = Field(
        ...,
        description="Use 'common_mistakes' exactly once in the plan.",
    )


class Plan(BaseModel):
    """Structured blog outline produced by the orchestrator agent."""

    blog_title: str
    audience: str = Field(..., description="Who this blog is for.")
    tone: str = Field(..., description="Writing tone (e.g., practical, crisp, approachable).")
    tasks: List[Task]


class RouterDecision(BaseModel):
    """Routing decision determining whether external web research is required."""

    research_needed: bool = Field(
        description="True if external web search is required (hybrid or open_book); False if closed_book."
    )
    mode: Literal["closed_book", "hybrid", "open_book"] = Field(
        description=(
            "The research strategy: 'closed_book' (no search), "
            "'hybrid' (core knowledge + targeted search), or "
            "'open_book' (heavy/fresh research required)."
        )
    )
    queries: List[str] = Field(
        default_factory=list,
        description="Targeted web search queries. Must be empty if research_needed is False.",
    )


class State(TypedDict):
    """Shared state passed across LangGraph nodes."""

    topic: str
    research_needed: bool
    mode: str
    queries: List[str]
    messages: Annotated[List[AnyMessage], add_messages]  # required by tools_condition & ToolNode
    research_results: List[str]                          # stores Tavily/search outputs for planner/writers
    plan: Plan
    sections: Annotated[List[str], operator.add]         # reducer concatenates worker outputs
    final: str
