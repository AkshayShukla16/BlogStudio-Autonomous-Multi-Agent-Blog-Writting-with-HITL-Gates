"""LangGraph StateGraph construction and persistent checkpointer setup."""

from __future__ import annotations

import sqlite3
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from src.config import CHECKPOINT_DB_PATH
from src.nodes import (
    fanout,
    orchestrator,
    reducer,
    research_node,
    route_next,
    router,
    worker,
)
from src.schemas import State
from src.tools import tool_node

try:
    from langgraph.checkpoint.sqlite import SqliteSaver

    _conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
    _DEFAULT_CHECKPOINTER = SqliteSaver(_conn)
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver

    _DEFAULT_CHECKPOINTER = MemorySaver()


def build_graph(checkpointer=None):
    """Build and compile the BlogStudio multi-agent LangGraph workflow."""
    graph = StateGraph(State)

    graph.add_node("router", router)
    graph.add_node("research_node", research_node)
    graph.add_node("tools", tool_node)
    graph.add_node("orchestrator", orchestrator)
    graph.add_node("worker", worker)
    graph.add_node("reducer", reducer)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_next,
        {"research": "research_node", "orchestrator": "orchestrator"},
    )
    graph.add_conditional_edges(
        "research_node",
        tools_condition,
        {"tools": "tools", END: "orchestrator"},
    )
    graph.add_edge("tools", "research_node")
    graph.add_conditional_edges("orchestrator", fanout, ["worker"])
    graph.add_edge("worker", "reducer")
    graph.add_edge("reducer", END)

    return graph.compile(checkpointer=checkpointer or _DEFAULT_CHECKPOINTER)


app = build_graph()
