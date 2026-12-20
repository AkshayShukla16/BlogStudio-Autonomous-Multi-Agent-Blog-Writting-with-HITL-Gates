"""LangGraph node implementations for BlogStudio."""

from __future__ import annotations

import re
from typing import List

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Send, interrupt

from src.config import OUTPUT_DIR, get_llm
from src.prompts import (
    ORCHESTRATOR_SYSTEM_PROMPT,
    RESEARCH_SYNTHESIS_PROMPT,
    RESEARCH_SYSTEM_PROMPT,
    ROUTER_PROMPT,
    WORKER_SYSTEM_PROMPT,
)
from src.schemas import Plan, RouterDecision, State
from src.tools import TOOLS

llm = get_llm()
llm_with_tools = llm.bind_tools(TOOLS)


def router(state: State) -> dict:
    """Classify the topic into closed_book, hybrid, or open_book and generate search queries."""
    topic = state["topic"]
    router_llm = llm.with_structured_output(RouterDecision)
    prompt = ROUTER_PROMPT.format(UserTopic=topic)
    result = router_llm.invoke(prompt).model_dump()

    return {
        "research_needed": result["research_needed"],
        "mode": result["mode"],
        "queries": result["queries"],
    }


def route_next(state: State) -> str:
    """Route to research_node when external search is needed, otherwise directly to orchestrator."""
    return "research" if state["research_needed"] else "orchestrator"


def research_node(state: State) -> dict:
    """Execute HITL-gated Tavily web research with a 2-round tool-call safety cap."""
    queries = state.get("queries", [])
    existing_messages = state.get("messages", [])

    # HITL Gate #1: Request human approval ONLY on first entry
    if not existing_messages:
        approved = interrupt(
            {
                "action": "web_search",
                "message": "Approve web search using Tavily for these queries? (yes/no)",
                "mode": state.get("mode", "hybrid"),
                "queries": queries,
            }
        )

        if str(approved).strip().lower() not in ("yes", "y", "true"):
            return {
                "messages": [AIMessage(content="Web search skipped by user.")],
                "research_results": [],
            }

    # Safety cap: after 2 rounds of tool calls, synthesize from collected tool outputs without tool history
    tool_rounds = sum(1 for m in existing_messages if getattr(m, "tool_calls", None))
    if tool_rounds >= 2:
        raw_results = [
            str(m.content)
            for m in existing_messages
            if m.type == "tool" and m.content
        ]
        synthesis = llm.invoke(
            [
                RESEARCH_SYNTHESIS_PROMPT,
                HumanMessage(
                    content=(
                        f"Topic: {state['topic']}\n\n"
                        f"Search Results:\n\n" + "\n\n".join(raw_results)
                    )
                ),
            ]
        )
        synthesized_text = synthesis.content.strip() if synthesis.content else ""
        return {
            "messages": [AIMessage(content=synthesized_text)],
            "research_results": [synthesized_text] if synthesized_text else raw_results,
        }

    queries_text = "\n".join(f"- {q}" for q in queries)
    invoke_messages = [
        RESEARCH_SYSTEM_PROMPT,
        HumanMessage(
            content=(
                f"Topic: {state['topic']}\n"
                f"Mode: {state.get('mode', 'hybrid')}\n"
                f"Run web searches for these queries:\n{queries_text}"
            )
        ),
        *existing_messages,
    ]

    response = llm_with_tools.invoke(invoke_messages)

    update: dict = {"messages": [response]}
    if not getattr(response, "tool_calls", None):
        update["research_results"] = [response.content.strip()] if response.content else []

    return update


def orchestrator(state: State) -> dict:
    """Create a structured multi-section blog Plan grounded in research context."""
    planner = llm.with_structured_output(Plan)

    research_results = state.get("research_results", [])
    research_context = (
        "\n\n".join(research_results)
        if research_results
        else "No external research needed. Rely on core subject-matter knowledge."
    )

    plan = planner.invoke(
        [
            ORCHESTRATOR_SYSTEM_PROMPT,
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Research Context:\n{research_context}"
                )
            ),
        ]
    )

    return {"plan": plan}


def fanout(state: State) -> List[Send]:
    """Dispatch one worker invocation per planned section using LangGraph's Send API."""
    return [
        Send(
            "worker",
            {
                "task": task,
                "topic": state["topic"],
                "plan": state["plan"],
                "research_results": state.get("research_results", []),
            },
        )
        for task in state["plan"].tasks
    ]


def worker(payload: dict) -> dict:
    """Write a single Markdown section adhering to the task schema and research context."""
    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]
    research_results = payload.get("research_results", [])

    bullets_text = "\n".join(f"- {b}" for b in task.bullets)
    research_block = (
        "\nResearch Context:\n" + "\n\n".join(research_results)
        if research_results
        else ""
    )

    user_prompt = (
        f"Blog: {plan.blog_title}\n"
        f"Audience: {plan.audience}\n"
        f"Tone: {plan.tone}\n"
        f"Topic: {topic}\n\n"
        f"Section: {task.title}\n"
        f"Section type: {task.section_type}\n"
        f"Goal: {task.goal}\n"
        f"Target words: {task.target_words}\n"
        f"Bullets:\n{bullets_text}"
        f"{research_block}"
    )

    section_md = llm.invoke(
        [WORKER_SYSTEM_PROMPT, HumanMessage(content=user_prompt)]
    ).content.strip()

    return {"sections": [section_md]}


def reducer(state: State) -> dict:
    """Assemble all generated sections, request HITL approval, and export the Markdown file."""
    title = state["plan"].blog_title
    body = "\n\n".join(state["sections"]).strip()
    final_md = f"# {title}\n\n{body}\n"

    # Sanitize filename for cross-platform safety (Windows/Linux/macOS)
    safe_title = re.sub(r"[^\w\s-]", "", title).strip().lower()
    safe_title = re.sub(r"[-\s]+", "_", safe_title) or "blog_post"
    filename = f"{safe_title}.md"

    # HITL Gate #2: Request human approval before persisting the final Markdown file
    approved = interrupt(
        {
            "action": "save_file",
            "message": f"Save final blog post to '{OUTPUT_DIR / filename}'? (yes/no)",
            "filename": filename,
            "preview": final_md[:400] + "...",
        }
    )

    if str(approved).strip().lower() in ("yes", "y", "true"):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / filename
        output_path.write_text(final_md, encoding="utf-8")
        print(f"Saved to: {output_path.resolve()}")
    else:
        print("File save skipped by user.")

    return {"final": final_md}
