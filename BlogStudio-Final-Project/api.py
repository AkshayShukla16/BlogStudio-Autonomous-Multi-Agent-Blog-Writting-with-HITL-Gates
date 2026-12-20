"""FastAPI server exposing BlogStudio's stateful HITL workflow over HTTP."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from fastapi import FastAPI
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.config import MAX_CONCURRENCY
from src.graph import app as blog_graph

api = FastAPI(
    title="BlogStudio API",
    description="Autonomous Multi-Agent Blog Writing System with LangGraph HITL Gates",
    version="1.0.0",
)


class StartRequest(BaseModel):
    topic: str = Field(..., min_length=3, description="Blog topic to research and write.")


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., description="Thread ID returned from /blogs/start.")
    decision: str = Field(..., description="Human decision for the active HITL gate ('yes' or 'no').")


class WorkflowResponse(BaseModel):
    thread_id: str
    status: str
    interrupt: Optional[Any] = None
    final_markdown: Optional[str] = None


def _build_response(thread_id: str, out: dict) -> WorkflowResponse:
    if "__interrupt__" in out:
        return WorkflowResponse(
            thread_id=thread_id,
            status="interrupted",
            interrupt=out["__interrupt__"][0].value,
        )
    return WorkflowResponse(
        thread_id=thread_id,
        status="completed",
        final_markdown=out.get("final"),
    )


@api.get("/health")
def health() -> dict:
    return {"status": "ok"}


@api.post("/blogs/start", response_model=WorkflowResponse)
def start_blog(req: StartRequest) -> WorkflowResponse:
    """Start a new blog generation thread; pauses at HITL Gate #1 or #2 if triggered."""
    thread_id = f"blog-run-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": MAX_CONCURRENCY,
    }
    out = blog_graph.invoke({"topic": req.topic, "sections": []}, config=config)
    return _build_response(thread_id, out)


@api.post("/blogs/resume", response_model=WorkflowResponse)
def resume_blog(req: ResumeRequest) -> WorkflowResponse:
    """Resume an interrupted blog generation thread with a human approval decision."""
    config = {
        "configurable": {"thread_id": req.thread_id},
        "max_concurrency": MAX_CONCURRENCY,
    }
    out = blog_graph.invoke(Command(resume=req.decision), config=config)
    return _build_response(req.thread_id, out)
