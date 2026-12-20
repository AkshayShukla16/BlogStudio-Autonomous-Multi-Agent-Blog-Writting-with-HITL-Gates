"""Interactive CLI entry point for BlogStudio with HITL interrupt/resume loop."""

from __future__ import annotations

import uuid
from langgraph.types import Command

from src.config import MAX_CONCURRENCY
from src.graph import app


def run_cli() -> None:
    """Run the interactive blog generation workflow from the terminal."""
    thread_id = f"blog-run-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": MAX_CONCURRENCY,
    }

    topic = input("Enter blog topic: ").strip()
    

    print(f"\nStarting workflow [thread_id={thread_id}] for topic: '{topic}'...")
    out = app.invoke({"topic": topic, "sections": []}, config=config)

    # Interactive HITL loop: prompts human for each interrupt and resumes via Command(resume=...)
    while "__interrupt__" in out:
        payload = out["__interrupt__"][0].value
        print("\n" + "=" * 60)
        print(f"HUMAN APPROVAL REQUIRED [{payload.get('action', 'action')}]")
        print(payload.get("message", "Approve? (yes/no)"))

        if "queries" in payload:
            print(f"Mode: {payload.get('mode')}")
            print("Queries:")
            for q in payload["queries"]:
                print(f"  - {q}")

        if "preview" in payload:
            print(f"Filename: {payload.get('filename')}")
            print("Preview:\n" + payload["preview"])

        print("=" * 60)
        user_decision = input("Your decision (yes/no): ").strip()
        out = app.invoke(Command(resume=user_decision), config=config)

    print("\nWorkflow completed!")


if __name__ == "__main__":
    run_cli()
