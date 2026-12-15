<div align="center">

# ✍️ BlogStudio — Autonomous Multi-Agent Blog Writing with HITL Gates

**Research-Grounded, Multi-Agent AI Blogging Pipeline with Adaptive Routing, Map-Reduce Generation & Human-in-the-Loop Control**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/Groq-gpt--oss--120b-F55036?style=for-the-badge)](https://groq.com/)
[![Tavily](https://img.shields.io/badge/Tavily-Live_Web_Search-00A8E8?style=for-the-badge)](https://tavily.com/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing_%26_Cost-2F6F4E?style=for-the-badge)](https://smith.langchain.com/)
[![Pydantic](https://img.shields.io/badge/Pydantic-Structured_Output-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)

*Empowering creators and engineering teams to generate publication-ready, fact-grounded Markdown blogs autonomously—while keeping a human firmly in the loop before every external web search and file write.*

</div>

---

## 📋 Table of Contents

- [🚨 The Problem Statement](#-the-problem-statement)
- [✅ How BlogStudio Solves It](#-how-blogstudio-solves-it)
- [🏗️ System Architecture & Agentic Pipeline](#️-system-architecture--agentic-pipeline)
- [🎯 Precision Prompt Engineering Architecture](#-precision-prompt-engineering-architecture)
- [🧠 Core Technologies & Terminologies](#-core-technologies--terminologies)
- [🧬 Graph State & Pydantic Schemas](#-graph-state--pydantic-schemas)
- [📊 Observability & Cost Tracing (LangSmith)](#-observability--cost-tracing-langsmith)
- [📂 Project Structure](#-project-structure)
- [⚙️ Prerequisites & Installation](#️-prerequisites--installation)
- [🔐 API Keys & Environment Configuration (`.env`)](#-api-keys--environment-configuration-env)
- [🚀 Running the Agent (Interactive HITL Flow)](#-running-the-agent-interactive-hitl-flow)
- [🧪 Routing & HITL Guardrail Matrix](#-routing--hitl-guardrail-matrix)

---

## 🚨 The Problem Statement

Standard single-prompt LLM blog generators fail to meet production editorial standards due to four critical engineering bottlenecks:

1. **Unverified Hallucinations & Stale Data:** Relying purely on pre-trained model weights produces outdated statistics, fabricated citations, and inaccurate claims on fast-moving topics—while blindly searching the web for evergreen topics wastes tokens and latency.
2. **Monolithic, Low-Depth Drafts:** Asking an LLM to write an entire 2,000-word article in one shot leads to shallow coverage, repetitive filler, missed subtopics, and inconsistent tone.
3. **Runaway Autonomous Tool Loops & API Costs:** Unsupervised agents can get stuck in infinite search loops, burn through API quotas, or write unwanted files to disk without human review.
4. **Zero Observability:** Without granular tracing, developers cannot see why an agent chose a search query, how many reasoning tokens were consumed, or where latency occurred.

---

## ✅ How BlogStudio Solves It

**BlogStudio** acts as a **supervised, multi-agent editorial pipeline** built on LangGraph that balances autonomous execution with strict human governance:

| Capability | Mechanism | Impact |
| :--- | :--- | :--- |
| **Adaptive Research Routing** | Structured `RouterDecision` (`closed_book` / `hybrid` / `open_book`) | Saves tokens and latency on evergreen topics while triggering targeted Tavily searches for fresh or fast-moving subjects. |
| **Human-in-the-Loop (HITL) Gates** | LangGraph `interrupt()` + `Command(resume=...)` + `MemorySaver` | Pauses execution for explicit human approval (`yes`/`no`) before running web searches and before saving the final `.md` file. |
| **Loop-Safe Web Research** | `ToolNode` + `tools_condition` + 2-round safety cap | Prevents infinite tool-calling loops by forcing a clean, tool-free synthesis pass after 2 search rounds. |
| **Orchestrator–Worker Fan-Out** | Strict Pydantic `Plan`/`Task` schemas + LangGraph `Send` API | Breaks the blog into 5–7 non-overlapping sections written by dedicated worker agents and merged via `operator.add`. |
| **Rate-Limit & File Resilience** | `max_concurrency=1`, `max_retries=2`, `uuid` threads, `re.sub` sanitizer | Respects Groq TPM limits, isolates checkpoint runs, and guarantees Windows-safe UTF-8 Markdown filenames. |

---

## 🏗️ System Architecture & Agentic Pipeline

### End-to-End Interactive Flow

```mermaid
flowchart TB
    subgraph UserLayer ["🧑💻 Human-in-the-Loop Control Layer"]
        User(["👤 User / Editor\n(Blog Topic + Approvals)"])
    end

    subgraph RoutingLayer ["🧭 Adaptive Routing Layer"]
        Router["🔀 router Node\n• Classifies Topic\n• closed_book / hybrid / open_book\n• Generates Targeted Queries"]
    end

    subgraph ResearchLayer ["🌐 Supervised Research Loop (Conditional)"]
        HITL1{"✋ HITL Gate #1\nApprove Web Search?\n(interrupt)"}
        ResNode["🔍 research_node\n• llm_with_tools\n• 2-Round Safety Cap\n• Fact Synthesis"]
        Tools["🛠️ ToolNode\n• TavilySearch (max_results=3)\n• Titles, URLs & Snippets"]
        HITL1 -->|"Approved"| ResNode
        ResNode <-->|"tools_condition"| Tools
    end

    subgraph ProductionLayer ["🏭 Orchestrator–Worker Production Pipeline"]
        Orch["📋 orchestrator Node\n• Generates Pydantic Plan\n• 5–7 Structured Tasks\n• Exactly 1 common_mistakes"]
        Fanout["⚡ fanout (Send API)\nDispatches Tasks to Workers"]
        Worker["✍️ worker Nodes\n• Grounded in Research Brief\n• ±15% Target Word Count\n• Pure Markdown Sections"]
        Reducer["🧩 reducer Node\n• Merges via operator.add\n• Sanitizes Filename (re.sub)"]
        HITL2{"✋ HITL Gate #2\nApprove File Save?\n(400-char Preview)"}
        Output[("📄 Publication-Ready\nMarkdown File (.md)")]

        Orch --> Fanout --> Worker --> Reducer --> HITL2 -->|"Approved"| Output
    end

    User -->|"1. Enter Topic"| Router
    Router -->|"research_needed == True"| HITL1
    Router -->|"research_needed == False\n(closed_book)"| Orch
    HITL1 -.->|"Skipped by User"| Orch
    ResNode -->|"Synthesized Brief"| Orch
    User <-->|"Approve / Skip"| HITL1
    User <-->|"Approve / Skip"| HITL2

    style UserLayer fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#fff
    style RoutingLayer fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style ResearchLayer fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#fff
    style ProductionLayer fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#fff
```

### Compiled LangGraph State Diagram

<p align="center">
  <img src="./assets/workflow_graph.png" alt="BlogStudio Compiled LangGraph Workflow" width="380" />
</p>

### Step-by-Step Execution Lifecycle

```text
[1] TOPIC INPUT     ──► User enters: "India's Semiconductor Mission 2024"
[2] SMART ROUTING   ──► `router` classifies mode as `open_book` & generates 4 targeted search queries
[3] HITL GATE #1    ──► Graph pauses via `interrupt()` ──► User reviews queries & approves (`yes`)
[4] LIVE RESEARCH   ──► `research_node` invokes `tavily` via `ToolNode` & synthesizes a factual brief
[5] BLOG PLANNING   ──► `orchestrator` builds a Pydantic `Plan` (5–7 `Task` sections + word budgets)
[6] MAP-REDUCE      ──► `fanout` dispatches each `Task` via `Send("worker", ...)` ──► merged via `operator.add`
[7] HITL GATE #2    ──► `reducer` shows 400-char preview & sanitized `.md` filename ──► User approves ──► Saved!
```

---

## 🎯 Precision Prompt Engineering Architecture

A defining feature of **BlogStudio** is its role-specialized, guardrail-heavy prompting strategy. Every node uses a dedicated system prompt paired with structured output or strict formatting constraints:

| Agent Node | Assigned Persona | Prompt Engineering Techniques Implemented |
| :--- | :--- | :--- |
| **`router`** | Research Routing Agent | • **Strict Decision Boundaries:** Explicit criteria separating `closed_book` (0 queries), `hybrid` (1–3 targeted queries), and `open_book` (2–4 comprehensive queries).<br>• **Search Query Hygiene:** Mandates concise, keyword-rich, non-overlapping queries with year/version awareness.<br>• **Schema Lock:** Bound to `RouterDecision` via `.with_structured_output()`. |
| **`research_node`** | Technical Research Assistant | • **Explicit Tool Lifecycle:** Instructs the LLM to call `tavily` for each query, then *stop calling tools* and synthesize.<br>• **Fact & Citation Preservation:** Requires keeping exact figures, versions, dates, and source URLs.<br>• **Loop-Break Fallback Prompt:** After 2 tool rounds, switches to a dedicated tool-free synthesis prompt (`Do NOT call any tools`) to guarantee termination. |
| **`orchestrator`** | Blog Content Strategist | • **Audience & Tone Calibration:** Enforces plain-English explanations, natural editorial flow, and zero robotic filler.<br>• **Hard Structural Rules:** Mandates 5–7 sections, 1-sentence goals, 3–5 non-overlapping bullets, 120–450 word budgets, and **exactly one** `common_mistakes` section.<br>• **Actionable Few-Shot Directives:** Explicitly bans vague bullets (e.g., *"Explain the topic"*) and gives concrete examples.<br>• **Zero-Hallucination Policy:** Anchors the outline to `Research Context` and forbids inventing stats or quotes. |
| **`worker`** | Senior Technical Writer & Developer Advocate | • **Strict Execution & Length Control:** Must cover *all* bullets in exact order without skipping/merging and stay within **±15%** of `target_words`.<br>• **Research Grounding:** Treats `Research Context` as the single source of truth, ignores irrelevant snippets, and cites provided URLs inline.<br>• **High-Bar Markdown Style:** Requires `## <Section Title>` (no H1/meta-commentary), concrete details, trade-offs, and a one-sentence `"why"` for every best practice. |

---

## 🧠 Core Technologies & Terminologies

| Technology / Concept | Role in Architecture | Why It Matters |
| :--- | :--- | :--- |
| **LangGraph (`StateGraph`)** | Stateful, cyclic multi-agent orchestration framework. | Enables conditional routing, tool-calling loops, dynamic fan-out (`Send`), and checkpointed pauses. |
| **Human-in-the-Loop (`interrupt`)** | Native LangGraph pause/resume mechanism backed by `MemorySaver`. | Lets humans inspect and approve/reject live web searches and disk writes mid-execution via `Command(resume=...)`. |
| **Groq (`ChatGroq`)** | Ultra-fast LLM inference engine running `openai/gpt-oss-120b`. | Delivers high-speed reasoning and structured outputs with `max_retries=2` and `max_concurrency=1` TPM protection. |
| **Tavily (`TavilySearch`)** | AI-native web search API wrapped as a LangChain `@tool`. | Returns clean, LLM-ready titles, URLs, and content snippets (`max_results=3`) for factual grounding. |
| **Pydantic (`BaseModel`)** | Runtime data validation and schema enforcement. | Guarantees `RouterDecision`, `Plan`, and `Task` outputs strictly match expected types, lengths, and literals. |
| **Map-Reduce (`Send` + `operator.add`)** | Dynamic task fan-out and state reduction pattern. | Allows each blog section to be drafted independently with focused context and automatically concatenated in order. |
| **LangSmith** | End-to-end LLM observability and tracing platform. | Tracks node latency, token usage, reasoning tokens, tool calls, and exact dollar cost per run. |

---

## 🧬 Graph State & Pydantic Schemas

### Graph `State` (`TypedDict`)
| Field | Type | Reducer / Purpose |
| :--- | :--- | :--- |
| `topic` | `str` | User-provided blog topic |
| `research_needed` | `bool` | Routing flag from `RouterDecision` |
| `mode` | `str` | `"closed_book"`, `"hybrid"`, or `"open_book"` |
| `queries` | `List[str]` | Targeted search queries generated by the router |
| `messages` | `Annotated[List[AnyMessage], add_messages]` | Conversation & tool-call history required by `ToolNode` & `tools_condition` |
| `research_results` | `List[str]` | Synthesized Tavily research brief passed to planner & workers |
| `plan` | `Plan` | Structured blog outline containing `Task` items |
| `sections` | `Annotated[List[str], operator.add]` | Concatenates Markdown sections returned by workers |
| `final` | `str` | Final compiled Markdown blog post |

### Pydantic Models
- **`RouterDecision`**: `research_needed: bool`, `mode: Literal["closed_book", "hybrid", "open_book"]`, `queries: List[str]`
- **`Plan`**: `blog_title: str`, `audience: str`, `tone: str`, `tasks: List[Task]`
- **`Task`**: `id: int`, `title: str`, `goal: str`, `bullets: List[str]` (3–5 items), `target_words: int` (120–450), `section_type: Literal["intro", "core", "examples", "checklist", "common_mistakes", "conclusion"]`

---

## 📊 Observability & Cost Tracing (LangSmith)

Every execution is automatically logged to LangSmith (`LANGSMITH_PROJECT = 'BlogAgent_RouterAndImprovisedPrompt'`), providing full waterfall visibility into `ChatGroq` reasoning tokens, `tavily_search` latency, and exact per-turn cost breakdowns:

<p align="center">
  <img src="./assets/langsmith_trace.png" alt="LangSmith Tracing & Cost Breakdown" width="900" />
</p>

---

## 📂 Project Structure

```text
BlogStudio-Agent/
├── assets/
│   ├── workflow_graph.png      # Compiled LangGraph state diagram
│   └── langsmith_trace.png     # LangSmith tracing & cost breakdown screenshot
├── Blog6_BlogAgent_HITL.ipynb  # Main Jupyter Notebook containing the multi-agent graph
├── .env                        # Local API keys (gitignored — never commit!)
├── requirements.txt            # Python dependencies
└── README.md                   # Architecture and setup documentation
```

---

## ⚙️ Prerequisites & Installation

### 1. System Requirements
- **Python 3.10+**
- **Jupyter Notebook** or **VS Code** with the Jupyter extension
- API keys for **Groq** and **Tavily** *(LangSmith optional)*

### 2. Fork, Clone & Install Dependencies

```bash
# 1. Fork this repository on GitHub, then clone your fork:
git clone https://github.com/<your-username>/BlogStudio-Agent.git
cd BlogStudio-Agent

# 2. Create and activate a virtual environment
# Windows:
python -m venv venv
venv\Scripts\activate

# macOS / Linux:
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🔐 API Keys & Environment Configuration (`.env`)

### How to Get Your API Keys
1. **Groq API Key (Required):** Sign up at [console.groq.com](https://console.groq.com/) → **API Keys** → **Create API Key**.
2. **Tavily API Key (Required):** Sign up at [app.tavily.com](https://app.tavily.com/) and copy your default API key from the dashboard.
3. **LangSmith API Key (Optional):** Sign up at [smith.langchain.com](https://smith.langchain.com/) → **Settings → API Keys** → generate a Personal Access Token.

### Create Your `.env` File
Create a `.env` file in the root directory *(ensure `.env` is in your `.gitignore`)*:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
TAVILY_API_KEY=tvly-your_tavily_api_key_here

# Optional: Enable LangSmith Tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_your_langsmith_api_key_here
LANGSMITH_PROJECT=BlogAgent_RouterAndImprovisedPrompt
```

| Variable | Description |
| :--- | :--- |
| `GROQ_API_KEY` | Authenticates `ChatGroq` (`openai/gpt-oss-120b`) for routing, planning, and writing. |
| `TAVILY_API_KEY` | Authenticates `TavilySearch` for live web research in `hybrid` and `open_book` modes. |
| `LANGSMITH_TRACING` | Set to `true` to enable automatic LangGraph waterfall tracing. |
| `LANGSMITH_API_KEY` | Personal Access Token for logging runs to your LangSmith workspace. |
| `LANGSMITH_PROJECT` | Target LangSmith project name (`BlogAgent_RouterAndImprovisedPrompt`). |

---

## 🚀 Running the Agent (Interactive HITL Flow)

1. Open `Blog6_BlogAgent_HITL.ipynb` in Jupyter Notebook or VS Code:
   ```bash
   jupyter notebook
   ```
2. Run all cells sequentially.
3. Enter your blog topic and respond to the **Human-in-the-Loop** approval gates:

```text
Enter blog topic: India's Semiconductor Mission 2024

==================================================
HUMAN APPROVAL REQUIRED [web_search]
Approve web search using Tavily for these queries? (yes/no)
Mode: open_book
Queries:
  - India semiconductor mission 2024 budget and objectives
  - latest semiconductor fab projects in India 2024 investments
  - global impact of India's semiconductor mission on supply chain 2024
  - foreign companies partnering with India semiconductor mission 2024
==================================================
Your decision (yes/no): yes

==================================================
HUMAN APPROVAL REQUIRED [save_file]
Save final blog post to 'building_a_datadriven_impact_engine_for_indias_semiconductor_mission.md'? (yes/no)
Filename: building_a_datadriven_impact_engine_for_indias_semiconductor_mission.md
Preview:
# Building a Data-Driven Impact Engine for India’s Semiconductor Mission

## Intro – Why a Technical Impact Engine?
...
==================================================
Your decision (yes/no): yes
Saved to: .../building_a_datadriven_impact_engine_for_indias_semiconductor_mission.md

Workflow completed!
```

---

## 🧪 Routing & HITL Guardrail Matrix

| Scenario | Input / Trigger | Agent Guardrail Action & Outcome |
| :--- | :--- | :--- |
| **Evergreen Topic** | *"How Binary Search Works in Python"* | `router` selects `closed_book` (`queries=[]`) → skips Tavily entirely → routes straight to `orchestrator`. |
| **Fast-Moving Topic** | *"India's Semiconductor Mission 2024"* | `router` selects `open_book` (2–4 queries) → pauses at **HITL Gate #1** for human approval before searching. |
| **User Rejects Search** | User inputs `no` at **HITL Gate #1** | Skips Tavily cleanly (`research_results=[]`), logs skip message, and proceeds to `orchestrator` using core knowledge. |
| **Runaway Tool Loop** | `research_node` exceeds 2 tool-calling rounds | Safety cap intercepts loop and invokes a tool-free LLM synthesis pass to guarantee graph termination. |
| **Groq TPM Rate Limit** | Multiple sections dispatched via `Send` | `max_concurrency=1` + `max_retries=2` throttle worker execution to prevent 429 rate-limit failures. |
| **Illegal Filename Chars** | Blog title contains `:`, `?`, or `/` | `re.sub` sanitizes the title into a clean, lowercase, Windows-safe `.md` filename before **HITL Gate #2**. |
| **User Rejects File Save** | User inputs `no` at **HITL Gate #2** | Skips writing to disk while still returning the compiled `final` Markdown string in the graph state. |
