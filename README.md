# 🤖 AgentFlow AI — Agentic Chatbot with LangGraph

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/LangGraph-1.2.0-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangGraph 1.2.0" />
  <img src="https://img.shields.io/badge/Streamlit-1.58.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit 1.58.0" />
  <img src="https://img.shields.io/badge/Gemini-3.5%20Flash%20Lite-4285F4?style=for-the-badge&logo=google&logoColor=white" alt="Gemini 3.5 Flash Lite" />
  <img src="https://img.shields.io/badge/Vector%20Store-FAISS-0467DF?style=for-the-badge" alt="FAISS" />
  <img src="https://img.shields.io/badge/Persistence-SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite" />
</p>

**AgentFlow AI** is an incremental **Agentic AI Chatbot** built with **LangGraph**, **LangChain**, **Google Gemini**, **FAISS**, **SQLite**, and **Streamlit**. The repository progresses step by step from a minimal in-memory conversational graph to a full-featured agentic system supporting **persistent multi-thread memory**, **live tool execution** (Tavily Search, OpenWeather, Alpha Vantage Stock Quotes, and Calculator), **PDF Retrieval-Augmented Generation (RAG)**, and **Human-in-the-Loop (HITL)** approval interrupts.

🚀 **[Live Demo — Try AgentFlow AI](https://agentflow-ai-7udm.onrender.com/)** | [GitHub Repository](https://github.com/sanjana22032005-cmd/AgentFlow-AI)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://agentflow-ai-7udm.onrender.com/)

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Architecture Diagram](#-architecture-diagram)
- [Application Variants](#-application-variants)
- [Folder Structure](#-folder-structure)
- [Installation](#-installation)
- [Environment Configuration](#-environment-configuration)
- [Usage Instructions](#-usage-instructions)
- [Tools Reference](#-tools-reference)
- [Free-Tier Limits & Limitations](#-free-tier-limits--limitations)

---

## 🌟 Project Overview

AgentFlow AI demonstrates how to architect stateful, tool-using conversational agents using **LangGraph's `StateGraph`** abstraction. Rather than hiding complexity behind a single monolithic script, the codebase is organized into progressive backend and frontend stages:

1. **Core Conversational Graph** (`agentic_chatbot_backend.py`) — Single-node `StateGraph` using `gemini-3.5-flash-lite` (configurable via `GEMINI_MODEL`) with `MemorySaver`.
2. **Multi-Thread Chat UI** (`app_thread.py`) — UUID-based conversation switching in Streamlit.
3. **Persistent SQLite Memory** (`agentic_chatbot_db_backend.py` + `app_db.py`) — Durable conversation checkpoints stored in `chatbot.db` using `SqliteSaver`.
4. **Tool-Augmented ReAct Agent** (`agentic_chatbot_tool_backend.py` + `app_tool.py`) — Conditional routing between `chat_node` and `ToolNode` with real-time `st.status` tool indicators.
5. **Agentic PDF RAG** (`agentic_chatbot_rag_backend.py` + `app_rag.py`) — Inline PDF upload in `st.chat_input`, chunking, `GoogleGenerativeAIEmbeddings`, local `FAISS` indexing, and a `rag_tool` retriever.
6. **Human-in-the-Loop (HITL) Governance** (`agentic_chatbot_hitl_backend.py` + `app_hitl.py`) — Graph execution pausing via LangGraph `interrupt()` for sensitive actions (`purchase_stock`) and resuming via `Command(resume=...)` with checkpoint-backed state recovery across browser refreshes.

---

## ✨ Key Features

- **Token-by-Token Streaming UI**: Streams `AIMessage` tokens smoothly in Streamlit via `chatbot.stream(..., stream_mode="messages")` and `st.write_stream`, while filtering out intermediate `ToolMessage` payloads from the final message bubble.
- **Persistent Multi-Thread Conversations**: Automatically generates unique UUID `thread_id`s, persists graph states in `chatbot.db` via `SqliteSaver`, and restores past threads in the sidebar via `get_all_threads()`.
- **Multi-Tool Agentic Routing**: Uses `llm.bind_tools(tools)` and LangGraph's `tools_condition` to autonomously decide when to answer directly or invoke tools:
  - **Web Search** (`TavilySearch` via `TAVILY_API_KEY`)
  - **Math Evaluator** (`calculator`)
  - **Live Stock Quotes** (`get_stock_price` via Alpha Vantage `GLOBAL_QUOTE` & `ALPHA_VANTAGE_API_KEY`)
  - **Real-Time Weather** (`get_current_weather` via OpenWeather Geocoding + Weather APIs & `OPENWEATHER_API_KEY`)
  - **Document Retrieval** (`rag_tool` via FAISS)
  - **Gated Stock Purchase** (`purchase_stock` with HITL approval)
- **Inline PDF RAG Pipeline**: Upload PDFs directly from the chat bar (`accept_file=True, file_type=["pdf"]`), split text with `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`), embed with `gemini-embedding-001`, preserve original filename & page metadata, deduplicate via SHA-256 hash, and append to `faiss_db/`.
- **Human-in-the-Loop (HITL) Interrupt & Resume**:
  - `purchase_stock` triggers `langgraph.types.interrupt(...)` before confirming a simulated trade.
  - The Streamlit frontend (`app_hitl.py`) inspects checkpoint interrupts (`get_pending_interrupt`, `sync_pending_interrupt`), disables chat input while pending, and renders **Approve Purchase** / **Reject Purchase** buttons to resume execution with `Command(resume="yes" | "no")`.
- **LangSmith Tracing Ready**: Frontend configurations (`app_db.py`, `app_tool.py`, `app_rag.py`, `app_hitl.py`) pass `metadata={"thread_id": ...}` and `run_name` (`chat_trace` / `hitl_resume_trace`) for observability when LangSmith environment variables are enabled.
- **Interactive CLI & Notebooks**: Includes standalone CLI scripts (`chatbot_without_hitl.py`, `chatbot_with_hitl.py`, `test.py`), Excalidraw design diagrams (`demo.excalidraw`, `HITL.excalidraw`), and exploratory Jupyter notebooks in `notebooks/`.

---

## 🛠 Tech Stack

| Category | Technology / Package | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Orchestration** | `langgraph` | `1.2.0` | Stateful agent graph (`StateGraph`, `ToolNode`, `tools_condition`, `interrupt`, `Command`) |
| **Persistence** | `langgraph-checkpoint-sqlite` / `sqlite3` | `3.1.0` | Durable thread & interrupt state checkpointing (`chatbot.db`) |
| **LLM & Embeddings** | `langchain-google-genai` | `4.2.4` | `gemini-3.5-flash-lite` chat model (configurable via `GEMINI_MODEL`) & `gemini-embedding-001` embeddings |
| **Frontend UI** | `streamlit` | `1.58.0` | Chat interface, sidebar threads, streaming status boxes, file upload, HITL controls |
| **Vector Database** | `faiss-cpu` | `1.14.3` | Local similarity search index (`faiss_db/`) |
| **Document Processing** | `pypdf`, `langchain-text-splitters`, `langchain-community` | `6.13.2`, `1.1.2`, `0.4.2` | PDF loading (`PyPDFLoader`) and recursive text chunking |
| **Web Search** | `langchain-tavily`, `tavily-python` | `0.2.18`, `0.7.26` | Official Tavily search tool (`TavilySearch`) |
| **External HTTP APIs** | `requests` | `2.34.2` | OpenWeatherMap (`/geo/1.0/direct`, `/data/2.5/weather`) & Alpha Vantage (`GLOBAL_QUOTE`) |
| **Validation & Config** | `pydantic`, `python-dotenv` | `2.10.4`, `1.2.2` | Schema typing and `.env` environment loading |

---

## 🏗 Architecture Diagram

The complete flagship workflow (`agentic_chatbot_hitl_backend.py` + `app_hitl.py`) connects the Streamlit UI, LangGraph ReAct loop, local persistence stores, and external APIs as follows:

```mermaid
flowchart TD
    User([👤 User / Streamlit UI]) -->|Text Prompt or PDF Upload| UI[app_hitl.py]
    UI -->|PDF attached| Ingest[ingest_rag_document<br/>PyPDFLoader + RecursiveCharacterTextSplitter]
    Ingest -->|gemini-embedding-001| FAISS[(FAISS Vector Store<br/>faiss_db/)]

    UI -->|chatbot.stream / thread_id| GraphStart((START))
    GraphStart --> ChatNode[chat_node<br/>SystemMessage + Gemini LLM]
    ChatNode -->|tools_condition| Router{Tool Call?}

    Router -->|No tool needed| GraphEnd((END))
    GraphEnd -->|Stream AIMessage chunks| UI

    Router -->|Tool requested| ToolNode[ToolNode]
    ToolNode --> Tavily[search_tool<br/>TavilySearch]
    ToolNode --> Calc[calculator<br/>Math Eval]
    ToolNode --> StockPrice[get_stock_price<br/>Alpha Vantage API]
    ToolNode --> Weather[get_current_weather<br/>OpenWeatherMap API]
    ToolNode --> RagTool[rag_tool<br/>FAISS Similarity k=4]
    RagTool <--> FAISS

    ToolNode --> Purchase[purchase_stock<br/>HITL Tool]
    Purchase -->|interrupt| Pause([⏸️ Graph Paused in Checkpoint])
    Pause -->|sync_pending_interrupt| ApprovalUI[Approve / Reject Buttons]
    ApprovalUI -->|Command resume='yes'/'no'| Purchase
    Purchase --> ToolResult[ToolMessage Result]

    Tavily --> ToolResult
    Calc --> ToolResult
    StockPrice --> ToolResult
    Weather --> ToolResult
    RagTool --> ToolResult
    ToolResult --> ChatNode

    ChatNode -.->|State & Checkpoints| SQLite[(SQLite Checkpointer<br/>chatbot.db)]
    Pause -.->|Pending Interrupt State| SQLite
```

---

## 🧩 Application Variants

Run any stage independently depending on which capability set you want to explore:

| Streamlit App | Backend Module | Checkpointer | Capabilities Included |
| :--- | :--- | :--- | :--- |
| `non_stream.py` | `agentic_chatbot_backend.py` | `MemorySaver` | Single-thread blocking `invoke()` chat (Gemini) |
| `app_simple.py` | `agentic_chatbot_backend.py` | `MemorySaver` | Single-thread streaming chat (Gemini) |
| `app_thread.py` | `agentic_chatbot_backend.py` | `MemorySaver` | Multi-thread sidebar & conversation switching (in-memory) |
| `app_db.py` | `agentic_chatbot_db_backend.py` | `SqliteSaver` | Persistent SQLite threads (`chatbot.db`) + Gemini |
| `app_tool.py` | `agentic_chatbot_tool_backend.py` | `SqliteSaver` | SQLite threads + Tavily, Calculator, Alpha Vantage, OpenWeather + `st.status` |
| `app_rag.py` | `agentic_chatbot_rag_backend.py` | `SqliteSaver` | All tools + inline PDF upload + FAISS RAG (`rag_tool`) |
| **`app_hitl.py`** *(Flagship)* | `agentic_chatbot_hitl_backend.py` | `SqliteSaver` | **All features above + `purchase_stock` HITL `interrupt()` & approval UI** |

---

## 📁 Folder Structure

```text
Agentic-Chatbot-using-LangGraph/
├── agentic_chatbot_backend.py        # Stage 1: Minimal Gemini graph with MemorySaver
├── agentic_chatbot_db_backend.py     # Stage 3: Gemini + SqliteSaver (chatbot.db)
├── agentic_chatbot_tool_backend.py   # Stage 4: ReAct graph with Tavily, Calculator, Alpha Vantage, OpenWeather
├── agentic_chatbot_rag_backend.py    # Stage 5: Adds PyPDFLoader, FAISS ingestion & rag_tool
├── agentic_chatbot_hitl_backend.py   # Stage 6: Adds HITL purchase_stock with LangGraph interrupt()
│
├── non_stream.py                     # Minimal non-streaming Streamlit app
├── app_simple.py                     # Minimal streaming Streamlit app
├── app_thread.py                     # Multi-thread Streamlit app (in-memory)
├── app_db.py                         # Multi-thread Streamlit app with SQLite persistence
├── app_tool.py                       # Tool-calling UI with live st.status tool indicators
├── app_rag.py                        # RAG-enabled UI with inline PDF uploader in chat input
├── app_hitl.py                       # Full flagship UI with HITL Approve/Reject controls
│
├── chatbot_without_hitl.py           # CLI chatbot + RAG + tools (mock purchase without HITL)
├── chatbot_with_hitl.py              # CLI chatbot + RAG + tools (with interrupt/Command HITL)
├── test.py                           # Minimal streaming test script
│
├── faiss_db/                         # Local FAISS vector store (created/updated on PDF ingestion)
│   ├── index.faiss
│   └── index.pkl
│
├── notebooks/                        # Experimental Jupyter notebooks & sample PDF
│   ├── Chatbot_workflow.ipynb
│   ├── tools_demo.ipynb
│   ├── rag_demo.ipynb
│   ├── HITL_demo.ipynb
│   └── my_paper.pdf
│
├── demo.excalidraw                   # System architecture & workflow diagram (Excalidraw)
├── HITL.excalidraw                   # Human-in-the-Loop flow diagram (Excalidraw)
├── chatbot.db                        # Local SQLite database for LangGraph checkpoints (gitignored)
├── .env.example                      # Template environment variables file (safe to commit)
├── requirements.txt                  # Pinned Python dependencies
├── .gitignore                        # Excludes .env, caches, virtualenvs, and *.db files
├── IMPROVEMENTS.txt                  # Enhancement roadmap & architectural recommendations
└── README.md                         # Project documentation
```

---

## ⚙️ Installation

### Prerequisites
- **Python 3.11** (recommended; matches project setup)
- **Conda** or **`venv`** for isolated environment management

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd Agentic-Chatbot-using-LangGraph
```

### 2. Create & Activate Virtual Environment

**Using Conda:**
```bash
conda create -n langgraph-test python=3.11 -y
conda activate langgraph-test
```

**Or using Python `venv`:**
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🔐 Environment Configuration

Create a `.env` file in the project root by copying `.env.example` (`.env` is excluded from Git via `.gitignore`):

```env
# Required: Google Gemini API key (free tier available via Google AI Studio)
GOOGLE_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

# Required for external tools (free-tier keys):
TAVILY_API_KEY=your_tavily_api_key
TAVILY_SEARCH_DEPTH=basic
OPENWEATHER_API_KEY=your_openweather_api_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key

# Optional: LangSmith Observability (set LANGSMITH_TRACING=false to disable)
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=your_project_name
```

---

## 🚀 Usage Instructions

### Run the Flagship Streamlit App (RAG + Tools + SQLite + HITL)
```bash
streamlit run app_hitl.py
```

### Run Other Progressive Streamlit Stages
```bash
streamlit run app_rag.py       # Tools + PDF RAG + SQLite persistence
streamlit run app_tool.py      # Tools + SQLite persistence
streamlit run app_db.py        # Chat + SQLite persistence
streamlit run app_thread.py    # Multi-thread in-memory chat
streamlit run app_simple.py    # Basic streaming chat
streamlit run non_stream.py    # Basic non-streaming chat
```

### Run the Interactive CLI Demos
```bash
# CLI with Human-in-the-Loop approval prompt for stock purchases
python chatbot_with_hitl.py

# CLI without HITL (auto-completes simulated stock purchase)
python chatbot_without_hitl.py
```

### Example Prompts to Try
- **General Chat**: *"Explain how LangGraph checkpoints work."*
- **Web Search**: *"What are the latest updates on LangGraph?"*
- **Calculator**: *"Compute `math.sqrt(144) * 25 + 18`."*
- **Weather**: *"What is the current weather in Dhaka?"*
- **Stock Price**: *"What is the current stock price of AAPL?"*
- **PDF RAG**: Attach a PDF (e.g., `notebooks/my_paper.pdf`) via the chat input attachment button and ask: *"Summarize the key findings in the uploaded document."*
- **HITL Approval**: *"Buy 10 shares of AAPL."* → The graph pauses and displays **✅ Approve Purchase** / **❌ Reject Purchase** buttons before completing the order.

---

## 🧰 Tools Reference

| Tool Name | Implementation | Env Variable | Description |
| :--- | :--- | :--- | :--- |
| `search_tool` | `TavilySearch` (`langchain-tavily`) | `TAVILY_API_KEY` | Searches the web (`max_results=5`, `topic="general"`, `search_depth="basic"` by default, configurable via `TAVILY_SEARCH_DEPTH`). |
| `calculator` | `@tool calculator(expression)` | None | Safely evaluates arithmetic expressions via Python AST parsing (supports `+`, `-`, `*`, `/`, `**`, `%`, `//`, parentheses, `sqrt`, `abs`, `round`, `min`, `max`, `sum`, `pow`). |
| `get_stock_price` | `@tool get_stock_price(symbol)` | `ALPHA_VANTAGE_API_KEY` | Fetches Alpha Vantage `GLOBAL_QUOTE` data (`symbol`, `price`, `previous_close`, `change`, `change_percent`, `latest_trading_day`). |
| `get_current_weather` | `@tool get_current_weather(location)` | `OPENWEATHER_API_KEY` | Resolves coordinates via OpenWeather Geocoding API and returns metric current weather conditions. |
| `rag_tool` | `@tool rag_tool(query)` (FAISS) | `GOOGLE_API_KEY` | Retrieves top-4 (`k=4`) similarity chunks with source and page metadata from `faiss_db/`. |
| `purchase_stock` | `@tool purchase_stock(symbol, quantity)` | None | Simulated stock purchase gated by `langgraph.types.interrupt(...)` for human approval. |

---

## ⚠️ Free-Tier Limits & Limitations

- **Tavily Search (Free Researcher Plan)**: **1,000 API credits/month** (100 RPM). Uses `search_depth="basic"` (**1 credit per request**) by default to conserve free-tier quota, and can be switched via `TAVILY_SEARCH_DEPTH=advanced` (**2 credits per request**).
- **OpenWeatherMap (Free Weather Plan)**: **60 calls/minute** and **1,000,000 calls/month** for `/geo/1.0/direct` and `/data/2.5/weather` (each uncached city lookup uses 2 calls). Newly generated OpenWeather API keys can take up to a couple of hours to activate.
- **Alpha Vantage (Free Tier)**: Strictly limited to **25 requests/day** and **5 requests/minute**. The `GLOBAL_QUOTE` endpoint does not return `currency` or `exchange`, so those fields are returned as `None` to avoid spending a second daily credit on `SYMBOL_SEARCH`.
- **Google Gemini Free Tier**: Chat (`gemini-3.5-flash-lite`, configurable via `GEMINI_MODEL`) and RAG embeddings (`gemini-embedding-001`) are subject to Google AI Studio free-tier RPM/TPM limits.
- **Simulated Stock Trading**: `purchase_stock` is a mock tool for demonstrating LangGraph HITL workflows and does not connect to any real brokerage.
- **FAISS Retrieval Threshold**: `rag_tool` filters similarity matches by L2 distance (`<= 0.85`) to avoid injecting unrelated chunks and clearly refuse out-of-document questions.
