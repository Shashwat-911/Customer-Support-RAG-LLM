# 🤖 Customer Support RAG — AI-Powered Support Assistant

> A **Retrieval-Augmented Generation (RAG)** system built for intelligent customer support, powered by **LangGraph**, **ChromaDB**, **Groq LLM**, and a **Human-in-the-Loop (HITL)** escalation mechanism.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Project Architecture](#-project-architecture)
  - [High-Level Flow](#high-level-flow)
  - [LangGraph Pipeline](#langgraph-pipeline)
  - [Module Breakdown](#module-breakdown)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Running the Project](#-running-the-project)
- [How It Works — Step by Step](#-how-it-works--step-by-step)
- [Escalation Memory (HITL)](#-escalation-memory-hitl)
- [Configuration Reference](#-configuration-reference)
- [Troubleshooting](#-troubleshooting)

---

## 🌟 Overview

This project is a **terminal-based AI customer support assistant** for a fictional company called **TechNova**. It ingests a PDF knowledge base, chunks and embeds it into a local ChromaDB vector store, and then uses a LangGraph-orchestrated pipeline to:

1. **Retrieve** the most relevant chunks for a user query
2. **Assess** whether the query can be confidently answered from the knowledge base
3. **Answer** the query using a Groq-hosted LLM (`llama-3.3-70b-versatile`), OR
4. **Escalate** it to a human agent if confidence is too low — and remember that response for future similar queries

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 📄 PDF Knowledge Base | Ingests any PDF file as the source of truth |
| 🔍 Semantic Search | Uses `all-MiniLM-L6-v2` embeddings + ChromaDB for similarity-based retrieval |
| 🧠 LangGraph Orchestration | Multi-node stateful pipeline with conditional routing |
| 🤖 Groq LLM | Fast inference using `llama-3.3-70b-versatile` via Groq API |
| 👤 Human-in-the-Loop | Escalates unanswerable queries to a human agent interactively |
| 💾 Escalation Memory | Caches human responses using Jaccard similarity for future reuse |
| 🎨 Rich CLI | Beautiful terminal output using the `rich` library |
| ⚡ Auto-Ingestion | Automatically ingests the PDF if no vector store exists yet |

---

## 🏗 Project Architecture

### High-Level Flow

```
User Query (CLI)
      │
      ▼
┌─────────────┐
│   main.py   │  ← Entry point — handles CLI loop & display
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   graph.py  │  ← LangGraph pipeline (retrieve → assess → answer/escalate)
└──────┬──────┘
       │
   ┌───┴───────────────────┐
   │                       │
   ▼                       ▼
retriever.py            hitl.py
(ChromaDB lookup)   (Human escalation + memory)
   │
   ▼
ingest.py  ←  data/knowledge_base.pdf
(PDF → chunks → embeddings → ChromaDB)
```

---

### LangGraph Pipeline

The core logic is a **stateful graph** with 4 nodes:

```
         ┌──────────────────────────────────┐
         │         GraphState               │
         │  query, retrieved_docs, context  │
         │  answer_text, confidence, route  │
         │  escalation_reason, final_resp.  │
         └──────────────────────────────────┘

[START]
   │
   ▼
┌──────────┐
│ retrieve │  Fetches top-K most similar docs from ChromaDB
└────┬─────┘
     │
     ▼
┌──────────┐
│  assess  │  Calls Groq LLM to evaluate: can_answer? confidence?
└────┬─────┘
     │
     ├─── confidence >= 0.5 & can_answer ──▶ ┌─────────────┐
     │                                        │ answer_node │  Generates answer from context
     │                                        └──────┬──────┘
     │                                               │
     └─── confidence < 0.5 OR off-topic ──▶ ┌───────┴──────┐
                                              │   escalate   │  HITL or cached memory
                                              └──────┬───────┘
                                                     │
                                                   [END]
```

---

### Module Breakdown

#### `config.py` — Global Configuration
Loads environment variables and defines all tunable parameters:
- LLM model name, API key, ChromaDB path, PDF path
- Chunking settings, embedding model, retrieval K, confidence threshold

#### `ingest.py` — PDF Ingestion Pipeline
- Loads the PDF from `data/knowledge_base.pdf` using `PyPDFLoader`
- Splits it into overlapping chunks using `RecursiveCharacterTextSplitter`
- Generates embeddings with `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`)
- Persists chunks into ChromaDB at `./chroma_db/`

#### `retriever.py` — Semantic Retrieval
- Singleton pattern — loads embeddings and ChromaDB once per session
- Performs cosine similarity search to retrieve top-K relevant chunks for a query

#### `graph.py` — LangGraph Orchestration (Core Logic)
- Defines `GraphState` TypedDict shared across all nodes
- **`retrieve_node`**: Calls `retriever.py` to fetch relevant documents
- **`assess_node`**: Prompts the LLM to evaluate relevance & output JSON `{intent, confidence, can_answer, escalation_reason}`
- **`answer_node`**: Generates a grounded, context-based answer
- **`escalate_node`**: Checks escalation memory first; if not found, triggers live human input
- **`routing_decision`**: Conditional edge — routes to `answer_node` or `escalate` based on state

#### `hitl.py` — Human-in-the-Loop & Escalation Memory
- **`escalate_to_human()`**: Displays an escalation panel and prompts a human agent to respond live
- **`log_escalation()`**: Appends escalation record to `escalations.log` and `escalations_db.json`
- **`check_escalation_db()`**: Uses **Jaccard similarity** between query word sets to find cached responses (threshold: ≥ 50% overlap)

#### `main.py` — CLI Entry Point
- Prints a styled banner using `rich`
- Auto-ingests PDF if no ChromaDB is found
- REPL loop: accepts user queries, calls `run_query()`, displays route + confidence + response
- Special commands: `exit`, `reingest`

---

## 📁 Project Structure

```
Customer support rag/
│
├── data/
│   └── knowledge_base.pdf        # Source PDF — the AI's knowledge base
│
├── chroma_db/                    # Auto-generated: ChromaDB vector store
│
├── config.py                     # All configuration constants
├── ingest.py                     # PDF → chunks → embeddings → ChromaDB
├── retriever.py                  # ChromaDB similarity search
├── graph.py                      # LangGraph nodes + pipeline
├── hitl.py                       # Human escalation + escalation memory
├── main.py                       # CLI entry point
│
├── escalations_db.json           # Persistent HITL response memory (JSON)
├── escalations.log               # Human escalation plain-text log (auto-generated)
│
├── requirements.txt              # Python dependencies
├── .env                          # API keys (you must create this)
│
├── HLD_RAG_Customer_Support.docx # High-Level Design document
├── LLD_RAG_Customer_Support.docx # Low-Level Design document
└── TechDoc_RAG_Customer_Support.docx  # Technical documentation
```

---

## 🛠 Tech Stack

| Component | Library / Tool |
|---|---|
| LLM | `langchain-groq` → Groq API (`llama-3.3-70b-versatile`) |
| Graph Orchestration | `langgraph` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) via `langchain-huggingface` |
| Vector Store | `chromadb` + `langchain-chroma` |
| PDF Loading | `pypdf` + `langchain-community` |
| Text Splitting | `langchain-text-splitters` |
| CLI Styling | `rich` |
| Config | `python-dotenv` |
| Language | Python 3.10+ |

---

## 📦 Prerequisites

- **Python 3.10 or higher**
- **A Groq API Key** — get one free at [https://console.groq.com](https://console.groq.com)
- **Git** (optional, for cloning)
- Internet access (first run downloads the embedding model from HuggingFace)

---

## 🚀 Installation

### Step 1: Clone / Navigate to the Project

```bash
# If cloning from git
git clone <your-repo-url>
cd "Customer support rag"

# Or just navigate to the folder
cd "C:\Users\Shashwat\Desktop\clgg\personal project\Customer support rag"
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ **Note**: `sentence-transformers` will download the `all-MiniLM-L6-v2` model (~90MB) on first run. Ensure you have an internet connection.

### Step 4: Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# Windows (PowerShell)
New-Item .env

# Or create manually in any text editor
```

Add the following content to `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> 💡 Get your free Groq API key at [https://console.groq.com/keys](https://console.groq.com/keys)

### Step 5: Add Your Knowledge Base PDF

Make sure the PDF is in the correct location:

```
data/knowledge_base.pdf
```

The file `data/knowledge_base.pdf` already exists in this project. To use your own PDF, replace this file (keep the same filename) or update `PDF_PATH` in `config.py`.

---

## ⚙️ Configuration

All configuration lives in [`config.py`](config.py). Edit these values to tune the system:

| Parameter | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | From `.env` | Your Groq API key |
| `CHROMA_PATH` | `./chroma_db` | Where the vector DB is persisted |
| `PDF_PATH` | `./data/knowledge_base.pdf` | Source PDF path |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace sentence-transformer model |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq LLM to use |
| `RETRIEVAL_K` | `6` | Number of top-K docs to retrieve |
| `CONFIDENCE_THRESHOLD` | `0.5` | Minimum confidence to auto-answer |

---

## ▶️ Running the Project

### Option A: Run the Main App

```bash
python main.py
```

**What happens on first run:**
1. Detects no `chroma_db/` directory → automatically runs ingestion
2. Loads and chunks the PDF → generates embeddings → stores in ChromaDB
3. Launches the interactive CLI chat loop

**What happens on subsequent runs:**
1. Detects existing `chroma_db/` → skips ingestion
2. Loads the vector store from disk
3. Launches the CLI chat loop immediately

### Option B: Re-Ingest the PDF Manually

If you replace `knowledge_base.pdf` and want to reload it:

```bash
# While the app is running, type:
reingest

# Or run ingest directly:
python ingest.py
```

> ⚠️ **Warning**: Re-ingesting will overwrite the existing ChromaDB. Delete `chroma_db/` manually first if you want a clean slate.

---

### CLI Commands

| Command | Description |
|---|---|
| Any question | Query the RAG system |
| `exit` | Quit the application |
| `reingest` | Re-ingest the PDF knowledge base |

---

### Sample Session

```
╭─────────────────────────────────────────────────────────╮
│ RAG Customer Support Assistant                          │
│ Powered by LangGraph + ChromaDB + HITL                  │
╰─────────────────────────────────────────────────────────╯
✓ Knowledge base loaded.

Type 'exit' to quit | 'reingest' to reload PDF

You: What is the refund policy?

→ Retrieving relevant documents...
→ Assessing query and context...
  confidence=0.85, can_answer=True
→ Generating answer from context...

 Route:      ANSWER_NODE
 Confidence: 85%

╭──────────── Assistant ─────────────────────────────────╮
│ TechNova offers a 30-day money-back guarantee for all  │
│ subscription plans. To initiate a refund, contact...   │
╰─────────────────────────────────────────────────────────╯

You: What's the weather today?

→ Retrieving relevant documents...
→ Assessing query and context...
  confidence=0.00, can_answer=False
→ Escalating to human agent...

╭──────────── Human-in-the-Loop ─────────────────────────╮
│ ⚠ ESCALATION TRIGGERED                                 │
│ Reason: Query is off-topic                             │
│ User Query: What's the weather today?                  │
╰─────────────────────────────────────────────────────────╯
HUMAN AGENT: Please type your response below:
>>> 
```

---

## 💾 How It Works — Step by Step

### Phase 1: Ingestion (One-Time Setup)

```
PDF File
   │
   ▼
PyPDFLoader         → loads all pages as Document objects
   │
   ▼
RecursiveCharacterTextSplitter
   │  chunk_size=500, overlap=50
   ▼
N chunks of text
   │
   ▼
HuggingFaceEmbeddings (all-MiniLM-L6-v2)
   │  converts each chunk → 384-dimensional vector
   ▼
ChromaDB (persisted to ./chroma_db)
```

### Phase 2: Query Processing (Every User Message)

```
User Query (string)
   │
   ▼  [retrieve_node]
Embed query → similarity search in ChromaDB → top-6 chunks
   │
   ▼  [assess_node]
Groq LLM evaluates relevance → outputs JSON:
  { can_answer: bool, confidence: float, escalation_reason: str }
   │
   ├── confidence >= 0.5 AND can_answer=true
   │         │
   │         ▼  [answer_node]
   │     Groq LLM generates grounded answer from retrieved context
   │
   └── else
             │
             ▼  [escalate_node]
         Check escalation_db.json for similar past query (Jaccard >= 50%)
             ├── Found: return cached human response
             └── Not found: prompt live human agent → save to DB + log
```

---

## 🧠 Escalation Memory (HITL)

The system has a built-in **memory for escalated queries** so human agents don't need to answer the same question twice.

### How it works:
1. When a query is escalated, the human agent types a response
2. The response is saved to `escalations_db.json` with the query, reason, and timestamp
3. On future similar queries, **Jaccard similarity** is computed between word sets
4. If the similarity ≥ 50%, the cached response is returned automatically (tagged `[From Memory]`)

### `escalations_db.json` format:
```json
[
  {
    "query": "How are you",
    "reason": "",
    "human_response": "I'm good, thanks for asking! How can I help you today?",
    "created_at": "2026-05-09 10:05:16",
    "updated_at": "2026-05-09 10:05:16"
  }
]
```

### `escalations.log` format:
```
[2026-05-09 10:05:16]
Query: How are you
Reason: Off-topic query
Response: I'm good, thanks for asking! How can I help you today?
------------------------------------------------------------
```

---

## 🔧 Troubleshooting

### ❌ `GROQ_API_KEY` not found
**Cause**: `.env` file missing or not in the project root.  
**Fix**: Create `.env` and add `GROQ_API_KEY=your_key_here`.

---

### ❌ `ModuleNotFoundError`
**Cause**: Dependencies not installed or virtual environment not activated.  
**Fix**:
```bash
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

---

### ❌ `No such file or directory: './data/knowledge_base.pdf'`
**Cause**: PDF is missing from the `data/` folder.  
**Fix**: Add your PDF to `data/knowledge_base.pdf` or update `PDF_PATH` in `config.py`.

---

### ❌ ChromaDB errors after updating the PDF
**Cause**: Old vector store is incompatible with new content.  
**Fix**: Delete the `chroma_db/` folder and re-run:
```bash
# PowerShell
Remove-Item -Recurse -Force chroma_db
python main.py
```

---

### ❌ Slow first response
**Cause**: HuggingFace is downloading the `all-MiniLM-L6-v2` model (~90MB).  
**Fix**: Wait — it's a one-time download. Subsequent runs use the cached model.

---

### ❌ Every query gets escalated
**Cause**: Confidence threshold too high, or the PDF doesn't contain relevant content.  
**Fix**: Lower `CONFIDENCE_THRESHOLD` in `config.py` (e.g., `0.3`), or replace the PDF with more relevant content.

---

## 📄 Documentation Files

This project includes detailed design documents:

| File | Description |
|---|---|
| `HLD_RAG_Customer_Support.docx` | High-Level Design — system overview, component interactions |
| `LLD_RAG_Customer_Support.docx` | Low-Level Design — detailed class/function specifications |
| `TechDoc_RAG_Customer_Support.docx` | Technical documentation — deployment, APIs, configuration |

---

## 📌 Notes

- The project uses **Groq's free tier** — rate limits apply. Consider adding retry logic for production use.
- The `escalations_db.json` uses simple Jaccard similarity for memory lookup — for production, consider using semantic similarity instead.
- ChromaDB is persisted locally; no cloud service is required for the vector store.
- The LLM is instructed never to hallucinate — if context is insufficient, it directs users to `support@technova.io`.