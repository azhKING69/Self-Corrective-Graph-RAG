# Indian Construction Standards — Adaptive RAG System

## Project Overview

We are building a **production-grade, domain-specific RAG system** for Indian Construction Standards (IS Codes). This is an **Agentic AI system** that combines six advanced techniques into a single unified pipeline:

| Component | Purpose |
|-----------|---------|
| **Router Agent** | Intelligently routes queries to the correct domain-specific knowledge base |
| **Hybrid Search** | BM25 (keyword) + Dense Vector search + Reranking |
| **Knowledge Graph (GraphRAG)** | Captures cross-references between clauses, tables, codes, and formulas |
| **CRAG (Corrective RAG)** | Evaluates retrieval quality and corrects bad retrievals |
| **Self-RAG (Self-Reflective RAG)** | Reflects on its own generated answers and revises if unsupported |
| **Web Search Fallback** | As a last resort, searches the web before saying "I don't know" |

The system handles questions like:

> *"According to IS 456, what is the minimum lap length for a 16mm tension bar in M25 concrete with clear cover of 40mm?"*

and returns the **exact clause, referenced tables, cross-code citations** — or gracefully admits it doesn't have the answer.

---

## Why This Project Stands Out

| Generic "Chat with PDF" | This Project |
|--------------------------|--------------|
| Upload one PDF, ask questions | 5,000+ pages of engineering standards, permanently indexed |
| Single vector search | Hybrid search (BM25 + Vector) + Reranker |
| No relationship awareness | Knowledge Graph captures clause→table→formula→cross-code references |
| No retrieval evaluation | CRAG: evaluates and corrects bad retrieval |
| No answer verification | Self-RAG: reflects on whether the answer is supported |
| Fails silently (hallucination) | Graceful degradation: retry → rewrite → web search → "no answer found" |
| One database | Multi-domain routing via Agent (Concrete, Steel, Loads, etc.) |
| No evaluation metrics | RAGAS evaluation with precision, recall, faithfulness scores |

---

## Decisions Made

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **LLM** | Qwen 2.5 (7B) via Ollama | Best open-source model for structured output, tool calling, and technical reasoning at 7B size |
| **Vector DB** | Qdrant (Docker) | Native hybrid search, excellent metadata filtering, free |
| **Knowledge Graph** | Neo4j Community Edition (Docker) | Industry standard graph DB, free, great Python SDK |
| **Embeddings** | BGE-m3 (HuggingFace) | Free, supports both dense + sparse vectors natively |
| **Reranker** | BGE-Reranker-v2-m3 (HuggingFace) | Free, high quality |
| **Web Search** | DuckDuckGo Search | Free, no API key needed |
| **Orchestration** | LangGraph | Best framework for agentic CRAG/Self-RAG workflows |
| **Retrieval** | LlamaIndex | Best framework for document ingestion, indexing, and retrieval |
| **Frontend** | Streamlit | Fast prototyping, professional-looking UI |
| **Evaluation** | RAGAS | Industry standard RAG evaluation framework |
| **Deployment** | Local (for now) | Demo via screen recording for portfolio |
| **Cost** | **\$0** | Entire stack is free and open-source |

---

## System Architecture

### High-Level Flow

```
User Question
      │
      ▼
┌─────────────────┐
│  Router Agent    │  ← Decides WHICH domain DB(s) to search
│  (Qwen 2.5)     │
└────────┬────────┘
         │
         ├─────────────────────────────┐
         ▼                             ▼
┌──────────────────┐          ┌──────────────────┐
│   Concrete DB    │          │    Steel DB      │
│ filter: concrete │          │ filter: steel    │
└────────┬─────────┘          └────────┬─────────┘
         │                             │
         └──────────┬──────────────────┘
                    ▼
         ┌─────────────────────┐
         │   Hybrid Search     │  ← BM25 + Dense Vector Search
         │   + Reranker        │  ← Cross-encoder reranks results
         └─────────┬───────────┘
                   ▼
         ┌─────────────────────┐
         │  Graph Traversal    │  ← Neo4j: find referenced clauses,
         │  (Neo4j)            │     tables, formulas, cross-code refs
         └─────────┬───────────┘
                   ▼
         ┌─────────────────────┐
         │  Merged Context     │  ← Vector results + Graph results
         └─────────┬───────────┘
                   ▼
         ┌─────────────────────┐
         │  is_relevant?       │  ← CRAG: Are these chunks relevant?
         └─────────┬───────────┘
                   │
             ┌─────┴─────┐
             ▼           ▼
          Relevant    Irrelevant
             │           │
             ▼           ▼
      ┌────────────┐  ┌──────────────┐
      │  Generate  │  │  Rewrite     │ ← Loop back (max 5 retries)
      │  Answer    │  │  Question    │
      └─────┬──────┘  └──────────────┘
            ▼
      ┌────────────┐
      │is_supported│  ← Self-RAG: Is answer grounded in evidence?
      └─────┬──────┘
            │
       ┌────┴────┐
       ▼         ▼
    Supported  Not Supported
       │         │
       ▼         ▼
  ┌────────┐  ┌──────────────┐
  │is_use  │  │Revise Answer │
  │ful?    │  └──────────────┘
  └───┬────┘
      │
    ┌─┴──┐
    ▼    ▼
   Yes   No
    │    │
    ▼    ▼
  END  ┌──────────────┐
       │no_answer_found│
       └───────┬──────┘
               ▼
       ┌───────────────┐
       │  Web Search   │  ← Ultimate fallback (DuckDuckGo)
       └───────┬───────┘
               ▼
       ┌───────────────┐
       │ Generate Final│
       └───────┬───────┘
               ▼
             __end__
```

### Max Retries

The rewrite → retrieve → evaluate loop has a hard cap of **5 retries** to prevent infinite loops. After exhausting retries, the system routes to `no_answer_found` → `web_search`.

---

## Component 1: Document Ingestion Pipeline

**Framework:** LlamaIndex
**Purpose:** Parse IS Code PDFs, extract text and tables, chunk intelligently, and store in both Qdrant and Neo4j.

### PDF Parsing

| Tool | Purpose | When to use |
|------|---------|-------------|
| **LlamaParse** (free tier: 1000 pages/day) | Best for complex engineering PDFs with tables and multi-column layouts | Primary parser |
| **PyMuPDF (`fitz`)** | Fast, lightweight PDF text extraction | Fallback if LlamaParse quota is exceeded |
| **Unstructured.io** | Good at extracting tables as HTML/markdown | Fallback for table-heavy sections |

### Chunking Strategy

We do **NOT** use naive fixed-size chunking. Instead:

#### Strategy 1: Clause-Level Chunking
Each IS Code clause becomes its own chunk:

```
Chunk 1: "26.2.1 — Development Length of Bars in Tension
          The development length Ld is given by Ld = φσs / 4τbd
          where φ is the nominal diameter..."

Chunk 2: "26.2.2 — Development Length of Bars in Compression
          The development length in compression shall be..."
```

#### Strategy 2: Table Extraction
Tables are extracted separately and stored with a text summary:

```
Chunk: "Table 65 — Development Length for Fully Stressed Bars
        | Bar Dia | M20  | M25  | M30  | M35  |
        | 8mm     | 360  | 294  | 261  | 240  |
        | 10mm    | 450  | 368  | 326  | 300  |
        ...
        Summary: This table provides development lengths in mm
        for various bar diameters and concrete grades."
```

#### Strategy 3: Formula Extraction
Formulas are identified and stored with their equation number:

```
Chunk: "Equation 4.1 — Moment of Resistance
        Mu = 0.36 × fck × b × xu × (d - 0.42xu)
        where fck = characteristic compressive strength,
        b = breadth, xu = depth of neutral axis, d = effective depth"
```

### Metadata Schema

Every chunk carries rich metadata:

```json
{
  "source_code": "IS 456",
  "full_title": "Plain and Reinforced Concrete — Code of Practice",
  "edition_year": 2000,
  "domain": "concrete",
  "section_number": "26",
  "section_title": "Requirements Governing Reinforcement and Detailing",
  "clause": "26.2.1",
  "clause_title": "Development Length of Bars in Tension",
  "content_type": "text",
  "page_number": 42,
  "references": ["Table 65", "Clause 26.2.2", "IS 1786"],
  "chunk_id": "IS456_26.2.1_001"
}
```

This metadata powers:
- **Router Agent**: Filtering by `domain`
- **Metadata filtering**: Filtering by `clause`, `section`, `edition_year`
- **Graph construction**: The `references` field is used to build edges in Neo4j
- **Citations**: Showing the user the exact source

---

## Component 2: Vector Database — Qdrant

**Why Qdrant:**
- Native **hybrid search** (sparse + dense vectors in one query)
- Powerful **metadata filtering** (essential for multi-domain routing)
- Open-source, runs locally via Docker
- Clean Python SDK (`qdrant-client`)

### Setup

```bash
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

### Collection Structure

One physical collection with metadata-based logical separation:

```
Qdrant Instance (localhost:6333)
  └── Collection: "is_codes"
        │
        ├── Points where domain="concrete"
        │     ├── IS 456:2000
        │     └── IS 1343:2012
        │
        ├── Points where domain="steel"
        │     ├── IS 800:2007
        │     └── IS 816:1969
        │
        ├── Points where domain="loads"
        │     ├── IS 875 Part 1–5
        │     └── IS 1893:2016
        │
        └── Points where domain="foundation"
              ├── IS 1904:1986
              └── IS 6403:1981
```

Each point (vector) stores:
- **Dense vector** (768 or 1024 dims): From BGE-m3 embedding model
- **Sparse vector**: From BGE-m3 sparse output (BM25-like keyword matching)
- **Payload**: The full metadata schema above

### Why One Collection Instead of Multiple

- Easier to manage and back up
- Cross-domain queries work naturally (just remove the domain filter)
- Qdrant's filtered search is extremely fast — no performance penalty
- The Router Agent's tools simply apply different metadata filters

---

## Component 3: Knowledge Graph — Neo4j

**This is the game-changing component** that separates this project from every other RAG demo.

### Why a Knowledge Graph?

IS Codes are deeply **relational**. A single clause can reference:
- Other clauses in the same code
- Tables within the same code
- Formulas and equations
- Entirely different IS codes
- Specific terms and definitions

**Example from IS 456:**

> *"Clause 26.2.1: The development length Ld shall not be less than the values given in Table 65. For seismic design provisions, refer IS 1893 (Part 1). The permissible stresses in reinforcement shall be as given in Table 22 of this standard."*

A vector search for "development length" might return Clause 26.2.1, but it would **miss** Table 65, Table 22, and the IS 1893 reference entirely.

The Knowledge Graph automatically pulls in everything connected.

### Setup

```bash
docker run -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j:community
```

Access the browser UI at `http://localhost:7474`.

### Graph Schema — Node Types

```
┌─────────────────────────────────────────────────────────────┐
│                     NODE TYPES                              │
├─────────────┬───────────────────────────────────────────────┤
│ Node Label  │ Properties                                    │
├─────────────┼───────────────────────────────────────────────┤
│ Code        │ name: "IS 456"                                │
│             │ full_title: "Plain and Reinforced Concrete"    │
│             │ year: 2000                                     │
│             │ domain: "concrete"                             │
│             │ status: "current" | "superseded"               │
├─────────────┼───────────────────────────────────────────────┤
│ Section     │ number: "26"                                   │
│             │ title: "Requirements Governing Reinforcement"  │
│             │ code: "IS 456"                                 │
├─────────────┼───────────────────────────────────────────────┤
│ Clause      │ number: "26.2.1"                               │
│             │ title: "Development Length of Bars in Tension"  │
│             │ text: "The development length Ld is given..."  │
│             │ code: "IS 456"                                 │
│             │ page: 42                                       │
│             │ chunk_id: "IS456_26.2.1_001"                   │
├─────────────┼───────────────────────────────────────────────┤
│ Table       │ number: "65"                                   │
│             │ title: "Development Length for Bars"            │
│             │ content: "| Bar Dia | M20 | M25 |..."         │
│             │ code: "IS 456"                                 │
│             │ page: 43                                       │
│             │ chunk_id: "IS456_T65_001"                      │
├─────────────┼───────────────────────────────────────────────┤
│ Formula     │ equation_number: "4.1"                         │
│             │ expression: "Mu = 0.36 × fck × b × xu..."     │
│             │ description: "Moment of Resistance"            │
│             │ code: "IS 456"                                 │
│             │ chunk_id: "IS456_EQ4.1_001"                    │
├─────────────┼───────────────────────────────────────────────┤
│ Term        │ name: "Development Length"                      │
│             │ definition: "The length of bar required to..."│
│             │ code: "IS 456"                                 │
│             │ clause: "3.8"                                  │
└─────────────┴───────────────────────────────────────────────┘
```

### Graph Schema — Edge Types (Relationships)

```
┌──────────────────────────────────────────────────────────────┐
│                     EDGE TYPES                               │
├───────────────────┬──────────────────────────────────────────┤
│ Relationship      │ Meaning                                  │
├───────────────────┼──────────────────────────────────────────┤
│ CONTAINS          │ Code → Section → Clause (hierarchy)      │
│                   │ Example: IS_456 -CONTAINS→ Section_26    │
│                   │          Section_26 -CONTAINS→ Cl_26.2.1 │
├───────────────────┼──────────────────────────────────────────┤
│ REFERENCES_CLAUSE │ Clause → Clause (within same code)       │
│                   │ Example: Cl_26.2.1 -REFERENCES→ Cl_26.1 │
├───────────────────┼──────────────────────────────────────────┤
│ REFERENCES_CODE   │ Clause → Code (cross-code reference)     │
│                   │ Example: Cl_6.3 -REFERENCES→ IS_1893     │
├───────────────────┼──────────────────────────────────────────┤
│ USES_TABLE        │ Clause → Table                           │
│                   │ Example: Cl_26.2.1 -USES_TABLE→ Table_65 │
├───────────────────┼──────────────────────────────────────────┤
│ USES_FORMULA      │ Clause → Formula                         │
│                   │ Example: Cl_38.1 -USES_FORMULA→ Eq_4.1   │
├───────────────────┼──────────────────────────────────────────┤
│ DEFINES           │ Clause → Term                            │
│                   │ Example: Cl_3.8 -DEFINES→ "Dev Length"   │
├───────────────────┼──────────────────────────────────────────┤
│ SUPERSEDES        │ Code → Code (version history)            │
│                   │ Example: IS_456_2000 -SUPERSEDES→        │
│                   │          IS_456_1978                      │
├───────────────────┼──────────────────────────────────────────┤
│ BELONGS_TO        │ Table/Formula → Code                     │
│                   │ Example: Table_65 -BELONGS_TO→ IS_456    │
└───────────────────┴──────────────────────────────────────────┘
```

### How the Graph Is Built

We use a combination of:

1. **Rule-based extraction** (regex patterns):
   - References like "Table 65", "Clause 26.2.1", "IS 1893" can be detected with regex
   - Pattern: `(Table|Clause|IS)\s*\d+[\.\d]*`

2. **LLM-assisted extraction** (for complex references):
   - For sentences like *"as specified in the relevant code for seismic design"*
   - We prompt Qwen 2.5 to identify implicit references

3. **Manual curation** (for critical relationships):
   - Verify and fix the most important cross-code references manually
   - This becomes part of the golden evaluation dataset

### Example Graph Traversal

**User query:** *"What is the development length for 16mm bar in M25 concrete?"*

**Step 1 — Vector Search (Qdrant):**
Returns → Clause 26.2.1 (Development Length of Bars in Tension)

**Step 2 — Graph Traversal (Neo4j):**

```cypher
// Starting from Clause 26.2.1, find all connected nodes within 2 hops
MATCH (c:Clause {number: "26.2.1", code: "IS 456"})
OPTIONAL MATCH (c)-[:USES_TABLE]->(t:Table)
OPTIONAL MATCH (c)-[:USES_FORMULA]->(f:Formula)
OPTIONAL MATCH (c)-[:REFERENCES_CLAUSE]->(rc:Clause)
OPTIONAL MATCH (c)-[:REFERENCES_CODE]->(code:Code)
RETURN c, t, f, rc, code
```

**Result:**
```
Clause 26.2.1  ──USES_TABLE──►  Table 65 (Development Length Values)
Clause 26.2.1  ──USES_FORMULA──►  Eq: Ld = φσs / 4τbd
Clause 26.2.1  ──REFERENCES_CLAUSE──►  Clause 26.2.2 (Compression Bars)
Clause 26.2.1  ──REFERENCES_CODE──►  IS 1786 (Steel Specifications)
```

**Step 3 — Merged Context:**
The LLM receives:
- The text of Clause 26.2.1 (from Qdrant)
- The full Table 65 with all development length values (from Neo4j)
- The formula for Ld (from Neo4j)
- Related clause on compression bars for completeness (from Neo4j)

**Without the graph**, the LLM would only get Clause 26.2.1 text and might not have Table 65 — so it would hallucinate the actual values.

---

## Component 4: Embedding Model — BGE-m3

**Why BGE-m3:**
- Produces **both dense AND sparse vectors** in a single forward pass
- Excellent for technical/engineering text
- Free and open-source (HuggingFace)
- Supports 8192 token input (enough for large clauses)

```python
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

output = model.encode(["Clause 26.2.1: Development length..."])

dense_vector = output["dense_vecs"]    # For semantic search
sparse_vector = output["lexical_weights"]  # For keyword/BM25 search
```

Both vectors are stored in Qdrant for hybrid search.

---

## Component 5: Hybrid Search + Reranking

### Step 1: Hybrid Search

```
User Query
    │
    ├──► Sparse Search (BM25-like)  → Top 20 results
    │       Excellent for: "IS 456 clause 26.5.2.1"
    │       Catches exact clause numbers, code names, specific terms
    │
    ├──► Dense Search (Semantic)    → Top 20 results
    │       Excellent for: "how to calculate reinforcement for columns"
    │       Catches meaning even if exact words don't match
    │
    └──► Reciprocal Rank Fusion (RRF) → Merged Top 20
            Combines both result sets using rank-based scoring
```

### Step 2: Reranking

```
Merged Top 20
    │
    ▼
BGE-Reranker-v2-m3 (Cross-Encoder)
    │
    ▼
Reranked Top 5 chunks
```

The reranker reads the query AND each chunk together and produces a relevance score. It is much more accurate than embedding similarity alone, but slower — which is why we only apply it to the top 20, not the entire database.

---

## Component 6: Router Agent

**Framework:** LangGraph
**LLM:** Qwen 2.5 (7B) via Ollama

The Router Agent receives the user's query and decides which domain(s) to search.

### Tools Provided to the Agent

```python
@tool
def search_concrete(query: str) -> list:
    """Search Indian concrete standards (IS 456, IS 1343).
    Use for questions about concrete design, reinforcement,
    mix design, durability, formwork, curing."""
    return search_qdrant(query, domain_filter="concrete")

@tool
def search_steel(query: str) -> list:
    """Search Indian steel construction standards (IS 800, IS 816).
    Use for questions about steel member design, connections,
    welding, bolting, fatigue, fire resistance."""
    return search_qdrant(query, domain_filter="steel")

@tool
def search_loads(query: str) -> list:
    """Search Indian loading standards (IS 875, IS 1893).
    Use for questions about dead loads, live loads, wind loads,
    seismic loads, load combinations."""
    return search_qdrant(query, domain_filter="loads")

@tool
def search_foundation(query: str) -> list:
    """Search Indian foundation standards (IS 1904, IS 6403).
    Use for questions about foundation design, bearing capacity,
    settlement, raft foundations."""
    return search_qdrant(query, domain_filter="foundation")
```

### Routing Examples

| User Query | Agent Decision | Tools Called |
|-----------|---------------|-------------|
| "Minimum cover for concrete beams?" | Concrete only | `search_concrete` |
| "Yield strength of Fe 500 steel?" | Steel only | `search_steel` |
| "Compare load factors for concrete vs steel" | Both | `search_concrete` + `search_steel` |
| "Seismic zone factors for Zone IV?" | Loads/Earthquake | `search_loads` |
| "Foundation design for seismic Zone V?" | Both | `search_foundation` + `search_loads` |

For cross-domain queries, the LLM issues **parallel tool calls** — both searches execute simultaneously.

---

## Component 7: CRAG + Self-RAG Workflow

**Framework:** LangGraph StateGraph
**LLM:** Qwen 2.5 (7B) via Ollama

### Graph State Definition

```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class GraphState(TypedDict):
    question: str                          # Original user question
    rewritten_question: str                # Rewritten query (after failed retrieval)
    domain: str                            # Detected domain(s)
    retrieved_documents: list[dict]        # Chunks from Qdrant
    graph_documents: list[dict]            # Related nodes from Neo4j
    merged_context: list[dict]             # Combined: retrieved + graph docs
    generation: str                        # Generated answer
    sources: list[dict]                    # Citation metadata
    retry_count: int                       # Current retry count
    max_retries: int                       # Hard cap (default: 5)
    relevance_score: str                   # "relevant" | "irrelevant"
    support_score: str                     # "supported" | "not_supported"
    usefulness_score: str                  # "useful" | "not_useful"
    search_type: str                       # "local" | "web"
    messages: Annotated[list, add_messages]  # For agent chat history
```

### Node Implementations

#### Node: `decide_retrieval`
```
Prompt: "Given this question, do you need to search the construction
         standards database, or can you answer from general knowledge?
         If the question is about IS codes, specific clauses, structural
         design, or Indian construction standards, you MUST search.
         Output: 'retrieve' or 'direct'"
```

#### Node: `route_query`
The Router Agent with domain-specific tools (described in Component 6).

#### Node: `retrieve`
1. Execute hybrid search (BM25 + Dense) on Qdrant with domain filter
2. Rerank results with BGE-Reranker
3. Take top 5 chunks
4. For each chunk, query Neo4j for related nodes (tables, formulas, cross-references)
5. Merge vector results + graph results into `merged_context`

#### Node: `is_relevant` (CRAG Evaluator)
```
Prompt: "You are a retrieval evaluator for Indian construction standards.
         Given the user's question and the retrieved document chunks,
         determine if the chunks contain information relevant to
         answering the question.

         Question: {question}
         Retrieved chunks: {merged_context}

         Output ONLY one word: 'relevant' or 'irrelevant'"
```

#### Node: `generate_from_context`
```
Prompt: "You are an expert Indian construction standards assistant.
         Answer the question using ONLY the provided context.
         Always cite the specific IS code, clause number, and table number.
         If the context doesn't contain enough information, say so.
         Do NOT make up any values or specifications.

         Context: {merged_context}
         Question: {question}

         Answer:"
```

#### Node: `is_supported` (Self-RAG Evaluator)
```
Prompt: "You are a fact-checking evaluator.
         Given the answer and the source documents, determine if
         every claim in the answer is directly supported by the
         source documents. Pay special attention to numerical values,
         clause references, and engineering specifications.

         Answer: {generation}
         Source documents: {merged_context}

         Output ONLY one word: 'supported' or 'not_supported'"
```

#### Node: `is_useful` (Self-RAG Evaluator)
```
Prompt: "You are a usefulness evaluator.
         Does the following answer actually address the user's
         original question? Is it complete and actionable?

         Original question: {question}
         Answer: {generation}

         Output ONLY one word: 'useful' or 'not_useful'"
```

#### Node: `rewrite_question`
```
Prompt: "The previous search did not return relevant results.
         Rewrite the following question to be more specific and
         better suited for searching Indian construction standards.
         Include specific IS code numbers, clause numbers, or
         technical terms if possible.

         Original question: {question}
         Rewritten question:"
```

#### Node: `web_search`
```python
from duckduckgo_search import DDGS

def web_search(state: GraphState) -> GraphState:
    query = state["rewritten_question"] or state["question"]
    results = DDGS().text(query + " Indian Standard code", max_results=5)
    state["retrieved_documents"] = format_web_results(results)
    state["search_type"] = "web"
    return state
```

#### Node: `no_answer_found`
Control node that routes to `web_search` as the ultimate fallback.

### Edge Routing Logic

```python
def route_after_relevance(state: GraphState) -> str:
    if state["relevance_score"] == "relevant":
        return "generate_from_context"
    elif state["retry_count"] < state["max_retries"]:
        return "rewrite_question"
    else:
        return "no_answer_found"

def route_after_support(state: GraphState) -> str:
    if state["support_score"] == "supported":
        return "is_useful"
    else:
        return "revise_answer"

def route_after_usefulness(state: GraphState) -> str:
    if state["usefulness_score"] == "useful":
        return "__end__"
    elif state["retry_count"] < state["max_retries"]:
        return "rewrite_question"
    else:
        return "no_answer_found"
```

---

## Component 8: LLM — Qwen 2.5 (7B) via Ollama

### Setup

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull Qwen 2.5 7B
ollama pull qwen2.5:7b
```

### Usage in the Pipeline

Different nodes can use different model configurations:

| Node | Model | Temperature | Why |
|------|-------|-------------|-----|
| Router Agent | `qwen2.5:7b` | 0.0 | Deterministic tool selection |
| `is_relevant` evaluator | `qwen2.5:7b` | 0.0 | Binary classification — needs consistency |
| `is_supported` evaluator | `qwen2.5:7b` | 0.0 | Binary classification — needs consistency |
| `is_useful` evaluator | `qwen2.5:7b` | 0.0 | Binary classification — needs consistency |
| `generate_from_context` | `qwen2.5:7b` | 0.3 | Needs slight creativity for natural answers |
| `rewrite_question` | `qwen2.5:7b` | 0.5 | Needs more creativity for alternative phrasings |

### Optional: Dual-Model Strategy

If your Mac has sufficient RAM (16GB+), you can run two models:
- **Qwen 2.5 (7B)**: For evaluators and routing (fast, efficient)
- **Qwen 2.5 (14B)** or **Llama 3 (8B)**: For generation (higher quality answers)

---

## Component 9: Frontend — Streamlit

### UI Layout

```
┌─────────────────────────────────────────────────────┐
│  🏗️ Indian Construction Standards Assistant          │
│                                                      │
│  ┌─────────────────────────────────────────────────┐ │
│  │  Chat History                                    │ │
│  │                                                  │ │
│  │  User: What is the minimum lap length for        │ │
│  │  16mm bars in tension in M25 concrete?            │ │
│  │                                                  │ │
│  │  Assistant: According to IS 456:2000,            │ │
│  │  Clause 26.2.1 and Table 65, the development     │ │
│  │  length for a 16mm bar in M25 concrete is...     │ │
│  │                                                  │ │
│  │  📎 Sources:                                      │ │
│  │  ├── IS 456:2000, Clause 26.2.1, Page 42         │ │
│  │  ├── IS 456:2000, Table 65, Page 43              │ │
│  │  └── IS 456:2000, Equation Ld = φσs/4τbd         │ │
│  │                                                  │ │
│  │  🔍 Search Path: Router → Concrete DB →           │ │
│  │     Hybrid Search → Graph Traversal →             │ │
│  │     Relevant ✅ → Supported ✅ → Useful ✅         │ │
│  │                                                  │ │
│  └─────────────────────────────────────────────────┘ │
│                                                      │
│  ┌───────────────────────────────────┐ ┌──────────┐  │
│  │ Ask a question...                 │ │  Send    │  │
│  └───────────────────────────────────┘ └──────────┘  │
│                                                      │
│  Sidebar:                                            │
│  ├── Domain Filter (optional)                        │
│  ├── Max Retries slider (1-10)                       │
│  ├── Show Graph Trace toggle                         │
│  └── Confidence: 🟢 Local DB / 🟡 Web Search         │
└─────────────────────────────────────────────────────┘
```

### Key Features
- **Streaming responses** (token-by-token output)
- **Source citations panel** (IS Code, clause, page, linked text)
- **Graph trace visualization** (shows which path the agent took)
- **Domain indicator** (shows which DB was searched)
- **Confidence indicator** (green if from local DB, yellow if from web)

---

## Component 10: Evaluation — RAGAS

### Metrics

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Faithfulness** | Does the answer contain ONLY info from retrieved context? | > 0.90 |
| **Answer Relevancy** | Does the answer actually address the question? | > 0.85 |
| **Context Precision** | Were the correct clauses retrieved? | > 0.85 |
| **Context Recall** | Were ALL necessary clauses retrieved? | > 0.80 |

### Golden Evaluation Dataset

We will create 50–100 hand-curated Q&A pairs:

```json
[
  {
    "question": "What is the minimum lap length for 16mm bars in tension in M25 concrete?",
    "ground_truth": "The development length for 16mm bars in M25 concrete is 752mm as per Table 65, IS 456:2000. The lap length shall be Ld or 30φ, whichever is greater (Clause 26.2.5.1).",
    "expected_sources": ["IS 456:2000, Clause 26.2.1", "IS 456:2000, Table 65", "IS 456:2000, Clause 26.2.5.1"],
    "domain": "concrete"
  },
  {
    "question": "What is the maximum slenderness ratio for a steel compression member?",
    "ground_truth": "The maximum effective slenderness ratio for a compression member shall be 180 as per Clause 3.8.1, Table 3, IS 800:2007.",
    "expected_sources": ["IS 800:2007, Clause 3.8.1", "IS 800:2007, Table 3"],
    "domain": "steel"
  }
]
```

### Evaluation Script

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

result = evaluate(
    dataset=golden_dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
)

# Output: {"faithfulness": 0.92, "answer_relevancy": 0.88, ...}
```

---

## IS Codes to Collect

### 🔴 Phase 1 — Start Here (Required)

| Code | Title | Domain | ~Pages |
|------|-------|--------|--------|
| **IS 456:2000** | Plain and Reinforced Concrete — Code of Practice | Concrete | ~114 |
| **IS 800:2007** | General Construction in Steel — Code of Practice | Steel | ~220 |

### 🟡 Phase 2 — Add Next (Recommended)

| Code | Title | Domain | ~Pages |
|------|-------|--------|--------|
| **IS 875 Part 1:1987** | Dead Loads — Unit Weights of Materials | Loads | ~30 |
| **IS 875 Part 2:1987** | Imposed Loads | Loads | ~20 |
| **IS 875 Part 3:2015** | Wind Loads | Loads | ~56 |
| **IS 875 Part 5:1987** | Special Loads and Load Combinations | Loads | ~14 |
| **IS 1893 Part 1:2016** | Earthquake Resistant Design — General Provisions | Earthquake | ~44 |

### 🟢 Phase 3 — Expand (Impressive for Portfolio)

| Code | Title | Domain | ~Pages |
|------|-------|--------|--------|
| **IS 1343:2012** | Prestressed Concrete | Concrete | ~60 |
| **IS 13920:2016** | Ductile Detailing of RC Structures for Earthquake | Earthquake | ~26 |
| **IS 816:1969** | Metal Arc Welding for General Construction | Steel | ~38 |
| **IS 2062:2011** | Hot Rolled Steel — Specification | Steel | ~16 |
| **IS 1904:1986** | Design and Construction of Foundations in Soils | Foundation | ~24 |
| **IS 6403:1981** | Bearing Capacity of Shallow Foundations | Foundation | ~16 |
| **SP 16:1980** | Design Aids for Reinforced Concrete (to IS 456) | Concrete | ~255 |
| **SP 34:1987** | Handbook on Concrete Reinforcement and Detailing | Concrete | ~200 |

**Total (all phases): ~1,133 pages across 16 documents**

---

## Project Directory Structure

```
indian-construction-rag/
├── README.md
├── pyproject.toml                    # Dependencies (Poetry)
├── .env                              # API keys (if any), Ollama config
├── docker-compose.yml                # Qdrant + Neo4j containers
│
├── data/
│   ├── raw/                          # Original IS Code PDFs
│   │   ├── IS_456_2000.pdf
│   │   ├── IS_800_2007.pdf
│   │   └── ...
│   ├── parsed/                       # Parsed text output
│   └── golden_eval/                  # Evaluation Q&A pairs
│       └── golden_dataset.json
│
├── src/
│   ├── __init__.py
│   │
│   ├── ingestion/                    # Phase 1: Data Ingestion
│   │   ├── __init__.py
│   │   ├── pdf_parser.py             # PDF → text + tables
│   │   ├── chunker.py                # Clause-level chunking
│   │   ├── metadata_extractor.py     # Extract metadata per chunk
│   │   └── reference_extractor.py    # Extract cross-references for graph
│   │
│   ├── indexing/                     # Phase 2: Store in DBs
│   │   ├── __init__.py
│   │   ├── qdrant_indexer.py         # Embed and store in Qdrant
│   │   ├── neo4j_indexer.py          # Build knowledge graph in Neo4j
│   │   └── embeddings.py             # BGE-m3 embedding wrapper
│   │
│   ├── retrieval/                    # Phase 3: Search
│   │   ├── __init__.py
│   │   ├── hybrid_search.py          # BM25 + Dense search on Qdrant
│   │   ├── reranker.py               # BGE-Reranker wrapper
│   │   ├── graph_retriever.py        # Neo4j graph traversal
│   │   └── retriever_tools.py        # LangGraph-compatible tools
│   │
│   ├── agents/                       # Phase 4: Agentic Workflow
│   │   ├── __init__.py
│   │   ├── router_agent.py           # Router Agent (domain selection)
│   │   ├── evaluators.py             # CRAG + Self-RAG evaluator prompts
│   │   ├── generator.py              # Answer generation prompts
│   │   ├── graph_workflow.py         # Main LangGraph StateGraph
│   │   └── state.py                  # GraphState TypedDict
│   │
│   ├── web_search/                   # Phase 5: Web Fallback
│   │   ├── __init__.py
│   │   └── duckduckgo_search.py      # DuckDuckGo search wrapper
│   │
│   └── evaluation/                   # Phase 6: RAGAS
│       ├── __init__.py
│       ├── evaluate.py               # Run RAGAS evaluation
│       └── report_generator.py       # Generate metrics report
│
├── app/
│   └── streamlit_app.py              # Streamlit frontend
│
├── scripts/
│   ├── ingest_pdfs.py                # Script to run full ingestion
│   ├── build_graph.py                # Script to build Neo4j graph
│   └── run_evaluation.py             # Script to run RAGAS eval
│
├── notebooks/
│   ├── 01_pdf_parsing_experiments.ipynb
│   ├── 02_chunking_experiments.ipynb
│   ├── 03_retrieval_experiments.ipynb
│   └── 04_graph_exploration.ipynb
│
└── tests/
    ├── test_chunker.py
    ├── test_retrieval.py
    ├── test_graph.py
    └── test_workflow.py
```

---

## Development Phases (Updated)

### Phase 1: Project Setup & Data Ingestion (Week 1)
- [ ] Set up project structure, virtual environment, dependencies
- [ ] Set up Docker Compose (Qdrant + Neo4j)
- [ ] Install Ollama + pull Qwen 2.5
- [ ] Write PDF parsing pipeline
- [ ] Implement clause-level chunking with metadata extraction
- [ ] Parse IS 456 and IS 800

### Phase 2: Indexing & Storage (Week 1–2)
- [ ] Embed chunks with BGE-m3 (dense + sparse)
- [ ] Store in Qdrant with metadata
- [ ] Extract cross-references from parsed text
- [ ] Build Knowledge Graph in Neo4j
- [ ] Verify with basic Cypher queries in Neo4j browser

### Phase 3: Hybrid Retrieval + Graph Traversal (Week 2)
- [ ] Implement BM25 + Dense hybrid search on Qdrant
- [ ] Add BGE-Reranker
- [ ] Implement graph traversal (given a chunk, find related nodes)
- [ ] Merge vector results + graph results
- [ ] Create domain-specific retriever tools
- [ ] Test retrieval accuracy on sample queries

### Phase 4: Router Agent (Week 2–3)
- [ ] Build Router Agent with LangGraph
- [ ] Define tools for each domain
- [ ] Test single-domain and cross-domain routing
- [ ] Test parallel tool calling

### Phase 5: CRAG + Self-RAG Workflow (Week 3)
- [ ] Build full LangGraph StateGraph
- [ ] Implement `is_relevant` evaluator (CRAG)
- [ ] Implement `generate_from_context` with citation prompts
- [ ] Implement `is_supported` evaluator (Self-RAG)
- [ ] Implement `is_useful` evaluator (Self-RAG)
- [ ] Implement `rewrite_question` with retry counter
- [ ] Implement `revise_answer` loop
- [ ] Add `web_search` fallback (DuckDuckGo)
- [ ] Add `no_answer_found` → `web_search` → `generate_final` path
- [ ] Test full workflow end-to-end

### Phase 6: Frontend & UI (Week 4)
- [ ] Build Streamlit chat interface
- [ ] Add streaming responses
- [ ] Add citation panel
- [ ] Add graph trace visualization
- [ ] Add domain routing indicator
- [ ] Add confidence indicator (local vs web)

### Phase 7: Evaluation & Portfolio Polish (Week 4)
- [ ] Create golden evaluation dataset (50–100 Q&A pairs)
- [ ] Run RAGAS evaluation
- [ ] Generate metrics report
- [ ] Write comprehensive README with architecture diagrams
- [ ] Record demo video
- [ ] Prepare for portfolio presentation

---

## Complete Tech Stack (Final)

| Layer | Technology | Cost |
|-------|-----------|------|
| **PDF Parsing** | LlamaParse (free tier) / PyMuPDF | Free |
| **Chunking** | Custom clause-based chunker + LlamaIndex | Free |
| **Embeddings** | BGE-m3 (HuggingFace) | Free |
| **Reranker** | BGE-Reranker-v2-m3 (HuggingFace) | Free |
| **Vector Database** | Qdrant (Docker) | Free |
| **Knowledge Graph** | Neo4j Community Edition (Docker) | Free |
| **Hybrid Search** | Qdrant native (sparse + dense) | Free |
| **Graph Traversal** | Neo4j + Cypher queries | Free |
| **Agent Orchestration** | LangGraph | Free |
| **Retrieval Integration** | LlamaIndex | Free |
| **LLM** | Qwen 2.5 (7B) via Ollama | Free |
| **Web Search** | DuckDuckGo Search | Free |
| **Frontend** | Streamlit | Free |
| **Evaluation** | RAGAS | Free |
| **Containers** | Docker + Docker Compose | Free |
| **Language** | Python 3.11+ | Free |
| **Total** | | **\$0** |

---

## System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| **RAM** | 8 GB | 16 GB+ |
| **Storage** | 10 GB free | 20 GB free |
| **CPU/GPU** | Any modern CPU | Apple Silicon (M1/M2/M3) for fast Ollama |
| **Docker** | Required | Required |
| **Python** | 3.10+ | 3.11+ |
