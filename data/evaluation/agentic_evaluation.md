# Ragas Evaluation Report: Agentic

## 🤖 Models Used
- **Retrieval Database:** Qdrant (Local Vector DB)
- **Generator (The Agent):** `qwen2.5:7b` (Local via Ollama)
- **Evaluator/Judge:** `Gemini Flash Lite` (via Google API)
- **Embeddings:** `BAAI/bge-m3` (Local via HuggingFace)

## 📊 Final Aggregate Scores
| Metric | Score (0.0 to 1.0) | Description |
|---|---|---|
| **Context Precision** | 0.4278 | Did the system retrieve the exact right clause? |
| **Faithfulness** | 0.6569 | Is the answer 100% derived from the context (No Hallucinations)? |
| **Answer Relevancy** | 0.5399 | Does the answer directly address the user's question? |

## 📈 Analysis & Performance
This was the **Agentic Router RAG** run. By forcing the LLM to route the question to a specific domain (e.g., `search_concrete_code`), the Qdrant metadata filters isolated the context. You should see a massive jump in **Context Precision** compared to the baseline. Because the context was cleaner, the 7B Generator was far less confused, leading to higher **Faithfulness**.

> **Next Step Limitation:** While Agentic RAG performs beautifully on standard questions, it fails on cross-domain questions or historical queries that aren't in the database. This proves the absolute necessity of our final tier: **CRAG / Self-RAG**.

