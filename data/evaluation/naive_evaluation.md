# Ragas Evaluation Report: Naive

## 🤖 Models Used
- **Retrieval Database:** Qdrant (Local Vector DB)
- **Generator (The Agent):** `qwen2.5:7b` (Local via Ollama)
- **Evaluator/Judge:** `Gemini Flash Lite` (via Google API)
- **Embeddings:** `BAAI/bge-m3` (Local via HuggingFace)

## 📊 Final Aggregate Scores
| Metric | Score (0.0 to 1.0) | Description |
|---|---|---|
| **Context Precision** | 0.7689 | Did the system retrieve the exact right clause? |
| **Faithfulness** | 0.6903 | Is the answer 100% derived from the context (No Hallucinations)? |
| **Answer Relevancy** | 0.5743 | Does the answer directly address the user's question? |

## 📈 Analysis & Performance
This was the **Baseline (Naive RAG)** run. As expected, because the system blindly searched the entire database without locking into specific domains, it likely retrieved overlapping clauses from incorrect IS codes (e.g., retrieving steel limits for a concrete question). This causes Context Precision to drop, which in turn causes the Generator to hallucinate or provide mixed answers, lowering Faithfulness.

