# 🎓 RAG-Based Dataset Chatbot

A **Retrieval-Augmented Generation (RAG)** chatbot built with **Python**, **Pandas**, **Sentence Transformers**, **FAISS**, **Groq**, and **Streamlit**. The assistant answers questions strictly from a supplied CSV or JSON dataset and explicitly refuses to answer when the requested information is missing—preventing hallucinations.

---

## 📌 Key Features

- **Strict Grounding & Anti-Hallucination:** Uses a deterministic system/user prompt (`temperature=0.0`) and a configurable cosine similarity threshold (`min_score`) so out-of-dataset questions return:
  > *"I could not find this information in the provided dataset."*
- **Semantic Vector Search:** Converts cleaned dataset rows into normalized embeddings via `SentenceTransformer` (`all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`) and indexes them in **FAISS** (`IndexFlatIP`) for fast similarity retrieval.
- **Interactive Streamlit UI:**
    - **Chat Assistant:** Instant sample test prompts, grounded/refusal badges, response latency, expandable source citations with similarity scores, and Markdown chat export.
    - **Dataset & Vector Inspector:** View cleaned records, vector dimensions, and exact text chunks sent to the embedding model.
    - **Batch Test Runner:** Run factual, paraphrased, and out-of-dataset test cases together and download results as a CSV.
- **Custom Dataset Support:** Upload any `.csv` or `.json` dataset from the sidebar or use the default `data/college_faq.csv`.

---

## 🏗️ RAG Architecture

```text
User Question
      │
      ▼
SentenceTransformer Embedding Model (normalized dense vector)
      │
      ▼
FAISS IndexFlatIP Vector Search (Top-K similarity scoring)
      │
      ├──► Similarity ≥ threshold ──► Retrieved Context + Question ──► Groq LLM (temp=0.0) ──► Grounded Answer + Citations
      │
      └──► No relevant context ──────────────────────────────────────────────────────────────► "I could not find this information in the provided dataset."