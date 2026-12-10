import csv
import json
import os
import time
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "college_faq.csv"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
REFUSAL_MESSAGE = "I could not find this information in the provided dataset."

STRICT_SYSTEM_PROMPT = (
    "You are a strict Retrieval-Augmented Generation (RAG) assistant.\n"
    f'Answer using only the retrieved context. If the context does not contain the answer, say: '
    f'"{REFUSAL_MESSAGE}" Do not invent facts.\n'
    "Do not use outside knowledge, assumptions, or extrapolations even if you know the answer generally."
)

SAMPLE_QUESTIONS = [
    ("Factual", "When do fall semester applications open and close?"),
    ("Factual", "What is the minimum attendance required to sit for end-semester exams?"),
    ("Paraphrased", "Do I have to stay in the college dorms in my first year?"),
    ("Paraphrased", "What happens if I pay my college fees late?"),
    ("Out-of-Dataset", "What is the campus Wi-Fi password or parking fee?"),
    ("Out-of-Dataset", "Who won the 2026 IPL tournament?"),
]

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #1d4ed8 100%);
        color: #f8fafc;
        padding: 1.4rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: left;
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .source-card {
        background: #f8fafc;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.55rem;
        font-size: 0.9rem;
    }
    .score-pill {
        display: inline-block;
        background: #dbeafe;
        color: #1e40af;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        margin-right: 0.45rem;
    }
    .refusal-badge {
        display: inline-block;
        background: #fef3c7;
        color: #92400e;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
    .grounded-badge {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
</style>
"""


def _read_csv_safely(source: Any) -> pd.DataFrame:
    """Read CSV reliably even if quotes or extra commas appear in text rows."""
    try:
        return pd.read_csv(source, dtype=str, keep_default_na=False)
    except Exception:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(
            source,
            dtype=str,
            keep_default_na=False,
            engine="python",
            quoting=csv.QUOTE_MINIMAL,
            on_bad_lines="warn",
        )


def load_and_clean_dataset(
        uploaded_file: Any = None,
        fallback_path: Path = DEFAULT_DATA_PATH,
) -> pd.DataFrame:
    """Load CSV or JSON dataset, strip whitespace, and remove empty or duplicate rows."""
    if uploaded_file is not None:
        filename = uploaded_file.name.lower()
        if filename.endswith(".csv"):
            df = _read_csv_safely(uploaded_file)
        elif filename.endswith(".json"):
            raw = json.load(uploaded_file)
            records = raw if isinstance(raw, list) else raw.get("data", [])
            df = pd.DataFrame(records)
        else:
            raise ValueError("Unsupported file format. Please upload a CSV or JSON file.")
    else:
        if not fallback_path.exists():
            raise FileNotFoundError(f"Default dataset not found at: {fallback_path}")
        df = _read_csv_safely(fallback_path)

    if df.empty:
        raise ValueError("The loaded dataset is empty.")

    df = df.dropna(how="all").copy()

    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].str.lower().isin(["", "nan", "none", "null"]), col] = ""

    non_empty_mask = df.apply(lambda row: any(val != "" for val in row), axis=1)
    df = df[non_empty_mask].drop_duplicates().reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid rows remained after cleaning the dataset.")

    return df


def prepare_documents(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert each dataset row into a searchable text chunk with metadata."""
    docs: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        parts = []
        for col in df.columns:
            val = str(row[col]).strip()
            if val:
                label = str(col).replace("_", " ").strip().title()
                parts.append(f"{label}: {val}")
        chunk_text = " | ".join(parts)
        docs.append(
            {
                "row_index": int(idx),
                "text": chunk_text,
                "metadata": {str(col): str(row[col]).strip() for col in df.columns},
            }
        )
    return docs


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner="Building vector embeddings and FAISS index...")
def build_faiss_index(
        model_name: str,
        doc_texts: Tuple[str, ...],
) -> Tuple[faiss.IndexFlatIP, np.ndarray, int]:
    """Generate normalized embeddings and build a cosine-similarity FAISS index."""
    embedder = get_embedding_model(model_name)
    embeddings = embedder.encode(
        list(doc_texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index, embeddings, dimension


def retrieve_top_k(
        query: str,
        embed_model_name: str,
        index: faiss.IndexFlatIP,
        docs: List[Dict[str, Any]],
        top_k: int = 3,
        min_score: float = 0.25,
) -> List[Dict[str, Any]]:
    """Retrieve top-k relevant records above the similarity threshold."""
    embedder = get_embedding_model(embed_model_name)
    query_vec = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    scores, indices = index.search(query_vec, min(top_k, len(docs)))
    results: List[Dict[str, Any]] = []

    for score, doc_idx in zip(scores[0], indices[0]):
        if doc_idx < 0:
            continue
        score_val = float(score)
        if score_val >= min_score:
            item = dict(docs[int(doc_idx)])
            item["similarity_score"] = round(score_val, 4)
            results.append(item)

    return results


def generate_grounded_answer(
        question: str,
        retrieved_docs: List[Dict[str, Any]],
        api_key: str,
        llm_model: str,
) -> Tuple[str, float]:
    """Generate an answer strictly from retrieved records using Groq and return latency (ms)."""
    start = time.perf_counter()

    if not retrieved_docs:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return REFUSAL_MESSAGE, elapsed_ms

    clean_key = (api_key or "").strip()
    if not clean_key:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return (
            "Groq API key is missing. Add GROQ_API_KEY to your .env file "
            "or enter it in the sidebar.",
            elapsed_ms,
        )

    context_blocks = []
    for i, doc in enumerate(retrieved_docs, start=1):
        context_blocks.append(f"[Record {i} | Score: {doc['similarity_score']}]\n{doc['text']}")
    context_str = "\n\n".join(context_blocks)

    user_prompt = (
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f'Answer using only the retrieved context. If the context does not contain the answer, say: '
        f'"{REFUSAL_MESSAGE}" Do not invent facts.'
    )

    try:
        client = Groq(api_key=clean_key)
        completion = client.chat.completions.create(
            model=llm_model,
            temperature=0.0,
            max_tokens=300,
            messages=[
                {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer = completion.choices[0].message.content
        elapsed_ms = (time.perf_counter() - start) * 1000
        final_answer = answer.strip() if answer else REFUSAL_MESSAGE
        return final_answer, elapsed_ms
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return f"Groq API error: {exc}", elapsed_ms


def render_sources(sources: List[Dict[str, Any]]) -> None:
    if not sources:
        st.caption("No records met the minimum similarity threshold.")
        return
    for src in sources:
        st.markdown(
            f"""
            <div class="source-card">
                <span class="score-pill">Score: {src['similarity_score']:.4f}</span>
                <span>{src['text']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def format_chat_transcript(messages: List[Dict[str, Any]]) -> str:
    lines = ["# RAG Chatbot Session Transcript", ""]
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}")
        lines.append(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            lines.append("\n**Retrieved Sources:**")
            for s in msg["sources"]:
                lines.append(f"- ({s['similarity_score']:.4f}) {s['text']}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    st.set_page_config(
        page_title="RAG Dataset Chatbot Studio",
        page_icon="🎓",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🎓 RAG-Based Dataset Chatbot</h1>
            <p>Strictly grounded question answering powered by <strong>Sentence Transformers</strong>, <strong>FAISS</strong>, and <strong>Groq</strong> — zero outside guesswork.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙️ RAG Pipeline Controls")
        env_key = os.getenv("GROQ_API_KEY", "")
        api_key = st.text_input(
            "Groq API Key",
            value=env_key,
            type="password",
            help="Loaded from .env (GROQ_API_KEY) or pasted here.",
        )

        llm_model = st.selectbox(
            "Groq LLM Model",
            options=[
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
            ],
            index=0,
        )

        embed_model = st.selectbox(
            "Embedding Model",
            options=[
                "all-MiniLM-L6-v2",
                "BAAI/bge-small-en-v1.5",
            ],
            index=0,
        )

        top_k = st.slider("Top-K Records", min_value=1, max_value=5, value=3)
        min_score = st.slider(
            "Min Similarity Threshold",
            min_value=0.0,
            max_value=0.85,
            value=0.25,
            step=0.05,
        )
        show_sources = st.checkbox("Show Retrieved Sources & Scores", value=True)

        st.divider()
        st.subheader("📂 Dataset Source")
        uploaded_file = st.file_uploader(
            "Upload CSV or JSON",
            type=["csv", "json"],
            help="Leave empty to use data/college_faq.csv.",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        with col_b:
            if "messages" in st.session_state and st.session_state.messages:
                st.download_button(
                    "Export .md",
                    data=format_chat_transcript(st.session_state.messages),
                    file_name="rag_chat_transcript.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

    try:
        df = load_and_clean_dataset(uploaded_file=uploaded_file)
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        st.stop()

    docs = prepare_documents(df)
    doc_texts = tuple(d["text"] for d in docs)
    index, _, vector_dim = build_faiss_index(embed_model, doc_texts)

    # Top KPI summary bar
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Cleaned Records</div><div class="metric-value">{len(df)}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Vector Dimension</div><div class="metric-value">{vector_dim}d</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Retrieval Top-K</div><div class="metric-value">{top_k} (≥ {min_score:.2f})</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Active LLM</div><div class="metric-value" style="font-size:0.98rem;">{llm_model.split("/")[-1]}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    tab_chat, tab_data, tab_eval = st.tabs(
        ["💬 Chat Assistant", "📊 Dataset & Vector Inspector", "🧪 Batch Test Runner"]
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with tab_chat:
        st.caption("Try a sample prompt or type your own question below:")
        sample_cols = st.columns(3)
        selected_sample = None
        for idx, (q_type, q_text) in enumerate(SAMPLE_QUESTIONS):
            with sample_cols[idx % 3]:
                if st.button(f"[{q_type}] {q_text}", key=f"sample_{idx}", use_container_width=True):
                    selected_sample = q_text

        st.divider()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    is_refusal = REFUSAL_MESSAGE.lower() in msg["content"].lower()
                    badge_html = (
                        '<span class="refusal-badge">⚠️ Out-of-Dataset Refusal</span>'
                        if is_refusal
                        else '<span class="grounded-badge">✅ Grounded Response</span>'
                    )
                    st.markdown(badge_html, unsafe_allow_html=True)
                    if msg.get("latency_ms") is not None:
                        st.caption(f"Response time: {msg['latency_ms']:.0f} ms")
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and show_sources and msg.get("sources"):
                    with st.expander("Retrieved Context & Similarity Scores"):
                        render_sources(msg["sources"])

        user_prompt = st.chat_input("Ask a question about the dataset...") or selected_sample

        if user_prompt:
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            retrieved = retrieve_top_k(
                query=user_prompt,
                embed_model_name=embed_model,
                index=index,
                docs=docs,
                top_k=top_k,
                min_score=min_score,
            )

            with st.chat_message("assistant"):
                with st.spinner("Retrieving context and generating grounded answer..."):
                    answer, latency_ms = generate_grounded_answer(
                        question=user_prompt,
                        retrieved_docs=retrieved,
                        api_key=api_key,
                        llm_model=llm_model,
                    )

                is_refusal = REFUSAL_MESSAGE.lower() in answer.lower()
                badge_html = (
                    '<span class="refusal-badge">⚠️ Out-of-Dataset Refusal</span>'
                    if is_refusal
                    else '<span class="grounded-badge">✅ Grounded Response</span>'
                )
                st.markdown(badge_html, unsafe_allow_html=True)
                st.caption(f"Response time: {latency_ms:.0f} ms")
                st.markdown(answer)

                if show_sources and retrieved:
                    with st.expander("Retrieved Context & Similarity Scores"):
                        render_sources(retrieved)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": retrieved,
                    "latency_ms": latency_ms,
                }
            )
            if selected_sample:
                st.rerun()

    with tab_data:
        st.subheader("Cleaned Dataset Records")
        st.dataframe(df, use_container_width=True)

        st.subheader("Formatted Chunk Preview")
        chunk_df = pd.DataFrame(
            [{"Row": d["row_index"], "Chunk Text": d["text"]} for d in docs]
        )
        st.dataframe(chunk_df, use_container_width=True, hide_index=True)

    with tab_eval:
        st.subheader("Automated Assignment Test Suite")
        st.write(
            "Run all sample factual, paraphrased, and out-of-dataset questions in one click and export results to CSV for your test report."
        )
        if st.button("Run Test Suite Now", type="primary"):
            rows = []
            progress = st.progress(0)
            for i, (q_type, q_text) in enumerate(SAMPLE_QUESTIONS):
                hits = retrieve_top_k(
                    query=q_text,
                    embed_model_name=embed_model,
                    index=index,
                    docs=docs,
                    top_k=top_k,
                    min_score=min_score,
                )
                resp, lat = generate_grounded_answer(
                    question=q_text,
                    retrieved_docs=hits,
                    api_key=api_key,
                    llm_model=llm_model,
                )
                top_score = hits[0]["similarity_score"] if hits else 0.0
                refused = REFUSAL_MESSAGE.lower() in resp.lower()
                expected_refusal = q_type == "Out-of-Dataset"
                passed = refused == expected_refusal
                rows.append(
                    {
                        "Type": q_type,
                        "Question": q_text,
                        "Top Score": top_score,
                        "Latency (ms)": round(lat, 0),
                        "Refused?": "Yes" if refused else "No",
                        "Expected Behavior Match": "Pass" if passed else "Check",
                        "Answer": resp,
                    }
                )
                progress.progress((i + 1) / len(SAMPLE_QUESTIONS))

            eval_df = pd.DataFrame(rows)
            st.dataframe(eval_df, use_container_width=True, hide_index=True)

            csv_buf = StringIO()
            eval_df.to_csv(csv_buf, index=False)
            st.download_button(
                "Download Test Results (CSV)",
                data=csv_buf.getvalue(),
                file_name="rag_test_results.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()