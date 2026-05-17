"""
frontend/app.py
───────────────
Streamlit frontend for SmartDoc.

WHY Streamlit?
  - Pure Python, no HTML/CSS/JavaScript required
  - Perfect for ML demos and portfolio projects
  - Renders in a browser; easy to share or deploy to Streamlit Cloud

Run with:
  streamlit run frontend/app.py

The frontend makes HTTP calls to the FastAPI backend.
Make sure the backend is running first:
  uvicorn api.main:app --reload --port 8000
"""

import streamlit as st
import requests

API_BASE = "http://localhost:8000"

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SmartDoc — AI Document Analyzer",
    page_icon="📄",
    layout="wide",
)

# ── Header ────────────────────────────────────────────────────────────────────

st.title("📄 SmartDoc")
st.markdown("**AI-powered document classification, insight extraction, and semantic search.**")
st.divider()

# ── Sidebar — API health ──────────────────────────────────────────────────────

with st.sidebar:
    st.subheader("🔧 System Status")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
        st.success("API online")
        st.metric("Documents indexed", health.get("vector_store_size", 0))
        st.metric("LLM provider", health.get("llm_provider", "unknown"))
        if not health.get("classifier_loaded"):
            st.warning("Classifier not trained yet — classification will be skipped.")
    except requests.exceptions.ConnectionError:
        st.error("❌ API not reachable. Start the backend:\n\n`uvicorn api.main:app --reload`")

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["🔍 Analyze Document", "🔎 Search Similar", "ℹ️ How It Works"])

# ── Tab 1: Document Analysis ──────────────────────────────────────────────────

with tab1:
    st.subheader("Analyze a Document")
    st.caption("Paste text or upload a file. SmartDoc will classify it, extract insights, and add it to the search index.")

    input_method = st.radio("Input method", ["Paste text", "Upload file"], horizontal=True)

    text_input = ""
    filename = None

    if input_method == "Paste text":
        text_input = st.text_area(
            "Document text",
            height=250,
            placeholder="Paste any document here — a resume, news article, email, legal text, etc.",
        )
    else:
        uploaded = st.file_uploader("Upload a file", type=["pdf", "txt", "md"])
        if uploaded:
            filename = uploaded.name
            if uploaded.type == "application/pdf":
                st.info("PDF detected — text will be extracted server-side.")
                # For PDF we send the file directly to the classify/file endpoint
                text_input = "__PDF__"
            else:
                text_input = uploaded.read().decode("utf-8", errors="replace")
                st.text_area("Extracted text preview", text_input[:500] + "...", height=150, disabled=True)

    if st.button("🚀 Analyze", type="primary", disabled=not text_input):
        with st.spinner("Analyzing document..."):
            try:
                if text_input == "__PDF__":
                    # Upload PDF directly to the file endpoint
                    uploaded.seek(0)
                    resp = requests.post(
                        f"{API_BASE}/classify/file",
                        files={"file": (filename, uploaded, "application/pdf")},
                        timeout=30,
                    )
                    if resp.ok:
                        clf_result = resp.json()
                        st.success(f"✅ Classified as **{clf_result['category']}** ({clf_result['confidence']:.0%} confidence)")
                    else:
                        st.error(f"Classification failed: {resp.text}")
                else:
                    # Full pipeline: classify + embed + LLM analyze
                    resp = requests.post(
                        f"{API_BASE}/analyze/document",
                        json={"text": text_input, "filename": filename},
                        timeout=60,
                    )

                    if resp.ok:
                        result = resp.json()
                        clf = result["classification"]
                        analysis = result["analysis"]

                        # Classification result
                        col1, col2, col3 = st.columns(3)
                        col1.metric("📂 Category", clf["category"].replace("_", " ").title())
                        col2.metric("🎯 Confidence", f"{clf['confidence']:.0%}")
                        col3.metric("📝 Word count", analysis["word_count_estimate"])

                        st.divider()

                        # LLM analysis
                        col_left, col_right = st.columns(2)

                        with col_left:
                            st.markdown("**📋 Summary**")
                            st.info(analysis["summary"])

                            st.markdown("**🏷️ Key Topics**")
                            for topic in analysis["key_topics"]:
                                st.badge(topic)

                            st.markdown("**🎨 Tone**")
                            st.write(analysis["tone"])

                        with col_right:
                            st.markdown("**💡 Insights**")
                            for insight in analysis["insights"]:
                                st.write(f"• {insight}")

                            if analysis["flags"]:
                                st.markdown("**⚠️ Flags**")
                                for flag in analysis["flags"]:
                                    st.warning(flag)

                        # Confidence breakdown
                        with st.expander("📊 All category scores"):
                            scores = dict(sorted(clf["all_scores"].items(), key=lambda x: -x[1]))
                            st.bar_chart(scores)

                        st.caption(f"Doc ID: {result['doc_id']} | LLM: {analysis['llm_used']}")

                    else:
                        st.error(f"Analysis failed: {resp.text}")

            except requests.exceptions.ConnectionError:
                st.error("Could not reach the API. Is it running?")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

# ── Tab 2: Semantic Search ────────────────────────────────────────────────────

with tab2:
    st.subheader("Find Similar Documents")
    st.caption("Search for documents already in the index by describing what you're looking for. Uses semantic similarity, not keyword matching.")

    query = st.text_area(
        "What are you looking for?",
        height=120,
        placeholder='e.g., "Python developer with machine learning experience" or "quarterly financial results report"',
    )
    top_k = st.slider("Number of results", min_value=1, max_value=10, value=5)

    if st.button("🔍 Search", type="primary", disabled=not query):
        with st.spinner("Searching..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/search/similar",
                    json={"query_text": query, "top_k": top_k},
                    timeout=15,
                )
                if resp.ok:
                    data = resp.json()
                    if data["total_found"] == 0:
                        st.info("No documents in the index yet. Analyze some documents in Tab 1 first.")
                    else:
                        st.success(f"Found {data['total_found']} similar documents")
                        for doc in data["results"]:
                            with st.expander(
                                f"📄 Doc #{doc['id']} — Similarity: {doc['similarity']:.0%} | {doc.get('category', 'unknown').replace('_', ' ').title()}"
                            ):
                                if doc.get("filename"):
                                    st.caption(f"📎 {doc['filename']}")
                                st.write(doc["snippet"])
                else:
                    st.error(resp.text)
            except requests.exceptions.ConnectionError:
                st.error("API not reachable.")

# ── Tab 3: How It Works ───────────────────────────────────────────────────────

with tab3:
    st.subheader("How SmartDoc Works")

    st.markdown("""
    SmartDoc combines three complementary AI/ML approaches:

    ---

    **1. 📊 Document Classification (scikit-learn)**

    Uses **TF-IDF** (Term Frequency–Inverse Document Frequency) to convert text into
    numerical features, then a **LinearSVC** to classify it into one of 7 categories.
    This is a traditional ML approach — fast, explainable, and highly effective for text.

    ---

    **2. 🔢 Semantic Embeddings (sentence-transformers)**

    Uses the `all-MiniLM-L6-v2` model to convert documents into 384-dimensional vectors
    where *similar meaning = nearby point*. Unlike keywords, embeddings understand that
    "software engineer" and "developer" are related.
    Similarity search uses **FAISS** for fast nearest-neighbour lookup.

    ---

    **3. 🤖 LLM Analysis (Claude / OpenAI)**

    Uses **prompt engineering** to instruct a large language model to extract structured
    insights: summary, key topics, tone, actionable observations, and red flags.
    The system prompt + few-shot example constrain the LLM to return valid JSON.

    ---

    **Tech stack:** FastAPI · scikit-learn · sentence-transformers · FAISS · Anthropic/OpenAI · Streamlit
    """)
