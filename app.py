import streamlit as st
import requests


API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Hybrid RAG", layout="wide")
st.title("Hybrid Reranking RAG")

with st.sidebar:
    st.header("1. Upload document")
    uploaded_pdf = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_pdf and st.button("Index PDF", type="primary"):
        with st.spinner("Extracting, chunking, and indexing..."):
            response = requests.post(
                f"{API_URL}/index",
                files={"file": (uploaded_pdf.name, uploaded_pdf.getvalue(), "application/pdf")},
                timeout=600,
            )

        if response.ok:
            st.success(f"Indexed {response.json()['chunk_count']} chunks")
        else:
            st.error(response.text)

st.header("2. Ask a question")
query = st.text_input("Query")
rerank_top_k = st.slider("Final results", min_value=1, max_value=10, value=5)
generate_answer = st.checkbox("Generate answer with Ollama", value=True)

if st.button("Search", type="primary") and query:
    with st.spinner("Running hybrid retrieval, reranking, and answer generation..."):
        response = requests.post(
            f"{API_URL}/query",
            json={
                "query": query,
                "bm25_top_k": 10,
                "dense_top_k": 10,
                "rrf_top_k": 10,
                "rerank_top_k": rerank_top_k,
                "generate_answer": generate_answer,
            },
            timeout=600,
        )

    if not response.ok:
        st.error(response.text)
    else:
        data = response.json()

        if data.get("answer"):
            st.subheader("Answer")
            st.write(data["answer"])

        col1, col2, col3 = st.columns(3)
        col1.metric("BM25", data["bm25_count"])
        col2.metric("Dense", data["dense_count"])
        col3.metric("Fused", data["fused_count"])

        for result in data["results"]:
            chunk = result["chunk"]

            with st.container(border=True):
                st.markdown(f"**Rank {result['rank']}** — Rerank score: `{result['rerank_score']:.4f}`")
                st.write(chunk["text"])
                st.caption(f"Source: {chunk['source']} | Page: {chunk['page_number']}")
