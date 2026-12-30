"""Streamlit demo UI for the RAG Document Chatbot.

Talks to the FastAPI backend over HTTP — it contains no RAG logic of
its own, mirroring how a real frontend would consume the API.

Run:
    streamlit run ui/app.py
Environment:
    API_URL  Backend base URL (default http://localhost:8000)
"""

from __future__ import annotations

import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="RAG Document Chatbot", page_icon="📄")
st.title("📄 RAG Document Chatbot")
st.caption(
    "Upload a PDF, DOCX or TXT file and ask questions. Answers are grounded "
    "in your documents and shown with cited sources."
)

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded" not in st.session_state:
    st.session_state.uploaded = []

with st.sidebar:
    st.header("Documents")
    uploaded_file = st.file_uploader(
        "Upload a document", type=["pdf", "docx", "txt", "md"]
    )
    if uploaded_file is not None and st.button("Index document"):
        with st.spinner("Extracting, chunking and embedding..."):
            try:
                response = requests.post(
                    f"{API_URL}/documents/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    },
                    data={"session_id": st.session_state.session_id},
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
                st.session_state.uploaded.append(result)
                st.success(
                    f"Indexed {result['filename']} "
                    f"({result['pages']} page(s), {result['chunks']} chunks)"
                )
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")

    if st.session_state.uploaded:
        st.subheader("Indexed in this session")
        for doc in st.session_state.uploaded:
            st.write(f"- {doc['filename']} ({doc['chunks']} chunks)")

    if st.button("Clear session"):
        try:
            requests.delete(
                f"{API_URL}/sessions/{st.session_state.session_id}", timeout=30
            )
        except requests.RequestException:
            pass
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.messages = []
        st.session_state.uploaded = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for source in message.get("sources", []):
            label = source["source"]
            if source.get("page"):
                label += f", page {source['page']}"
            with st.expander(f"Source: {label} (score {source['score']})"):
                st.write(source["snippet"])

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and answering..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "session_id": st.session_state.session_id,
                    },
                    timeout=180,
                )
                payload = response.json()
            except requests.RequestException as exc:
                payload = {"detail": f"Could not reach the backend at {API_URL}: {exc}"}
                response = None
        if response is not None and response.status_code == 200:
            st.markdown(payload["answer"])
            for source in payload.get("sources", []):
                label = source["source"]
                if source.get("page"):
                    label += f", page {source['page']}"
                with st.expander(f"Source: {label} (score {source['score']})"):
                    st.write(source["snippet"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": payload["answer"],
                    "sources": payload.get("sources", []),
                }
            )
        else:
            detail = payload.get("detail", "Something went wrong.")
            st.error(detail)
            for source in payload.get("sources", []):
                label = source["source"]
                if source.get("page"):
                    label += f", page {source['page']}"
                with st.expander(f"Retrieved source: {label} (score {source['score']})"):
                    st.write(source["snippet"])
            st.session_state.messages.append(
                {"role": "assistant", "content": detail, "sources": payload.get("sources", [])}
            )
