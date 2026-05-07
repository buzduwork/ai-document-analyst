import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")


def get_documents():
    """Fetch list of indexed documents from the API."""
    try:
        resp = httpx.get(f"{API_URL}/api/documents", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return []


def upload_document(file):
    """Upload a file to the API."""
    try:
        resp = httpx.post(
            f"{API_URL}/api/upload",
            files={"file": (file.name, file.getvalue(), file.type)},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}


def delete_document(doc_id: str):
    """Delete a document via the API."""
    try:
        resp = httpx.delete(f"{API_URL}/api/documents/{doc_id}", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}


def query_documents(question: str, top_k: int = 5):
    """Send a question to the API."""
    try:
        resp = httpx.post(
            f"{API_URL}/api/query",
            json={"question": question, "top_k": top_k},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}


# --- Page config ---
st.set_page_config(
    page_title="AI Document Analyst",
    page_icon="📄",
    layout="wide",
)

st.title("AI Document Analyst")
st.caption("Upload documents and ask questions in natural language.")

# --- Sidebar: Upload & Document List ---
with st.sidebar:
    st.header("Documents")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "md", "txt"],
        help="Supported formats: PDF, Markdown, TXT",
    )

    if uploaded_file is not None:
        if st.button("Index Document", type="primary"):
            with st.spinner("Uploading and indexing..."):
                result = upload_document(uploaded_file)
            if "error" in result:
                st.error(f"Upload failed: {result['error']}")
            else:
                st.success(f"Indexed: {result['filename']} ({result['chunk_count']} chunks)")
                st.rerun()

    st.divider()
    st.subheader("Indexed Documents")

    documents = get_documents()
    if not documents:
        st.info("No documents indexed yet.")
    else:
        for doc in documents:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{doc['filename']}**")
                st.caption(f"{doc['chunk_count']} chunks")
            with col2:
                if st.button("Delete", key=f"del_{doc['doc_id']}", type="secondary"):
                    delete_document(doc["doc_id"])
                    st.rerun()

# --- Main area: Q&A ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    page_info = f", page {src['page']}" if src.get("page") else ""
                    st.markdown(f"**{src['filename']}{page_info}**")
                    st.text(src["chunk_text"][:300])
                    st.divider()

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Get answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = query_documents(question)

        if "error" in result:
            answer = f"Error: {result['error']}"
            sources = []
        else:
            answer = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])

        st.markdown(answer)

        if sources:
            with st.expander("Sources"):
                for src in sources:
                    page_info = f", page {src['page']}" if src.get("page") else ""
                    st.markdown(f"**{src['filename']}{page_info}**")
                    st.text(src["chunk_text"][:300])
                    st.divider()

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
