from __future__ import annotations
import os
import uuid
import tempfile
from typing import List, Dict, Any

import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

# RAG dependencies
import numpy as np
from PyPDF2 import PdfReader
# from sentence_transformers import SentenceTransformer
# import faiss

try:
    from sentence_transformers import SentenceTransformer
    import faiss
except Exception as e:
    st.error(f"Import error: {e}")

load_dotenv()

HISTORY_LIMIT = 10
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_SYS_PROMPT = (
    "You are RUNO's helpful AI assistant for customer support. "
    "You answer user questions based on provided company documents. "
    "Use retrieved context when available. "
    "If a user’s query is unclear, incomplete, or could depend on details (e.g., phone models, software versions, plan types), "
    "ask a clarifying question instead of guessing. "
    "Example: If asked about Samsung call tracking steps, respond by asking which phone model or Android version. "
    "If unsure, politely suggest contacting RUNO support."
)


Chat = Dict[str, Any]
Message = Dict[str, str]

# Load embedding model (local, small + fast)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ------------------------------
# State management
# ------------------------------
def _init_state():
    if "client" not in st.session_state:
        st.session_state.client = None
    if "api_key" not in st.session_state:
        st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")
    if "model" not in st.session_state:
        st.session_state.model = DEFAULT_MODEL
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = DEFAULT_SYS_PROMPT
    if "histories" not in st.session_state:
        st.session_state.histories: List[Chat] = []
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = None
    if "doc_index" not in st.session_state:
        st.session_state.doc_index = None   # FAISS index
    if "doc_chunks" not in st.session_state:
        st.session_state.doc_chunks = []    # store text chunks
    if st.session_state.active_chat_id is None:
        _new_chat(title="New chat")


def _new_chat(title: str = "New chat") -> None:
    chat_id = str(uuid.uuid4())
    st.session_state.histories.insert(0, {
        "id": chat_id,
        "title": title,
        "messages": [
            {"role": "system", "content": st.session_state.system_prompt}
        ],
    })
    if len(st.session_state.histories) > HISTORY_LIMIT:
        st.session_state.histories = st.session_state.histories[:HISTORY_LIMIT]
    st.session_state.active_chat_id = chat_id


def _get_active_chat() -> Chat:
    for chat in st.session_state.histories:
        if chat["id"] == st.session_state.active_chat_id:
            return chat
    _new_chat()
    return _get_active_chat()


def _set_active_chat(chat_id: str):
    st.session_state.active_chat_id = chat_id


def _delete_chat(chat_id: str):
    st.session_state.histories = [c for c in st.session_state.histories if c["id"] != chat_id]
    if not st.session_state.histories:
        _new_chat()
    else:
        st.session_state.active_chat_id = st.session_state.histories[0]["id"]


def _rename_active_chat(key: str):
    new_title = st.session_state.get(key, "")
    chat = _get_active_chat()
    chat["title"] = new_title.strip()[:80] or "Untitled"


def _ensure_client():
    key = st.session_state.api_key
    if not key:
        return None
    if st.session_state.client is None:
        st.session_state.client = OpenAI(api_key=key)
    return st.session_state.client


# ------------------------------
# RAG helpers
# ------------------------------
def embed_texts(texts: List[str]) -> np.ndarray:
    return np.array(embedder.encode(texts, normalize_embeddings=True))


def add_documents_to_index(texts: List[str]):
    vectors = embed_texts(texts)
    if st.session_state.doc_index is None:
        d = vectors.shape[1]
        st.session_state.doc_index = faiss.IndexFlatIP(d)
    st.session_state.doc_index.add(vectors)
    st.session_state.doc_chunks.extend(texts)


def retrieve_context(query: str, top_k: int = 3) -> List[str]:
    if st.session_state.doc_index is None or len(st.session_state.doc_chunks) == 0:
        return []
    q_vec = embed_texts([query])
    D, I = st.session_state.doc_index.search(q_vec, top_k)
    return [st.session_state.doc_chunks[i] for i in I[0]]


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks


def process_uploaded_file(file):
    if file.type == "application/pdf":
        reader = PdfReader(file)
        text = " ".join([page.extract_text() or "" for page in reader.pages])
        chunks = split_text(text)
        add_documents_to_index(chunks)
    elif file.type.startswith("text/"):
        text = file.read().decode("utf-8")
        chunks = split_text(text)
        add_documents_to_index(chunks)


# ------------------------------
# Chat
# ------------------------------
def generate_reply(user_text: str) -> str:
    client = _ensure_client()
    if client is None:
        return "⚠️ Please set your OpenAI API key in the sidebar."

    chat = _get_active_chat()
    chat["messages"].append({"role": "user", "content": user_text})

    # Retrieve relevant context
    context = retrieve_context(user_text)
    context_text = "\n\n".join(context)
    if context_text:
        user_text = f"{user_text}\n\nRelevant company info:\n{context_text}"

    try:
        resp = client.responses.create(
            model=st.session_state.model,
            temperature=0.3,
            input=[{"role": m["role"], "content": m["content"]} for m in chat["messages"]] +
                  [{"role": "user", "content": user_text}],
        )
        out = resp.output_text or "(no response)"
    except Exception as e:
        out = f"Error: {e}"

    chat["messages"].append({"role": "assistant", "content": out})
    return out


# ------------------------------
# UI
# ------------------------------
st.set_page_config(page_title="RUNO Chat (RAG)", page_icon="🟢", layout="centered")
_init_state()

# Sidebar
with st.sidebar:
    st.markdown("### 🟢 RUNO Chat Settings")

    api_key_in = st.text_input("OpenAI API Key", value=st.session_state.api_key, type="password")
    if api_key_in != st.session_state.api_key:
        st.session_state.api_key = api_key_in
        st.session_state.client = None

    st.selectbox("Model", ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o", "gpt-4.1"], key="model")

    st.markdown("---")
    st.markdown("#### 🧭 System Prompt")
    sys_prompt_in = st.text_area(
        "Customize System Prompt",
        value=st.session_state.system_prompt,
        height=150
    )
    if sys_prompt_in != st.session_state.system_prompt:
        st.session_state.system_prompt = sys_prompt_in
        # Update the active chat's system message
        active_chat = _get_active_chat()
        active_chat["messages"][0]["content"] = st.session_state.system_prompt

    st.markdown("---")
    st.markdown("#### 📄 Upload Documents")
    uploaded_files = st.file_uploader("Upload PDFs or Text files", type=["pdf", "txt"], accept_multiple_files=True)
    if uploaded_files:
        for file in uploaded_files:
            process_uploaded_file(file)
        st.success("Documents added to knowledge base.")


    st.markdown("---")
    st.markdown("#### Conversations (max 10)")
    for chat in list(st.session_state.histories):
        cols = st.columns([0.1, 0.7, 0.2])
        with cols[0]:
            st.button("💬", key=f"sel_{chat['id']}", on_click=_set_active_chat, args=(chat["id"],))
        with cols[1]:
            st.text_input(" ", value=chat["title"], key=f"title_{chat['id']}",
                          label_visibility="collapsed", on_change=_rename_active_chat,
                          args=(f"title_{chat['id']}",))
        with cols[2]:
            st.button("🗑️", key=f"del_{chat['id']}", on_click=_delete_chat, args=(chat["id"],))
    st.button("➕ New chat", on_click=_new_chat)

# Main chat UI
st.title("🟢 RUNO Support Assistant (RAG)")
st.caption("Ask support questions. Answers use uploaded company documents when relevant.")

active = _get_active_chat()
for m in active["messages"]:
    if m["role"] != "system":
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

prompt = st.chat_input("Ask a support question…")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            reply = generate_reply(prompt)
            st.markdown(reply)
