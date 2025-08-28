from __future__ import annotations
import os
import time
import uuid
from typing import List, Dict, Any

import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

HISTORY_LIMIT = 10          
DEFAULT_MODEL = "gpt-4o-mini"  
DEFAULT_SYS_PROMPT = (
    "You are RUNO's helpful AI assistant. "
    "You can respond with text, clickable links (markdown [title](url)), and embed images using markdown ![alt](url). "
    "If a user asks for an image, either provide a relevant image link or explicitly generate one if supported."
)
Chat = Dict[str, Any]  
Message = Dict[str, str]


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
def _init_state():
    if "client" not in st.session_state:
        st.session_state.client = None
    if "api_key" not in st.session_state:
        st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")
    if "model" not in st.session_state:
        st.session_state.model = DEFAULT_MODEL
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.4
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = DEFAULT_SYS_PROMPT

    if "histories" not in st.session_state:
        st.session_state.histories: List[Chat] = []

    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = None

    if st.session_state.active_chat_id is None:
        _new_chat(title="New chat")


def _new_chat(title: str = "New chat") -> None:
    chat_id = str(uuid.uuid4())
    st.session_state.histories.insert(0, {  # insert at top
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


def _trim_context(messages: List[Message], max_tokens_est: int = 6000) -> List[Message]:
    """Very rough trimming by number of messages (heuristic). Keeps system + last ~30 messages."""
    system_msgs = [m for m in messages if m["role"] == "system"]
    chat_msgs = [m for m in messages if m["role"] != "system"]
    trimmed = system_msgs[:1] + chat_msgs[-30:]
    return trimmed


def generate_reply(user_text: str) -> str:
    client = _ensure_client()
    if client is None:
        return "⚠️ Please set your OpenAI API key in the sidebar."

    chat = _get_active_chat()

    chat["messages"].append({"role": "user", "content": user_text})

    prepared = _trim_context(chat["messages"])

    try:
        resp = client.responses.create(
            model=st.session_state.model,
            temperature=0,
            input=[{"role": m["role"], "content": m["content"]} for m in prepared],
        )
        out = resp.output_text or "(no response)"
    except Exception as e:
        out = f"Error: {e}"

    chat["messages"].append({"role": "assistant", "content": out})

    if chat.get("title", "").strip().lower() in {"new chat", "untitled", ""}:
        first_user = next((m["content"] for m in chat["messages"] if m["role"] == "user"), "New chat")
        _rename_active_chat(first_user[:40])

    return out



_st_logo = "RUNO Chat"
st.set_page_config(page_title="RUNO Chat", page_icon="🟢", layout="centered")
_init_state()

# Sidebar controls
with st.sidebar:
    st.markdown("### 🟢 RUNO Chat Settings")
    api_key_in = st.text_input("OpenAI API Key", value=st.session_state.api_key, type="password")
    if api_key_in != st.session_state.api_key:
        st.session_state.api_key = api_key_in
        st.session_state.client = None  # reset client

    st.selectbox(
        "Model",
        options=[
            "gpt-4o-mini",
            "gpt-4.1-mini",
            "gpt-4o",
            "gpt-4.1",
        ],
        key="model",
    )

    with st.expander("System Prompt"):
        st.text_area("Prompt", key="system_prompt", height=120)
        if st.button("Apply to Active Chat"):
            chat = _get_active_chat()
            sys_idx = next((i for i, m in enumerate(chat["messages"]) if m["role"] == "system"), None)
            if sys_idx is None:
                chat["messages"].insert(0, {"role": "system", "content": st.session_state.system_prompt})
            else:
                chat["messages"][sys_idx] = {"role": "system", "content": st.session_state.system_prompt}
            st.success("Applied.")

    st.markdown("---")
    st.markdown("#### Conversations (max 10)")

    for chat in list(st.session_state.histories):
        is_active = chat["id"] == st.session_state.active_chat_id
        cols = st.columns([0.1, 0.7, 0.2])
        with cols[0]:
            st.button("💬", key=f"sel_{chat['id']}", on_click=_set_active_chat, args=(chat["id"],), use_container_width=True)
        with cols[1]:
            st.text_input(
                " ",
                value=chat["title"],
                key=f"title_{chat['id']}",
                label_visibility="collapsed",
                on_change=_rename_active_chat,
                args=(f"title_{chat['id']}",)  
            )

        with cols[2]:
            st.button("🗑️", key=f"del_{chat['id']}", on_click=_delete_chat, args=(chat["id"],), use_container_width=True)

    st.button("➕ New chat", on_click=_new_chat, use_container_width=True)


st.title(_st_logo)

active = _get_active_chat()

for m in active["messages"]:
    if m["role"] == "system":
        continue
    with st.chat_message(m["role"]):
        st.markdown(m["content"])    

prompt = st.chat_input("Ask anything…")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            reply = generate_reply(prompt)
            st.markdown(reply)


