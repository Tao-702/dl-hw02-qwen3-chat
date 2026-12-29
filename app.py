"""RTX 3050 4GB 本地聊天窗口：Streamlit + Ollama + Qwen3 1.7B。

启动：python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
"""

import json

import requests
import streamlit as st

OLLAMA_API = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:1.7b"
SYSTEM_PROMPT = (
    "你是一名严谨、简洁的中文 AI 助手。优先使用简体中文回答。"
    "对于不确定的问题说明局限，编程问题尽量给出可执行示例。"
)

st.set_page_config(page_title="本地 AI 聊天", page_icon="💬", layout="centered")
st.title("本地 AI 聊天")
st.caption("Ollama + Qwen3 1.7B · 本机推理 · 无需云端 API Key")


def load_models():
    """从 Ollama 获取已下载的非 embedding 模型。"""
    resp = requests.get(f"{OLLAMA_API}/api/tags", timeout=8)
    resp.raise_for_status()
    entries = resp.json().get("models", [])
    names = [m.get("name") or m.get("model") for m in entries]
    return sorted(n for n in names if n and "embed" not in n.lower())


def generate_chunks(model, messages, *, context, max_tokens, thinking):
    """只流式显示最终回答；思考内容由 Ollama 放在单独字段。"""
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "stream": True,
        "think": thinking,
        "keep_alive": "5m",
        "options": {
            "num_ctx": context,
            "num_predict": max_tokens,
            "temperature": 0.7,
        },
    }
    with requests.post(
        f"{OLLAMA_API}/api/chat",
        json=payload,
        stream=True,
        timeout=(15, 600),
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                raise RuntimeError(obj["error"])
            content = obj.get("message", {}).get("content", "")
            if content:
                yield content


if "messages" not in st.session_state:
    st.session_state.messages = []

try:
    models = load_models()
except (requests.RequestException, ValueError) as error:
    st.error("连接不到 Ollama。本机 Ollama 服务可能尚未启动。")
    st.code("ollama --version\nollama list", language="powershell")
    with st.expander("错误详情"):
        st.text(str(error))
    st.stop()

if not models:
    st.warning("没有发现已安装的聊天模型，请先下载：")
    st.code("ollama pull qwen3:1.7b", language="powershell")
    st.stop()

with st.sidebar:
    st.header("模型设置")
    default = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
    model = st.selectbox("聊天模型", models, index=default)
    context = st.select_slider("上下文长度", options=[1024, 2048, 4096], value=2048)
    max_tokens = st.select_slider("单次生成 Token 上限", options=[128, 256, 512, 768, 1024], value=512)
    thinking = st.checkbox("启用思考模式（回答更慢）", value=False)
    st.caption("RTX 3050 4GB 建议先用 2048 上下文，并关闭思考模式。")
    if st.button("清空会话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.messages:
        st.download_button(
            "导出聊天记录（JSON）",
            data=json.dumps(st.session_state.messages, ensure_ascii=False, indent=2),
            file_name="chat_history.json",
            mime="application/json",
            use_container_width=True,
        )
    st.caption("记录只在当前网页会话中保存；需要长期保存请导出。")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("输入问题，按 Enter 发送")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            # 保留最近 6 轮对话，避免无限增长挤占上下文和显存。
            recent = st.session_state.messages[-12:]
            answer = st.write_stream(
                generate_chunks(
                    model,
                    recent,
                    context=context,
                    max_tokens=max_tokens,
                    thinking=thinking,
                )
            )
        except (requests.RequestException, ValueError, RuntimeError) as error:
            st.error(f"生成失败：{error}")
        else:
            if answer:
                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                st.warning("未得到回答。若开启了思考模式，请关闭后重试，或增加生成 Token 上限。")
