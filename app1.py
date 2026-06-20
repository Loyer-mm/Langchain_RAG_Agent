# file: app.py
import streamlit as st
from agents.main_agent import main_agent
import json

# ========================
# 页面基础配置
# ========================
st.set_page_config(
    page_title="文献大模型",
    page_icon="📚",
    layout="centered"
)

st.title("📚 文献大模型 ")
#st.caption("基于 RAG + LLM 的校园智能助手")
st.caption("基于 Tavily Search + RAG + LangChain Agent 的个人研究助理")
st.markdown("---")

# ========================
# UI 组件
# ========================
def user_bubble(text: str):
    st.markdown(
        f"""
        <div style="
            background-color:#DCF8C6;
            padding:12px;
            border-radius:12px;
            margin:8px 0;
            text-align:right;
        ">
        👤 <b>你</b><br>{text}
        </div>
        """,
        unsafe_allow_html=True
    )


def ai_bubble(text: str):
    st.markdown(
        f"""
        <div style="
            background-color:#F1F0F0;
            padding:12px;
            border-radius:12px;
            margin:8px 0;
        ">
        🤖 <b>智能体</b><br>{text}
        </div>
        """,
        unsafe_allow_html=True
    )


# ========================
# 用户输入
# ========================
user_input = st.text_input(
    "请输入你的问题",
    placeholder="例如：What is Task Decomposition?",
)

# ========================
# 提交逻辑
# ========================

if st.button("🚀 提交") and user_input:

    user_bubble(user_input)

    answer_placeholder = st.empty()
    final_answer = ""
    sources = []

    with st.spinner("🤖 智能体正在检索文献并生成回答..."):

        for event in main_agent.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            stream_mode="values",
        ):
            if "messages" in event:
                last_message = event["messages"][-1]
                if hasattr(last_message, "content") and last_message.content:
                    final_answer = last_message.content
                    answer_placeholder.markdown(
                        f"""
                        <div style="background-color:#F1F0F0;padding:12px;border-radius:12px;">
                        🤖 <b>智能体</b><br>{final_answer}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

    # ========================
    # 📎 参考来源展示（只在有 sources 时显示）
    # ========================
    if "http" in final_answer:
        st.markdown("### 📎 参考来源")
        st.markdown(final_answer)
