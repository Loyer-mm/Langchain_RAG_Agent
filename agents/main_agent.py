from langchain.tools import tool
from agents.rag_agent import rag_agent
from langchain.agents import create_agent
from init_chat_model import model


@tool
def call_rag_agent(query: str):
    """
    调用 RAG Agent进行检索。
    """
    result = rag_agent.invoke({
        "messages": [{"role": "user", "content": query}]
    })
    return result["messages"][-1].content


main_prompt = """
你是高级信息架构师。
必须调用 call_rag_agent。
整理内容、总结、给出来源，并标注链接。
"""

main_agent = create_agent(
    model=model,
    tools=[call_rag_agent],
    system_prompt=main_prompt
)
