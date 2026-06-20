from langchain.tools import tool
from rag.web_rag import web_rag
from rag.arxiv_rag import arxiv_rag
from langchain.agents import create_agent
from init_chat_model import model


@tool
def unified_rag(query: str):
    """
    优先 arXiv，其次 Web
    """
    arxiv_result = arxiv_rag(query)
    if arxiv_result:
        return arxiv_result

    web_result = web_rag(query)
    if web_result:
        return web_result

    return {"answer": "未检索到可靠资料。", "sources": []}


prompt = """
你是一个学习助手 RAG Agent。
你的任务是：**必须调用 unified_rag 获取资料后再回答**。
如果你用户输入问题是有关新闻的检索，请调用 unified_rag（内部的web_result） 获取相关新闻。
如果用户输入问题是有关论文的检索，请调用 unified_rag（内部的arxiv_result） 获取论文资料。
无论是论文资料还是相关新闻，请回答用户问题，并标注来源链接。
禁止凭空作答。
"""

rag_agent = create_agent(
    model=model,
    tools=[unified_rag],
    system_prompt=prompt
)
