from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_tavily import TavilySearch
from langchain_core.vectorstores import InMemoryVectorStore
from init_chat_model import embeddings, model


def web_rag(query: str, max_results: int = 5):
    tavily = TavilySearch(max_results=max_results)
    raw = tavily.invoke({"query": query})
    results = raw.get("results", [])

    docs = []
    for r in results:
        try:
            loader = WebBaseLoader(r["url"])
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = r["url"]
                d.metadata["title"] = r.get("title", "")
            docs.extend(loaded)
        except Exception as e:
            print(f"[WARN] Skip {r['url']} ({e})")

    if not docs:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    splits = splitter.split_documents(docs)

    vectorstore = InMemoryVectorStore.from_documents(
        splits, embedding=embeddings
    )

    retrieved = vectorstore.similarity_search(query, k=5)

    context = "\n\n".join(
        f"{d.metadata['source']}\n{d.page_content[:800]}"
        for d in retrieved
    )

    answer = model.invoke(
        f"基于以下资料回答问题，并标注来源链接：\n\n{context}\n\n问题：{query}"
    ).content

    sources = [{"title": r.get("title", ""), "url": r.get("url", "")} for r in results]

    return {"answer": answer, "sources": sources}
