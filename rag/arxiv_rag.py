import arxiv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from init_chat_model import embeddings, model
import tempfile
import os


def arxiv_rag(query: str, max_results: int = 3):
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    docs = []
    sources = []

    for result in search.results():
        pdf_url = result.pdf_url
        title = result.title

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                pdf_path = os.path.join(tmpdir, "paper.pdf")
                result.download_pdf(filename=pdf_path)

                loader = PyPDFLoader(pdf_path)
                loaded = loader.load()
                for d in loaded:
                    d.metadata["source"] = pdf_url
                    d.metadata["title"] = title
                docs.extend(loaded)

            sources.append({
                "title": title,
                "url": pdf_url
            })

        except Exception as e:
            print(f"[WARN] arXiv PDF failed: {title} ({e})")

    if not docs:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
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
        f"基于以下论文内容回答问题，并标注 arXiv 链接：\n\n{context}\n\n问题：{query}"
    ).content

    return {"answer": answer, "sources": sources}
