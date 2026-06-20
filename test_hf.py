import os
from dotenv import load_dotenv
load_dotenv()

print("HUGGINGFACEHUB_API_TOKEN 是否加载:", bool(os.getenv("HUGGINGFACEHUB_API_TOKEN")))

from langchain_huggingface import HuggingFaceEndpointEmbeddings
embeddings = HuggingFaceEndpointEmbeddings(model="BAAI/bge-m3")
vec = embeddings.embed_query("hello")
print("✅ 成功，向量长度:", len(vec))