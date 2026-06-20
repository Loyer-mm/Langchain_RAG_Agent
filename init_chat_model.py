from dotenv import load_dotenv
from env_utils import doublecheck_env 
from langchain.chat_models import init_chat_model
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_tavily import TavilySearch
from langchain_openai import OpenAIEmbeddings
import os
from langchain_huggingface import HuggingFaceEndpointEmbeddings

load_dotenv()
doublecheck_env(".env")

#尝试在langchain里调用deepseek
model=init_chat_model("deepseek-chat")

#huggingface的embedding模型
embeddings = HuggingFaceEndpointEmbeddings(model="BAAI/bge-m3")


'''
#调用硅基流动的embedding模型(已测试，不可行，硅基流动无法跳过openai的embedding接口认证，且无法直接调用其embedding模型）)
embeddings = OpenAIEmbeddings(
     model="Qwen/Qwen3-VL-Embedding-8B",  # 云端提供的高性能开源向量模型
     api_key=os.getenv("EMBEDDING_API_KEY"),
     base_url=os.getenv("EMBEDDING_API_BASE")
 )
'''


#调用Ollama本地部署的嵌入模型
#embeddings=OllamaEmbeddings(model="embeddinggemma:latest")

#矢量数据库
#vector_store=InMemoryVectorStore(embeddings) #固定rag。长期向量存储，适合全局使用、固定数据
