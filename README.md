# 📚 Web RAG 文献智能体

基于 **Tavily Search + arXiv + RAG + LangChain Agent** 的个人研究助理，支持学术论文检索与网络新闻搜索，提供带来源标注的智能问答服务。

## 🏗️ 项目架构

本项目采用 **双层 Agent 架构**，主 Agent 调用 RAG Agent，RAG Agent 内部统一调度 arXiv 论文检索与 Tavily 网页搜索：

```
用户输入
  └─► Main Agent (信息架构师)
        └─► call_rag_agent (Tool)
              └─► RAG Agent (学习助手)
                    └─► unified_rag (Tool)
                          ├─► arxiv_rag  (论文检索优先)
                          └─► web_rag    (网页搜索兜底)
```

## 📁 项目结构

```
Langchain_RAG_Agent/
├── app1.py              # 主应用入口 (Streamlit Web UI)
├── app.py               # 单轮对话版本 (无多轮记忆)
├── app2.py              # 多轮对话 + 双栏布局版本
├── init_chat_model.py   # LLM 与 Embedding 模型初始化
├── env_utils.py         # 环境变量检查与依赖校验工具
├── .env                 # API 密钥配置文件
├── agents/
│   ├── main_agent.py    # 主 Agent：信息架构师，调度 RAG Agent
│   └── rag_agent.py     # RAG Agent：统一调度 arXiv / Web 检索
│   └── __init__.py
├── rag/
│   ├── arxiv_rag.py     # arXiv 论文 RAG：下载 PDF → 分块 → 向量化 → 检索问答
│   ├── web_rag.py       # Web RAG：Tavily 搜索 → 加载网页 → 分块 → 向量化 → 检索问答
│   └── __init__.py
├── utils/
│   ├── pdf_utils.py     # PDF 处理工具函数
│   └── __init__.py
```

## 🔑 核心模块说明

### `app1.py` — 主应用（本项目以该文件为准）

Streamlit Web 应用，提供聊天式交互界面：
- 基于 `st.chat_message` 的多轮对话 UI
- 左侧聊天区 + 右侧实时文献推荐区（7:3 布局）
- 流式输出 Agent 回答，打字机式实时渲染
- 检索到的文献/新闻在右侧动态展示
- 通过 `thread_id` 实现多轮对话记忆

### `init_chat_model.py` — 模型初始化

| 配置项 | 当前设置 | 说明 |
|--------|---------|------|
| LLM | `deepseek-chat` | 通过 LangChain `init_chat_model` 调用 DeepSeek API |
| Embedding | `BAAI/bge-m3` | HuggingFace Endpoint Embeddings，高性能中文/多语言向量模型 |
| Vector Store | `InMemoryVectorStore` | 内存向量库，按检索任务临时构建 |

### `agents/main_agent.py` — 主 Agent

- **角色**：高级信息架构师
- **工具**：`call_rag_agent` — 委托 RAG Agent 进行检索
- **职责**：整理 RAG Agent 返回的内容、总结归纳、标注来源链接

### `agents/rag_agent.py` — RAG Agent

- **角色**：学习助手
- **工具**：`unified_rag` — 统一检索工具
- **检索策略**：优先 arXiv 论文检索，若无结果则转向 Tavily 网页搜索
- **规则**：禁止凭空作答，必须基于检索资料回答并标注来源

### `rag/arxiv_rag.py` — arXiv 论文检索

检索流程：
1. 使用 `arxiv.Search` 搜索相关论文（默认 top 3）
2. 下载 PDF → `PyPDFLoader` 加载 → `RecursiveCharacterTextSplitter` 分块
3. 构建 `InMemoryVectorStore` → `similarity_search` 语义检索 top 5
4. LLM 基于检索内容生成回答，标注 arXiv 链接

### `rag/web_rag.py` — 网页检索

检索流程：
1. 使用 `TavilySearch` 搜索相关网页（默认 top 5）
2. `WebBaseLoader` 加载网页内容 → 分块 → 向量化
3. 语义检索 top 5 → LLM 生成回答，标注来源链接

## ⚙️ 环境配置

### 必需的 API 密钥

在 `.env` 文件中配置以下密钥：

```env
# DeepSeek LLM API
DEEPSEEK_API_KEY=sk-your-key-here
DEEPSEEK_API_BASE=https://api.deepseek.com/v1

# Tavily 网页搜索 API
TAVILY_API_KEY=tvly-dev-your-key-here

# HuggingFace Embedding 模型
HUGGINGFACEHUB_API_TOKEN=hf_your-token-here
HUGGINGFACE_MODEL=https://router.huggingface.co/hf-inference/models/BAAI/bge-m3/pipeline/sentence-similarity

# LangSmith 追踪与评估（可选）
LANGSMITH_API_KEY=lsv2_your-key-here
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=your-project-name
```

### 获取 API 密钥

| 服务 | 获取地址 |
|------|---------|
| DeepSeek | https://platform.deepseek.com/ |
| Tavily | https://tavily.com/ |
| HuggingFace | https://huggingface.co/settings/tokens |
| LangSmith | https://smith.langchain.com/ |

## 📦 安装依赖

```bash
# 核心依赖
pip install streamlit
pip install langchain langchain-core langchain-community
pip install langchain-ollama langchain-openai langchain-huggingface langchain-tavily
pip install langchain-text-splitters
pip install python-dotenv packaging arxiv

# Embedding 相关
pip install huggingface_hub

# PDF 加载
pip install pypdf
```

## 🚀 运行方式

```bash
# 确保 .env 文件已配置好 API 密钥
cd Langchain_RAG_Agent

# 启动 Streamlit 应用（以 app1.py 为准）
streamlit run app1.py
```

启动后浏览器将自动打开 Web 界面，即可开始使用。

## 💡 使用示例

在聊天框中输入问题，例如：

- **论文检索**：`What is Task Decomposition?` — 系统优先从 arXiv 搜索相关论文
- **新闻搜索**：`最近有哪些 AI 领域的重大新闻？` — 系统通过 Tavily 搜索网络资讯
- **学术调研**：`LLM 在推理任务上的最新进展` — 综合论文与网页资源给出回答

所有回答均标注来源链接，右侧面板实时展示检索到的文献推荐。

## 🔧 技术栈

| 类别 | 技术 |
|------|------|
| Web UI | Streamlit |
| LLM | DeepSeek Chat (API) |
| Embedding | BAAI/bge-m3 (HuggingFace Endpoint) |
| 向量存储 | LangChain InMemoryVectorStore |
| 论文检索 | arxiv Python SDK + PyPDFLoader |
| 网页搜索 | Tavily Search API + WebBaseLoader |
| Agent 框架 | LangChain Agent (create_agent) |
| 文本分块 | RecursiveCharacterTextSplitter |
| 追踪评估 | LangSmith (可选) |

## 📌 注意事项

1. **Embedding 模型**：当前使用 HuggingFace Endpoint 的 `BAAI/bge-m3`，也可切换为 Ollama 本地模型（`init_chat_model.py` 中有注释说明）
2. **向量存储**：采用 `InMemoryVectorStore`，每次检索任务临时构建，不持久化。适合动态检索场景
3. **API 密钥安全**：请勿将 `.env` 文件提交到公开仓库，建议使用 `.gitignore` 排除
4. **网络依赖**：arXiv PDF 下载与 Tavily 搜索均需要网络连接
5. **流式输出**：`app1.py` 使用 LangGraph `.stream()` 流式接口，实时展示 Agent 思考过程

## 📄 License

本项目仅供学习与研究使用。
