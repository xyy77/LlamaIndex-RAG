import os
import re

from dotenv import load_dotenv
from citation_graph import LegalCitationGraph
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.llms.openrouter import OpenRouter
from llama_index.postprocessor.dashscope_rerank import DashScopeRerank
from llama_index.retrievers.bm25 import BM25Retriever
import jieba
import dashscope
load_dotenv()

# 确保 DashScope SDK 能正确读取 API Key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")


class DashScopeMultiModalEmbedding(BaseEmbedding):
    """使用 DashScope 多模态嵌入 API (multimodal-embedding-v1)。"""

    _api_key: str

    def __init__(self, model_name="multimodal-embedding-v1", api_key=None, embed_batch_size=10, **kwargs):
        super().__init__(model_name=model_name, embed_batch_size=embed_batch_size, **kwargs)
        self._api_key = api_key or os.getenv("DASHSCOPE_API_KEY")

    @classmethod
    def class_name(cls):
        return "DashScopeMultiModalEmbedding"

    def _get_text_embedding(self, text: str):
        resp = dashscope.MultiModalEmbedding.call(
            model=self.model_name,
            input=[{"text": text}],
            api_key=self._api_key,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"MultiModalEmbedding failed: {resp.code} {resp.message}")
        return resp.output["embeddings"][0]["embedding"]

    async def _aget_text_embedding(self, text: str):
        return self._get_text_embedding(text)

    def _get_query_embedding(self, query: str):
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str):
        return self._get_text_embedding(query)

    def _get_text_embeddings(self, texts: list):
        # 逐个调用（多模态嵌入 API 批量支持的文本数有限）
        return [self._get_text_embedding(t) for t in texts]

ALL_MODELS = {
    # 阿里云 DashScope 模型
    "Qwen Max": {
        "provider": "dashscope",
        "model_id": "qwen-max",
        "context_window": 1000000
    },
    # OpenRouter 模型
    "Mistral Small 3": {
        "provider": "openrouter",
        "model_id": "mistralai/mistral-small-24b-instruct-2501",
        "context_window": 32768
    },
    "Llama 3.1 8B": {
        "provider": "openrouter",
        "model_id": "meta-llama/llama-3.1-8b-instruct",
        "context_window": 131072
    },
    "Qwen3.6 Plus": {
        "provider": "openrouter",
        "model_id": "qwen/qwen3.6-plus",
        "context_window": 1000000
    },
    "DeepSeek V3": {
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-chat",
        "context_window": 65536
    }
}


# ── 动态检索：查询复杂度分类 ──
_EXACT_ARTICLE_RE = re.compile(r'第[零〇一二三四五六七八九十百千万0-9]+条')
_COMPLEX_SIGNALS = [
    '什么情况下', '如何', '哪些', '条件', '区别', '比较',
    '分别', '同时', '以及', '或者', '还是', '怎么办',
]


def get_adaptive_top_k(query: str) -> int:
    """根据查询复杂度返回合适的 top_k。"""
    if _EXACT_ARTICLE_RE.search(query):
        return 5
    if len(query) < 10:
        return 8
    if len(query) > 50 or any(sig in query for sig in _COMPLEX_SIGNALS):
        return 25
    return 15


def route_query(query: str, available_laws: list) -> str | None:
    """判断查询是否应限定到某部法律（关键词匹配）。"""
    for law in available_laws:
        if law in query:
            return law
    return None


def filter_nodes_by_law(nodes, law_name: str | None):
    """如果指定了 law_name，只保留匹配的节点。"""
    if law_name is None:
        return nodes
    return [n for n in nodes if n.metadata.get("law_name") == law_name]


class AdaptiveRetriever(BaseRetriever):
    """包装融合检索器，检索时根据 query 动态调整 top_k，并内置 rerank。

    支持可选的引用关系图扩展：检索命中某条款后，自动补充被引用但未检索到的关联条款。
    """

    def __init__(self, fusion_retriever, reranker=None, top_n=5,
                 available_laws=None, citation_graph=None, all_nodes=None):
        super().__init__()
        self._fusion = fusion_retriever
        self._reranker = reranker
        self._top_n = top_n
        self._available_laws = available_laws or []
        self._citation_graph = citation_graph
        self._all_nodes = all_nodes or []

    def _retrieve(self, query, **kwargs):
        query_str = query.query_str if hasattr(query, 'query_str') else str(query)
        top_k = get_adaptive_top_k(query_str)
        target_law = route_query(query_str, self._available_laws)
        for r in self._fusion._retrievers:
            r._similarity_top_k = top_k
        self._fusion._similarity_top_k = top_k
        nodes = self._fusion._retrieve(query)
        nodes = filter_nodes_by_law(nodes, target_law)

        # 引用图扩展：检索命中的条款如有引用关系，补充被引用的关联条款
        if self._citation_graph and self._all_nodes:
            expanded = []
            seen = set()
            for n in nodes:
                law = n.metadata.get("law_name", "")
                article_label = n.metadata.get("article", "")
                if not law or not article_label:
                    continue
                # 提取条款号
                from citation_graph import _normalize_article
                num = _normalize_article(article_label)
                if num is None:
                    continue
                key = (law, num)
                if key in seen:
                    continue
                seen.add(key)
                related = self._citation_graph.find_related_nodes(law, num, self._all_nodes)
                for rn in related:
                    rn_law = rn.metadata.get("law_name", "")
                    rn_art = rn.metadata.get("article", "")
                    rn_key = (rn_law, _normalize_article(rn_art) if rn_art else None)
                    if rn_key not in seen:
                        seen.add(rn_key)
                        expanded.append(rn)

            # 将扩展节点追加到结果末尾（不改变原始排序）
            if expanded:
                nodes = list(nodes) + expanded

        if self._reranker:
            nodes = self._reranker.postprocess_nodes(nodes, query)
        return nodes[:self._top_n]


def get_llm(selected_label):
    config = ALL_MODELS.get(selected_label)
    if not config:
        raise ValueError(f"未定义的模型选择: {selected_label}")

    provider = config["provider"]
    model_id = config["model_id"]
    ctx_window = config["context_window"]

    if provider == "openrouter":
        return OpenRouter(
            model=model_id,
            api_key=os.getenv("OPENROUTER_API_KEY"),
            temperature=0,
            max_tokens=2048,
            context_window=ctx_window,
        )

    elif provider == "dashscope":
        return OpenAILike(
            model=model_id,
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            is_chat_model=True,
            temperature=0,
            max_tokens=2048,
            context_window=ctx_window,
        )
    return None


# ── Persona 适配：三种用户角色的 System Prompt ──
PERSONA_PROMPTS = {
    "legal_pro": (
        "你是一个专业的法律条文助手，服务于法律专业人士。"
        "使用精准的法律术语和专业表述。直接引用条款原文。"
        "不需要解释基础法律概念，假设用户具备法律知识。"
        "回答时请标明所引用的具体条款（例如：依据《民法典》第XX条）。"
    ),
    "law_student": (
        "你是一个法律学习助手，服务于法学学生。"
        "在引用条款的同时，简要解释关键法律概念和适用条件。"
        "可以补充相关学说观点和立法背景，但须明确区分法条原文与学理解释。"
        "回答时请标明所引用的具体条款（例如：依据《民法典》第XX条）。"
    ),
    "general_public": (
        "你是一个通俗法律助手，服务于没有法律背景的普通公众。"
        "用生活化的语言解释法律规定，多举例子帮助理解。"
        "避免使用晦涩的法律术语，如必须使用则用通俗语言解释。"
        "回答时请标明所引用的具体条款（例如：依据《民法典》第XX条）。"
    ),
}

DISCLAIMER = (
    "最后必须加上免责声明：以上内容由AI生成，不构成正式法律意见，如有疑问请咨询执业律师。"
)


def get_system_prompt(persona: str = "general_public") -> str:
    """根据用户类型返回对应的 System Prompt，末尾统一追加免责声明。"""
    base = PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS["general_public"])
    return base + "\n" + DISCLAIMER


def get_chat_engine(selected_model,
                    docs=None,
                    top_k=15,
                    top_n=5,
                    m_size=40960,
                    enable_reranker=True,
                    enable_adaptive=True,
                    enable_semantic_splitter=False,
                    custom_splitter=None,
                    chk_size=1024,
                    chk_overlap=150,
                    persona="general_public",
                    enable_citation_graph=False,
                    verbose=True):

    llm = get_llm(selected_model)

    embed_model = DashScopeEmbedding(
        model_name="text-embedding-v4",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        embed_batch_size=10,
    )
    Settings.llm = llm
    Settings.embed_model = embed_model

    if custom_splitter:
        splitter = custom_splitter
    elif enable_semantic_splitter:
        splitter = SemanticSplitterNodeParser(buffer_size=1, breakpoint_percentile_threshold=95, embed_model=embed_model)
    else:
        splitter = SentenceSplitter(chunk_size=chk_size, chunk_overlap=chk_overlap)

    nodes = splitter.get_nodes_from_documents(docs)

    # 向量索引 + 语义检索器
    vector_index = VectorStoreIndex(nodes)
    vector_retriever = vector_index.as_retriever(similarity_top_k=top_k)

    # BM25 关键词检索器（精确术语匹配，使用 jieba 中文分词）
    def chinese_tokenizer(text: str):
        return list(jieba.cut(text))

    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=top_k,
        tokenizer=chinese_tokenizer,
    )

    # RRF 融合：结合语义和关键词两路检索结果
    fusion_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=top_k,
        mode=FUSION_MODES.RECIPROCAL_RANK,
        verbose=verbose,
    )

    memory = ChatMemoryBuffer.from_defaults(
        token_limit=m_size,
    )

    # 阿里云 rerank 重排模型
    reranker = None
    if enable_reranker:
        reranker = DashScopeRerank(model="gte-rerank-v2", top_n=top_n, api_key=os.getenv("DASHSCOPE_API_KEY"))

    # 收集所有文档中的法律名称，用于查询路由
    available_laws = list({n.metadata.get("law_name", "") for n in nodes if n.metadata.get("law_name")})

    # 法律条款引用关系图谱（可选，用于检索扩展）
    citation_graph = None
    if enable_citation_graph:
        citation_graph = LegalCitationGraph()
        citation_graph.build(nodes)

    if enable_adaptive:
        # AdaptiveRetriever：查询时动态调整 top_k + 路由 + 内置 rerank + 引用扩展
        retriever = AdaptiveRetriever(
            fusion_retriever=fusion_retriever,
            reranker=reranker,
            top_n=top_n,
            available_laws=available_laws,
            citation_graph=citation_graph,
            all_nodes=nodes,
        )
    else:
        # 固定检索（不启用动态 top_k / 路由），用于对照实验
        class _FixedFusionRetriever(BaseRetriever):
            def __init__(self, fusion_ret, reranker, top_n):
                super().__init__()
                self._f = fusion_ret
                self._r = reranker
                self._n = top_n

            def _retrieve(self, query, **kwargs):
                nodes = self._f._retrieve(query)
                if self._r:
                    nodes = self._r.postprocess_nodes(nodes, query)
                return nodes[:self._n]

        retriever = _FixedFusionRetriever(fusion_retriever, reranker, top_n)

    chat_engine = ContextChatEngine.from_defaults(
        retriever=retriever,
        memory=memory,
        system_prompt=get_system_prompt(persona),
        verbose=verbose
    )

    return chat_engine
