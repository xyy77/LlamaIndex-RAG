"""四组检索策略对比评测：A-纯向量 / B-混合检索 / C-混合+改写 / D-条件改写

评估体系包含两套指标：
  - 自研指标：Recall@5 / MRR / Hit Rate（条款号匹配 + 文本重叠 + 滑动窗口）
  - RAGAS 风格指标（基于 RAGAS 论文方法论，LLM-as-Judge 实现）：
    context_recall / context_precision / faithfulness / answer_relevancy

条件式改写（D 组）：先检索→评分→仅在相关性低于阈值时改写重检，
借鉴 Legal_Assistant 的 Retrieve-Score-Rewrite 循环。
"""
import os, re, time, json
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, Settings, VectorStoreIndex
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.postprocessor.dashscope_rerank import DashScopeRerank
from llama_index.retrievers.bm25 import BM25Retriever
import jieba
import pandas as pd
load_dotenv()

from utils import get_llm, ALL_MODELS, get_chat_engine
from legal_chunker import LegalArticleSplitter

# ── 配置 ──
DATASET_PATH = "datasets/legal_dataset.json"
DOCS_DIR = "Files/legal"
EVAL_MODEL = "Qwen Max"
GEN_MODEL = "Qwen Max"
TOP_K = 15
TOP_N = 5
RAGAS_SAMPLE_RATE = 1   # 1=全量 / 2=隔一个 / 3=每三个取一个（控制 LLM 评估成本）

# ── 条款号提取与规范化 ──
_ARTICLE_RE = re.compile(r'第[零〇一二三四五六七八九十百千万0-9]+条')

_CN_NUM = {
    '零': 0, '〇': 0, '一': 1, '二': 2, '三': 3, '四': 4,
    '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
    '十': 10, '百': 100, '千': 1000, '万': 10000,
}


def _cn_to_int(cn: str) -> int:
    """中文数字转阿拉伯数字：'七百二十五' → 725"""
    total = 0
    cur = 0
    for ch in cn:
        n = _CN_NUM[ch]
        if n >= 10:
            if cur == 0:
                cur = 1
            total += cur * n
            cur = 0
        else:
            cur = n
    return total + cur


def _normalize_article(art: str) -> str:
    """将条款号统一为阿拉伯数字格式：'第七百二十五条' → '第725条'"""
    inner = art[1:-1]  # 去掉 '第' 和 '条'
    if inner.isdigit():
        return art
    return f'第{_cn_to_int(inner)}条'


def extract_articles(text: str, normalize: bool = True) -> set:
    raw = set(_ARTICLE_RE.findall(text))
    if normalize:
        return {_normalize_article(a) for a in raw}
    return raw


def compute_retrieval_metrics(retrieved_nodes, reference_contexts, k=5):
    """计算 Recall@K, MRR, Hit Rate。

    匹配策略（按优先级）：
    1. 从 reference_contexts 提取条款号 → 在节点文本中搜索该条款号
    2. 回退：滑动窗口文本重叠匹配
    """
    ref_articles = set()
    for ctx in reference_contexts:
        ref_articles |= extract_articles(ctx)

    top_nodes = retrieved_nodes[:k]
    # 预提取每个节点的规范化条款号（全文搜索）
    node_articles_list = []
    node_texts = []
    for n in top_nodes:
        try:
            txt = n.get_content()
        except Exception:
            txt = str(n)
        node_texts.append(txt)
        node_articles_list.append(extract_articles(txt))  # normalize=True 转阿拉伯数字

    total_relevant = len(ref_articles) if ref_articles else len(reference_contexts)

    # 统计每个参考上下文是否被命中
    matched = 0
    first_rank = 0

    for ctx in reference_contexts:
        ctx_arts = extract_articles(ctx)
        ctx_hit = False
        for rank, (nt, node_arts) in enumerate(zip(node_texts, node_articles_list), start=1):
            # 策略 1：规范化条款号匹配
            if ctx_arts and node_arts and (ctx_arts & node_arts):
                ctx_hit = True
            # 策略 2：原始文本包含匹配
            elif ctx_arts and any(art in nt for art in ctx_arts):
                ctx_hit = True
            # 策略 3：滑动窗口文本重叠（无条款号时）
            elif not ctx_arts:
                ctx_clean = ctx.replace("　", "").replace(" ", "")
                node_clean = nt.replace("　", "").replace(" ", "")
                for i in range(0, max(len(ctx_clean) - 20, 1), 20):
                    window = ctx_clean[i:i + 30]
                    if len(window) >= 10 and window in node_clean:
                        ctx_hit = True
                        break
            if ctx_hit:
                if first_rank == 0:
                    first_rank = rank
                matched += 1
                break

    recall = min(matched, total_relevant) / max(total_relevant, 1)
    mrr = 1.0 / first_rank if first_rank > 0 else 0.0
    hit_rate = 1.0 if first_rank > 0 else 0.0

    return {
        "Recall@5": recall,
        "MRR": mrr,
        "Hit Rate@5": hit_rate,
        "matched": matched,
        "total_relevant": total_relevant,
    }


# ═══════════════════════════════════════════════════════════════════
# RAGAS 风格评估指标（基于 RAGAS 论文方法论，LLM-as-Judge 实现）
# 参考: https://arxiv.org/abs/2309.15217
# ═══════════════════════════════════════════════════════════════════

_RAGAS_CONTEXT_RECALL_PROMPT = (
    "你是一个法律信息检索评估专家。请判断以下「参考答案」中的信息能否从「检索到的上下文」中得出。\n\n"
    "参考答案：\n{reference}\n\n"
    "检索到的上下文：\n{contexts}\n\n"
    "请逐个检查参考答案中的每个句子，判断其是否能从检索到的上下文中找到依据。\n"
    "只输出一个 0 到 1 之间的小数，表示能从上下文中找到依据的句子比例。\n"
    "例如：0.75 表示 75% 的句子可以从上下文中找到依据。\n"
    "只输出数字，不要任何解释："
)

_RAGAS_CONTEXT_PRECISION_PROMPT = (
    "你是一个法律信息检索评估专家。请判断以下「检索到的上下文」是否与「问题」相关。\n\n"
    "问题：{question}\n"
    "上下文（按排名顺序，越靠前排名越高）：\n{contexts}\n\n"
    "对每个上下文，判断其是否与问题相关（1=相关，0=不相关）。\n"
    "输出格式：用逗号分隔的 0 和 1，例如：1,1,0,1,0\n"
    "只输出数字和逗号，不要任何解释："
)

_RAGAS_FAITHFULNESS_PROMPT = (
    "你是一个法律回答忠实度评估专家。请判断以下「生成的回答」中的每个陈述是否能从「检索到的上下文」中推断出来。\n\n"
    "生成的回答：\n{answer}\n\n"
    "检索到的上下文：\n{contexts}\n\n"
    "请将回答拆分为独立的陈述/主张，对每个主张判断其是否能从上下文中推断出来。\n"
    "输出格式：用逗号分隔的 0 和 1，例如：1,1,0 表示 3 个主张中 2 个可推断、1 个不可推断。\n"
    "如果回答只有免责声明等非实质内容，输出 0。\n"
    "只输出数字和逗号，不要任何解释："
)

_RAGAS_ANSWER_RELEVANCY_PROMPT = (
    "你是一个法律回答相关性评估专家。请评估以下「生成的回答」是否紧扣「原始问题」。\n\n"
    "原始问题：{question}\n"
    "生成的回答：\n{answer}\n\n"
    "评分标准：\n"
    "1.0 - 回答完全切题，所有内容都在回答问题\n"
    "0.7 - 回答基本切题，但包含少量无关内容\n"
    "0.4 - 回答部分切题，有较多偏离\n"
    "0.0 - 回答完全不切题\n\n"
    "只输出一个 0 到 1 之间的小数："
)


def _parse_score(text: str) -> float | None:
    """从 LLM 输出中提取浮点数分数。"""
    nums = re.findall(r'[\d.]+', text)
    if not nums:
        return None
    score = float(nums[0])
    return min(max(score, 0.0), 1.0)


def _parse_scores(text: str, expected_len: int) -> list[float | None]:
    """从 LLM 输出中提取逗号分隔的 0/1 列表。"""
    nums = re.findall(r'[01]', text)
    if not nums:
        return [None] * expected_len
    return [float(n) for n in nums[:expected_len]]


def _retrieved_contexts_str(nodes, max_chars: int = 3000) -> str:
    """将检索节点格式化为编号文本供 LLM 评估。"""
    parts = []
    total = 0
    for i, n in enumerate(nodes, 1):
        try:
            txt = n.get_content()
        except Exception:
            txt = str(n)
        entry = txt[:500]
        parts.append(f"[{i}] {entry}")
        total += len(entry)
        if total >= max_chars:
            break
    return "\n\n".join(parts)


def ragas_context_recall(llm, reference_answer: str, retrieved_nodes) -> float | None:
    """RAGAS context_recall: 参考答案中可归因于检索上下文的比例。

    论文定义：给定参考答案的每个句子，判断能否从检索到的上下文中找到依据。
    实现：LLM 评估参考答案→上下文的覆盖率，返回 0~1 分数。
    """
    if not reference_answer or not retrieved_nodes:
        return None
    try:
        ctx_str = _retrieved_contexts_str(retrieved_nodes)
        prompt = _RAGAS_CONTEXT_RECALL_PROMPT.format(
            reference=reference_answer[:1000],
            contexts=ctx_str,
        )
        resp = llm.complete(prompt)
        return _parse_score(resp.text)
    except Exception:
        return None


def ragas_context_precision(llm, question: str, retrieved_nodes) -> float | None:
    """RAGAS context_precision: 检索结果中相关上下文的排名加权精度。

    论文定义：context_precision@k = Σ(relevant_i × precision@i) / total_relevant
    实现：LLM 为每个节点打分（1/0），按排名位置加权平均。
    """
    if not question or len(retrieved_nodes) < 1:
        return None
    try:
        ctx_str = _retrieved_contexts_str(retrieved_nodes)
        prompt = _RAGAS_CONTEXT_PRECISION_PROMPT.format(
            question=question,
            contexts=ctx_str,
        )
        resp = llm.complete(prompt)
        scores = _parse_scores(resp.text, len(retrieved_nodes))
        # 按排名位置加权：precision@i = (前 i 个中相关的数量) / i
        relevant_count = 0
        weighted_sum = 0.0
        total_relevant = sum(1 for s in scores if s == 1.0)
        for i, s in enumerate(scores, 1):
            if s == 1.0:
                relevant_count += 1
            weighted_sum += (relevant_count / i) if s == 1.0 else 0
        if total_relevant == 0:
            return 0.0
        return weighted_sum / total_relevant
    except Exception:
        return None


def ragas_faithfulness(llm, generated_answer: str, retrieved_nodes) -> float | None:
    """RAGAS faithfulness: 生成回答中可从检索上下文推断的陈述比例。

    论文定义：提取回答中的原子陈述，逐一判断是否可从上下文推断。
    实现：LLM 提取主张并逐条打分（1/0），返回可推断比例。
    """
    if not generated_answer or not retrieved_nodes:
        return None
    try:
        ctx_str = _retrieved_contexts_str(retrieved_nodes)
        prompt = _RAGAS_FAITHFULNESS_PROMPT.format(
            answer=generated_answer[:1200],
            contexts=ctx_str,
        )
        resp = llm.complete(prompt)
        scores = _parse_scores(resp.text, expected_len=10)
        valid = [s for s in scores if s is not None]
        if not valid:
            return None
        return sum(valid) / len(valid)
    except Exception:
        return None


def ragas_answer_relevancy(llm, question: str, generated_answer: str) -> float | None:
    """RAGAS answer_relevancy: 生成回答与问题的相关程度。

    论文定义：逆向生成问题，计算与原问题的语义相似度。
    简化实现：LLM 直接评判回答是否切题（基于 RAGAS 的评估理念）。
    """
    if not question or not generated_answer:
        return None
    try:
        prompt = _RAGAS_ANSWER_RELEVANCY_PROMPT.format(
            question=question,
            answer=generated_answer[:1200],
        )
        resp = llm.complete(prompt)
        return _parse_score(resp.text)
    except Exception:
        return None


def compute_all_ragas_metrics(llm, query: str, reference_answer: str,
                               generated_answer: str, retrieved_nodes) -> dict:
    """一次性计算全部 4 个 RAGAS 指标。"""
    return {
        "ragas_context_recall": ragas_context_recall(llm, reference_answer, retrieved_nodes),
        "ragas_context_precision": ragas_context_precision(llm, query, retrieved_nodes),
        "ragas_faithfulness": ragas_faithfulness(llm, generated_answer, retrieved_nodes),
        "ragas_answer_relevancy": ragas_answer_relevancy(llm, query, generated_answer),
    }

# ── 查询改写 ──
REWRITE_PROMPT = (
    "你是一个法律检索查询优化器。将用户的口语化问题改写为更适合法律条文检索的查询语句。\n"
    "要求：\n"
    "1. 补充可能涉及的法律名称（民法典、劳动合同法、刑法、劳动法、消费者权益保护法等）\n"
    "2. 补充正式的法律术语和条款关键词\n"
    "3. 保持原问题的核心意图不变\n"
    "4. 只输出改写后的查询，不要任何解释\n\n"
    "原始问题：{query}\n"
    "改写后的查询："
)


def rewrite_query(llm, query: str) -> str:
    resp = llm.complete(REWRITE_PROMPT.format(query=query))
    return resp.text.strip()


# ── 引擎构建 ──
def build_engine_baseline(docs, llm, embed_model):
    """实验 A：纯向量检索，无 BM25，无 RRF，无 Reranker。"""
    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=150)
    nodes = splitter.get_nodes_from_documents(docs)
    vector_index = VectorStoreIndex(nodes, embed_model=embed_model)
    vector_retriever = vector_index.as_retriever(similarity_top_k=TOP_N)

    memory = ChatMemoryBuffer.from_defaults(token_limit=50000)
    system_prompt = (
        "你是一个专业的法律条文助手。"
        "你必须严格依据提供的法律条款内容回答，不得编造任何法律条文。"
        "如果检索到的条款不能完全回答用户问题，请明确说明。"
        "回答时请标明所引用的具体条款（例如：依据《民法典》第XX条）。"
    )
    return ContextChatEngine.from_defaults(
        retriever=vector_retriever, memory=memory,
        system_prompt=system_prompt, llm=llm, verbose=False,
    )


def build_engine_hybrid(docs):
    """实验 B：Vector + BM25 + RRF + Reranker，固定 top_k。"""
    return get_chat_engine(
        GEN_MODEL, docs=docs,
        top_k=TOP_K, top_n=TOP_N,
        enable_reranker=True, enable_adaptive=False,
        verbose=False,
    )


def build_engine_hybrid_rewrite(docs):
    """实验 C：同 B（检索前由外部调用 rewrite_query）。"""
    return build_engine_hybrid(docs)


def build_engine_conditional_rewrite(docs):
    """实验 D：条件式改写（先检索→评分→不够才改写），同 B 的引擎。"""
    return build_engine_hybrid(docs)


# ── 条件式查询改写 ──
RELEVANCE_THRESHOLD = 0.6


def score_retrieval_relevance(llm, query: str, nodes) -> float:
    """对检索结果快速评分，判断是否需要改写重检。

    优先用 reranker 自带分数（如果有），否则用 LLM 快速判断（<50 token）。
    """
    if nodes and hasattr(nodes[0], 'score') and nodes[0].score is not None:
        top_scores = [n.score for n in nodes[:3] if n.score is not None]
        if top_scores:
            return sum(top_scores) / len(top_scores)

    prompt = (
        "判断以下检索结果是否与问题相关。只输出一个 0~1 的小数（如 0.8）：\n"
        f"问题：{query}\n"
        f"检索结果摘要：{nodes[0].get_content()[:300] if nodes else '无'}\n"
        "相关性分数："
    )
    try:
        resp = llm.complete(prompt)
        return max(0.0, min(1.0, float(resp.text.strip())))
    except (ValueError, Exception):
        return 0.5


def conditional_rewrite_query(llm, query: str, engine) -> tuple[str, bool]:
    """条件式查询改写：先检索→评分→不够才改写。

    返回：(最终查询, 是否发生了改写)
    """
    # Step 1: 用原始查询检索
    nodes = engine._retriever._retrieve(query)

    # Step 2: 评分
    score = score_retrieval_relevance(llm, query, nodes)

    # Step 3: 仅低分时改写
    if score < RELEVANCE_THRESHOLD:
        return rewrite_query(llm, query), True

    return query, False


# ── 主流程 ──
def main():
    print("=" * 70)
    print("       法智问答 — 四组检索策略对比评测")
    print("=" * 70)
    print(f" 生成模型: {GEN_MODEL}  |  裁判模型: {EVAL_MODEL}")
    print(f" 数据集: {DATASET_PATH}  |  文档: {DOCS_DIR}")
    print(f" Top-K: {TOP_K}  |  Top-N: {TOP_N}")
    print("-" * 70)

    # 加载数据
    docs = SimpleDirectoryReader(DOCS_DIR).load_data()
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    examples = dataset["examples"]

    # LLM
    gen_llm = get_llm(GEN_MODEL)
    eval_llm = get_llm(EVAL_MODEL)
    embed_model = DashScopeEmbedding(
        model_name="text-embedding-v4",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        embed_batch_size=10,
    )
    Settings.llm = gen_llm
    Settings.embed_model = embed_model

    faith_eval = FaithfulnessEvaluator(llm=eval_llm)
    relev_eval = RelevancyEvaluator(llm=eval_llm)

    # 构建三组引擎
    print("\n构建引擎...")
    engine_a = build_engine_baseline(docs, gen_llm, embed_model)
    print("  [A] 纯向量基线 — 就绪")
    engine_b = build_engine_hybrid(docs)
    print("  [B] 混合检索 — 就绪")
    engine_c = build_engine_hybrid_rewrite(docs)
    print("  [C] 混合+改写 — 就绪")
    engine_d = build_engine_conditional_rewrite(docs)
    print("  [D] 条件式改写 — 就绪")

    groups = [
        ("A-纯向量基线", engine_a, False),
        ("B-混合检索", engine_b, False),
        ("C-混合+改写", engine_c, True),
        ("D-条件改写", engine_d, "conditional"),
    ]

    all_results = []  # 每条 query × 每组一行
    group_summaries = {g[0]: {  # type: ignore
        "recalls": [], "mrrs": [], "hits": [],
        "faith": [], "relev": [],
        "ragas_context_recall": [], "ragas_context_precision": [],
        "ragas_faithfulness": [], "ragas_answer_relevancy": [],
        "t_retrieval": [], "t_gen": [], "t_e2e": [],
        "errors": 0,
    } for g in groups}

    total = len(examples) * len(groups)
    idx = 0

    print(f"\n开始评测（共 {len(examples)} 题 × {len(groups)} 组 = {total} 次）...\n")

    for i, ex in enumerate(examples):
        query = ex["query"]
        ref_answer = ex.get("reference_answer", "")
        ref_contexts = ex.get("reference_contexts", [])

        for group_name, engine, rewrite_mode in groups:
            idx += 1
            was_rewritten = False
            if rewrite_mode == "conditional":
                effective_query, was_rewritten = conditional_rewrite_query(gen_llm, query, engine)
            elif rewrite_mode:
                effective_query = rewrite_query(gen_llm, query)
                was_rewritten = True
            else:
                effective_query = query
            label = f"[{idx}/{total}] {group_name}"
            print(f"{label} Q: {query[:40]}...", end=" ", flush=True)

            try:
                # 检索计时
                t0 = time.perf_counter()
                retrieved = engine._retriever.retrieve(effective_query)
                t_retrieval = time.perf_counter() - t0

                # 生成计时
                t0 = time.perf_counter()
                response_obj = engine.chat(effective_query)
                t_e2e = time.perf_counter() - t0
                t_gen = t_e2e - t_retrieval

                gen_answer = response_obj.response
                source_nodes = getattr(response_obj, "source_nodes", []) or retrieved

                # 检索指标
                ret_metrics = compute_retrieval_metrics(source_nodes, ref_contexts, k=TOP_N)

                # 回答质量（LLM-as-Judge）
                try:
                    faith = faith_eval.evaluate_response(response=response_obj)
                    faith_pass = faith.passing
                except Exception:
                    faith_pass = None

                try:
                    relev = relev_eval.evaluate_response(query=effective_query, response=response_obj)
                    relev_pass = relev.passing
                except Exception:
                    relev_pass = None

                # RAGAS 风格指标（基于 RAGAS 论文方法论的 LLM-as-Judge 评估）
                ragas_metrics = {}
                if RAGAS_SAMPLE_RATE > 0 and (idx % RAGAS_SAMPLE_RATE == 0):
                    ragas_metrics = compute_all_ragas_metrics(
                        eval_llm, query, ref_answer, gen_answer, source_nodes,
                    )
                    if ragas_metrics.get("ragas_context_recall") is not None:
                        print(f"  RAGAS CR={ragas_metrics['ragas_context_recall']:.2f}", end="")

                print(f"[OK] R@5={ret_metrics['Recall@5']:.2f} MRR={ret_metrics['MRR']:.2f}")

                all_results.append({
                    "Group": group_name,
                    "Query": query,
                    "RewrittenQuery": effective_query if was_rewritten else "",
                    "ReferenceAnswer": ref_answer,
                    "GeneratedAnswer": gen_answer[:800],
                    "Recall@5": ret_metrics["Recall@5"],
                    "MRR": ret_metrics["MRR"],
                    "HitRate@5": ret_metrics["Hit Rate@5"],
                    "Faithfulness": faith_pass,
                    "Relevancy": relev_pass,
                    "RAGAS_ContextRecall": ragas_metrics.get("ragas_context_recall"),
                    "RAGAS_ContextPrecision": ragas_metrics.get("ragas_context_precision"),
                    "RAGAS_Faithfulness": ragas_metrics.get("ragas_faithfulness"),
                    "RAGAS_AnswerRelevancy": ragas_metrics.get("ragas_answer_relevancy"),
                    "RetrievalTime_s": round(t_retrieval, 3),
                    "GenerationTime_s": round(t_gen, 3),
                    "E2ETime_s": round(t_e2e, 3),
                })

                s = group_summaries[group_name]
                s["recalls"].append(ret_metrics["Recall@5"])
                s["mrrs"].append(ret_metrics["MRR"])
                s["hits"].append(ret_metrics["Hit Rate@5"])
                s["faith"].append(1.0 if faith_pass else (0.0 if faith_pass is False else None))
                s["relev"].append(1.0 if relev_pass else (0.0 if relev_pass is False else None))
                s["ragas_context_recall"].append(ragas_metrics.get("ragas_context_recall"))
                s["ragas_context_precision"].append(ragas_metrics.get("ragas_context_precision"))
                s["ragas_faithfulness"].append(ragas_metrics.get("ragas_faithfulness"))
                s["ragas_answer_relevancy"].append(ragas_metrics.get("ragas_answer_relevancy"))
                s["t_retrieval"].append(t_retrieval)
                s["t_gen"].append(t_gen)
                s["t_e2e"].append(t_e2e)

            except Exception as e:
                print(f"[ERR] {str(e)[:60]}")
                group_summaries[group_name]["errors"] += 1
                all_results.append({
                    "Group": group_name, "Query": query,
                    "RewrittenQuery": effective_query if was_rewritten else "",
                    "ReferenceAnswer": ref_answer, "GeneratedAnswer": f"ERROR: {e}",
                    "Recall@5": 0, "MRR": 0, "HitRate@5": 0,
                    "Faithfulness": None, "Relevancy": None,
                    "RAGAS_ContextRecall": None, "RAGAS_ContextPrecision": None,
                    "RAGAS_Faithfulness": None, "RAGAS_AnswerRelevancy": None,
                    "RetrievalTime_s": 0, "GenerationTime_s": 0, "E2ETime_s": 0,
                })

            # 增量保存，防止中途崩溃丢失数据
            pd.DataFrame(all_results).to_csv(
                "eval/compare_legal_result.csv", index=False, encoding="utf-8-sig",
            )

    # ── 汇总报告 ──
    def safe_mean(vals):
        clean = [v for v in vals if v is not None]
        return sum(clean) / len(clean) if clean else 0.0

    print("\n")
    print("=" * 75)
    print("           法智问答 — 三组检索策略对比评测报告")
    print("=" * 75)
    print(f" 模型: {GEN_MODEL}  |  数据集: {len(examples)} 条法律 QA  |  文档: 5 部法律")
    print()

    header = f"{'指标':<22} {'A-纯向量基线':<16} {'B-混合检索':<16} {'C-混合+改写':<16}"
    print(header)
    print("-" * 75)

    group_names = ["A-纯向量基线", "B-混合检索", "C-混合+改写"]
    baseline = group_summaries["A-纯向量基线"]

    def fmt_metric(name, key, fmt_str=".2f", pct=False):
        vals = []
        for gn in group_names:
            v = safe_mean(group_summaries[gn][key])
            vals.append(v)
        bl = vals[0]
        parts = [f"{name:<22}"]
        for v in vals:
            if pct:
                s = f"{v:.1%}"
            else:
                s = f"{v:{fmt_str}}"
            delta = ""
            if bl and bl > 0 and v != bl:
                delta_pct = (v - bl) / bl * 100
                sign = "+" if delta_pct >= 0 else ""
                delta = f" ({sign}{delta_pct:.0f}%)"
            parts.append(f"{s}{delta:<16}")
        return " ".join(parts)

    # 检索指标
    for name, key in [("Recall@5", "recalls"), ("MRR", "mrrs"), ("Hit Rate@5", "hits")]:
        print(fmt_metric(name, key, pct=("Rate" in name or "Recall" in name)))

    print("-" * 75)

    # 回答质量
    for name, key in [("Faithfulness", "faith"), ("Relevancy", "relev")]:
        print(fmt_metric(name, key, pct=True))

    print("-" * 75)

    # RAGAS 风格指标（基于 RAGAS 论文方法论的 LLM-as-Judge）
    print("── RAGAS 风格指标 ──")
    for name, key in [
        ("Context Recall", "ragas_context_recall"),
        ("Context Precision", "ragas_context_precision"),
        ("Faithfulness", "ragas_faithfulness"),
        ("Answer Relevancy", "ragas_answer_relevancy"),
    ]:
        print(fmt_metric(name, key, fmt_str=".3f"))

    print("-" * 75)

    # 延迟
    for name, key in [("Avg Retrieval (s)", "t_retrieval"), ("Avg Generation (s)", "t_gen"), ("Avg E2E (s)", "t_e2e")]:
        print(fmt_metric(name, key, fmt_str=".2f"))

    # 错误
    print("-" * 75)
    err_parts = [f"{'Errors':<22}"]
    for gn in group_names:
        err_parts.append(f"{group_summaries[gn]['errors']:<16}")
    print(" ".join(err_parts))

    print("=" * 75)

    # ── 保存 CSV ──
    os.makedirs("eval", exist_ok=True)
    csv_path = "eval/compare_legal_result.csv"
    pd.DataFrame(all_results).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n详细结果已保存至: {csv_path}")


if __name__ == "__main__":
    main()
