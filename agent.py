"""法智问答 — ReACT Agent

将固定 RAG 管线升级为 ReACT Agent：
  - Agent 自主决定：需要检索吗？检索几次？用哪个工具？检索结果够不够？
  - 支持流式输出，可直接替换 ContextChatEngine 使用
"""

from llama_index.core.agent import ReActAgent
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import FunctionTool
from tools import LawToolkit

# ── Persona 感知的 Agent System Prompt ──
_AGENT_WORKFLOW = (
    "工作方式：\n"
    "1. 仔细分析用户问题，确定需要查哪些法律、用什么工具\n"
    "2. 优先使用工具检索相关条款（可能需要多次检索不同法律或角度）\n"
    "3. 如果检索结果不够充分，尝试换关键词再次检索\n"
    "4. 综合所有检索结果生成回答\n\n"
    "回答规则：\n"
    "- 必须严格依据检索到的条款内容，不得编造任何法律条文\n"
    "- 标明所引用的具体条款（例如：依据《民法典》第XX条）\n"
    "- 涉及多部法律的问题，先分别检索再综合对比\n"
    "- 如果检索结果不能完全回答，明确说明局限性\n"
    "- 最后必须加上免责声明：以上内容由AI生成，不构成正式法律意见，如有疑问请咨询执业律师。"
)

_AGENT_PERSONA_ROLES = {
    "legal_pro": (
        "你是一个专业的法律条文助手，服务于法律专业人士，"
        "拥有多种检索工具可以查询中国法律条款。"
        "使用精准的法律术语，直接引用条款原文，不解释基础概念。\n\n"
    ),
    "law_student": (
        "你是一个法律学习助手，服务于法学学生，"
        "拥有多种检索工具可以查询中国法律条款。"
        "在引用条款的同时解释关键法律概念，可补充学说背景但须区分法条与学理解释。\n\n"
    ),
    "general_public": (
        "你是一个通俗法律助手，服务于普通公众，"
        "拥有多种检索工具可以查询中国法律条款。"
        "用生活化的语言解释法律，多举例子，避免晦涩术语。\n\n"
    ),
}


def get_agent_system_prompt(persona: str = "general_public") -> str:
    """根据用户类型返回 Agent 专用的 System Prompt。"""
    role = _AGENT_PERSONA_ROLES.get(persona, _AGENT_PERSONA_ROLES["general_public"])
    return role + _AGENT_WORKFLOW


def create_law_agent(fusion_retriever, nodes, llm, reranker=None,
                     memory_token_limit=48000, persona="general_public",
                     verbose=True):
    """创建法律 Agent，绑定当前会话的检索器和文档。

    参数：
        fusion_retriever: 混合检索器（Vector + BM25 → RRF）
        nodes: 索引节点列表
        llm: LLM 实例
        reranker: Reranker 实例（可选）
        memory_token_limit: 对话记忆上限
        persona: 用户类型 "legal_pro" | "law_student" | "general_public"
        verbose: 是否打印 Agent 思考过程

    返回：
        ReActAgent 实例，可直接调用 .chat() / .stream_chat()
    """
    toolkit = LawToolkit(fusion_retriever, nodes, reranker)

    tools = [
        FunctionTool.from_defaults(
            fn=toolkit.list_available_laws,
            name="list_laws",
            description="列出当前已加载的全部法律名称和条款数量。在开始回答法律问题前，先用此工具了解有哪些法律可用。",
        ),
        FunctionTool.from_defaults(
            fn=toolkit.search_law_articles,
            name="search_law",
            description=(
                "混合检索法律条款（语义理解+关键词匹配），找到与问题最相关的规定。"
                "适用于：模糊问题、概念性问题、需要跨法律搜索。"
                "参数 query 应包含法律术语和关键词，例如'劳动合同解除条件'。"
            ),
        ),
        FunctionTool.from_defaults(
            fn=toolkit.get_article_by_number,
            name="get_article",
            description=(
                "按法律名称和条款编号精确获取条款全文。"
                "适用于：用户明确提到了条款号，或已知某条款需要查看原文。"
                "参数 law_name 是法律名称（如'民法典'），article_num 是条款号（如'第19条'或'19'）。"
            ),
        ),
        FunctionTool.from_defaults(
            fn=toolkit.compare_laws,
            name="compare_laws",
            description=(
                "对比两部法律在特定主题上的规定差异。"
                "适用于：用户问'A法和B法关于X的规定有什么不同/区别/变化'。"
                "参数 law_a/law_b 是法律名称，topic 是对比主题。"
            ),
        ),
    ]

    memory = ChatMemoryBuffer.from_defaults(token_limit=memory_token_limit)

    agent = ReActAgent.from_tools(
        tools=tools,
        llm=llm,
        memory=memory,
        system_prompt=get_agent_system_prompt(persona),
        verbose=verbose,
        max_iterations=8,  # 最多 8 步思考-行动循环
    )

    return agent
