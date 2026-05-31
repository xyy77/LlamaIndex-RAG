"""法智问答 — Agent 工具函数

供 ReACT Agent 调用的 4 个 Tool，实现从"固定 RAG 管线"到"Agent 自主决策"的升级。
Agent 可根据用户意图自主选择调用哪个工具、是否需要多次检索、检索结果是否够用。
"""


class LawToolkit:
    """法律检索工具集，封装检索管线供 Agent 调用。

    每次上传新文档时创建新实例，工具函数通过闭包绑定到当前会话的检索器。
    """

    def __init__(self, fusion_retriever, nodes, reranker=None):
        self._fusion = fusion_retriever
        self._nodes = nodes
        self._reranker = reranker
        laws = set()
        for n in nodes:
            law = (n.metadata.get("law_name", "") or
                   n.metadata.get("file_name", ""))
            if law:
                laws.add(law)
        self._available_laws = sorted(laws)

    def _do_search(self, query: str, top_n: int = 5) -> str:
        """执行混合检索并格式化结果。"""
        nodes = self._fusion._retrieve(query)
        if self._reranker:
            nodes = self._reranker.postprocess_nodes(nodes, query)
        nodes = nodes[:top_n]

        if not nodes:
            return "未检索到相关法律条款。"

        parts = []
        for i, n in enumerate(nodes, 1):
            law = n.metadata.get("law_name", "未知法律")
            article = n.metadata.get("article", "")
            try:
                text = n.get_content()
            except Exception:
                text = str(n)
            label = f"{law} {article}" if article else law
            parts.append(f"[{i}] {label}\n{text[:600]}")
        return "\n\n".join(parts)

    # ── Tool 1: 语义+关键词混合检索 ──
    def search_law_articles(self, query: str) -> str:
        """混合检索法律条款（语义+关键词）。适合模糊或概念性问题，如"什么情况下合同无效？"、"试用期最长多久？"。

        参数：
            query: 要检索的法律问题，应包含法律术语和关键词。

        返回：
            最相关的法律条款原文及出处。
        """
        return self._do_search(query)

    # ── Tool 2: 按条款号精确查询 ──
    def get_article_by_number(self, law_name: str, article_num: str) -> str:
        """精确获取某部法律的特定条款全文。当用户明确提到条款号时优先使用。

        参数：
            law_name: 法律名称，如"民法典"、"劳动合同法"
            article_num: 条款编号，如"第19条"、"19"、"第十九条"

        返回：
            该条款的完整文本，或"未找到"提示。
        """
        import re
        # 规范化条款号
        article_num = article_num.strip().lstrip("第").rstrip("条")
        patterns = [
            f"第{article_num}条",
            f"第{article_num}条",
        ]
        for n in self._nodes:
            meta_law = n.metadata.get("law_name", "")
            meta_article = n.metadata.get("article", "")
            if law_name in meta_law or meta_law in law_name:
                for p in patterns:
                    if p in meta_article or re.search(p, n.get_content()):
                        return f"{meta_law} {meta_article}\n{n.get_content()[:800]}"

        # 回退：用混合检索查找
        return self._do_search(f"{law_name} {article_num}条")

    # ── Tool 3: 两部法律对比 ──
    def compare_laws(self, law_a: str, law_b: str, topic: str) -> str:
        """对比两部法律在特定主题上的规定差异。如"民法典和劳动合同法关于违约责任的规定有什么不同？"

        参数：
            law_a: 第一部法律名称
            law_b: 第二部法律名称
            topic: 对比主题

        返回：
            两部法律各自相关条款的原文。
        """
        result_a = self._do_search(f"{law_a} {topic}", top_n=3)
        result_b = self._do_search(f"{law_b} {topic}", top_n=3)
        return (
            f"===== {law_a} 相关条款 =====\n{result_a}\n\n"
            f"===== {law_b} 相关条款 =====\n{result_b}"
        )

    # ── Tool 4: 列出可用法律 ──
    def list_available_laws(self) -> str:
        """列出当前已加载的所有法律名称及条款数量。

        在用户首次提问或不确定有哪些法律可用时先调用此工具。

        返回：
            法律名称列表和各自的条款数。
        """
        if not self._available_laws:
            return "当前未加载任何法律文档。请先上传文件。"

        lines = []
        for law in self._available_laws:
            count = sum(1 for n in self._nodes
                        if n.metadata.get("law_name", "") == law)
            lines.append(f"- {law}（{count} 条）")
        return "当前已加载的法律：\n" + "\n".join(lines)
