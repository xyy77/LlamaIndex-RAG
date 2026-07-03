"""法律条款引用关系图谱

解析法律文本中的跨条款引用模式，构建有向图用于检索扩展。
检索命中某条款后，沿图遍历补充被引用但未被检索到的关联条款。

纯 Python dict + list 实现，无外部图数据库依赖。
"""

import re
from collections import defaultdict

# ── 引用模式正则 ──
# 跨法律引用："根据《民法典》第XX条"
_CROSS_LAW_CITE = re.compile(
    r'(?:根据|依据|参照|按照|适用|参见|依照)'
    r'《([^》]+)》'
    r'第([零〇一二三四五六七八九十百千万0-9]+)条'
)

# 本法内部引用："依照本法第XX条" / "适用本法第XX条"
_SAME_LAW_CITE = re.compile(
    r'(?:依照|适用|参照|按照|根据)本法'
    r'第([零〇一二三四五六七八九十百千万0-9]+)条'
)

# 前款引用："前款规定" / "前款规定的" / "前两款"
_PREV_PARAGRAPH = re.compile(
    r'前(?:(\d+)款|[一两二三四五六七八九]款)(?:规定|的|所称)?'
)

# 例外条款："但是...除外" / "除...外"
_EXCEPTION_CLAUSE = re.compile(
    r'(?:但(?:是)?|但是)([^，。；]*?)(?:除外|不适用(?:于)?)'
)


_CN_NUM_MAP = {
    '零': 0, '〇': 0, '一': 1, '二': 2, '三': 3, '四': 4,
    '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
    '十': 10, '百': 100, '千': 1000, '万': 10000,
}


def _cn_to_int(cn: str) -> int:
    """中文数字转阿拉伯数字：'七百二十五' → 725"""
    total, cur = 0, 0
    for ch in cn:
        n = _CN_NUM_MAP.get(ch, 0)
        if n >= 10:
            if cur == 0:
                cur = 1
            total += cur * n
            cur = 0
        else:
            cur = n
    return total + cur


def _normalize_article(raw: str) -> int | None:
    """从'第X条'格式提取条款号（阿拉伯数字）。"""
    m = re.search(r'第([零〇一二三四五六七八九十百千万0-9]+)条', raw)
    if not m:
        return None
    inner = m.group(1)
    if inner.isdigit():
        return int(inner)
    return _cn_to_int(inner)


class LegalCitationGraph:
    """法律条款引用关系图。

    节点 = (law_name, article_num: int)
    边 = (source_node, target_node, relation_type)
    """

    def __init__(self):
        self._graph: dict[tuple, list[tuple[tuple, str]]] = defaultdict(list)
        self._law_articles: dict[str, set[int]] = defaultdict(set)

    def build(self, nodes: list) -> "LegalCitationGraph":
        """从检索节点解析引用关系，构建引用图。

        参数：
            nodes: LlamaIndex Document/Node 列表，需含 metadata.law_name 和 text
        """
        # 先建立法律→条款号的索引（用于前款引用消歧）
        for node in nodes:
            law = node.metadata.get("law_name", "")
            article_label = node.metadata.get("article", "")
            num = _normalize_article(article_label) if article_label else None
            if law and num is not None:
                self._law_articles[law].add(num)

        for node in nodes:
            law = node.metadata.get("law_name", "")
            article_label = node.metadata.get("article", "")
            source_num = _normalize_article(article_label) if article_label else None
            if not law or source_num is None:
                continue

            source = (law, source_num)
            try:
                text = node.get_content()
            except Exception:
                text = str(node)

            # 1) 跨法律引用
            for m in _CROSS_LAW_CITE.finditer(text):
                target_law = m.group(1)
                target_num = _cn_to_int(m.group(2))
                self._graph[source].append(((target_law, target_num), "引用"))
                self._graph[(target_law, target_num)].append((source, "被引用"))

            # 2) 本法内部引用
            for m in _SAME_LAW_CITE.finditer(text):
                target_num = _cn_to_int(m.group(1))
                self._graph[source].append(((law, target_num), "本法引用"))

            # 3) 前款引用
            for m in _PREV_PARAGRAPH.finditer(text):
                offset = 1
                if m.group(1):
                    offset = int(m.group(1))
                target_num = max(1, source_num - offset)
                self._graph[source].append(((law, target_num), "前款引用"))

            # 4) 例外/但书
            if _EXCEPTION_CLAUSE.search(text):
                self._graph[source].append((source, "含例外"))

        return self

    def expand(self, law: str, article_num: int, depth: int = 1) -> list[tuple[str, int, str]]:
        """从给定条款沿图扩展关联条款。

        返回：[(law_name, article_num, relation_type), ...]
        """
        source = (law, article_num)
        expanded = []
        visited = {source}
        queue = [source]

        for _ in range(depth):
            next_queue = []
            for node in queue:
                for (target, rel_type) in self._graph.get(node, []):
                    if target not in visited:
                        visited.add(target)
                        expanded.append((target[0], target[1], rel_type))
                        next_queue.append(target)
            queue = next_queue

        return expanded

    def find_related_nodes(self, law: str, article_num: int,
                           all_nodes: list) -> list:
        """在 node 列表中查找引用图扩展出的关联条款节点。

        返回：匹配到的 node 列表
        """
        citations = self.expand(law, article_num, depth=1)
        related = []
        for target_law, target_num, rel_type in citations:
            for node in all_nodes:
                n_law = node.metadata.get("law_name", "")
                n_article = node.metadata.get("article", "")
                n_num = _normalize_article(n_article) if n_article else None
                if target_law in n_law or n_law in target_law:
                    if n_num == target_num:
                        related.append(node)
                        break
        return related
