"""法智问答 — FastAPI 后端

RESTful API 暴露 RAG 能力，使前端（Streamlit 或任何其他客户端）与检索引擎解耦。

端点：
  POST /api/upload    上传法律文档，构建索引（同时构建 RAG 引擎和 Agent）
  POST /api/chat      发送问题，获取流式回答 (SSE)，支持 engine_mode: "rag" | "agent"
  GET  /api/health    健康检查
  POST /api/reset     清除会话
"""

import os
import re
import tempfile
import shutil
import uuid
import json
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from utils import get_chat_engine, get_llm
from legal_chunker import LegalArticleSplitter

load_dotenv()

app = FastAPI(title="法智问答 API", version="1.0.0")

ARTICLE_PATTERN = re.compile(r'第[零〇一二三四五六七八九十百千万0-9]+条')

# ── 会话管理 ──
_sessions: dict[str, dict] = {}

_MODEL_OPTIONS = ["Qwen Max", "Mistral Small 3", "Llama 3.1 8B", "Qwen3.6 Plus"]


def _infer_law_name(filename: str) -> str:
    return os.path.splitext(filename)[0]


# ── Pydantic 模型 ──
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    model: str = "Qwen Max"
    engine_mode: str = "rag"  # "rag" | "agent"


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict] = []


class ResetRequest(BaseModel):
    session_id: str = "default"


class HealthResponse(BaseModel):
    status: str
    active_sessions: int
    api_key_valid: bool


# ── 辅助函数 ──
def _check_api_keys():
    dashscope_key = os.getenv("DASHSCOPE_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not dashscope_key:
        raise HTTPException(500, "DASHSCOPE_API_KEY not configured")
    if not openrouter_key:
        raise HTTPException(500, "OPENROUTER_API_KEY not configured")
    return True


def _build_engine_for_session(session_id: str, files: list[UploadFile],
                                model: str = "Qwen Max"):
    """解析上传文件并在会话中构建 RAG 引擎和 Agent。"""
    _check_api_keys()

    session_dir = tempfile.mkdtemp()
    all_documents = []

    for f in files:
        file_path = os.path.join(session_dir, f.filename)
        content = f.file.read()
        with open(file_path, "wb") as fout:
            fout.write(content)
        f.file.seek(0)

        docs = SimpleDirectoryReader(input_files=[file_path]).load_data()
        law_name = _infer_law_name(f.filename)
        for d in docs:
            d.metadata["law_name"] = law_name
        all_documents.extend(docs)

    if not all_documents:
        raise HTTPException(400, "No valid documents found in upload")

    is_legal = any(ARTICLE_PATTERN.search(d.text) for d in all_documents)
    splitter = LegalArticleSplitter() if is_legal else None

    engine = get_chat_engine(
        model,
        docs=all_documents,
        m_size=480000,
        enable_semantic_splitter=False,
        custom_splitter=splitter,
        verbose=False,
    )

    # 构建 Agent（复用引擎内部的检索管线）
    from agent import create_law_agent
    llm = get_llm(model)
    # 从 engine 中提取 retriever 和 nodes 供 agent 使用
    agent_retriever = engine._retriever._fusion if hasattr(engine._retriever, '_fusion') else engine._retriever
    agent_nodes = splitter.get_nodes_from_documents(all_documents)

    # 获取 reranker（如果存在）
    _reranker = None
    if hasattr(engine._retriever, '_reranker'):
        _reranker = engine._retriever._reranker

    agent = create_law_agent(
        agent_retriever, agent_nodes, llm,
        reranker=_reranker,
        verbose=False,
    )

    law_names = list({d.metadata.get("law_name", "") for d in all_documents})
    article_count = len(ARTICLE_PATTERN.findall("\n".join(d.text for d in all_documents)))

    _sessions[session_id] = {
        "engine": engine,
        "agent": agent,
        "temp_dir": session_dir,
        "documents": all_documents,
        "law_names": law_names,
        "article_count": article_count,
    }

    return {
        "status": "ok",
        "article_count": article_count,
        "law_names": law_names,
        "file_count": len(files),
    }


def _format_sources(source_nodes) -> list[dict]:
    sources = []
    for node in source_nodes:
        try:
            text = node.get_content()
        except Exception:
            text = str(node)
        sources.append({
            "law_name": node.metadata.get("law_name", ""),
            "article": node.metadata.get("article", ""),
            "text": text[:500],
        })
    return sources


# ═══════════════════════════════════════════════════════════════════
# API 端点
# ═══════════════════════════════════════════════════════════════════

@app.get("/api/health", response_model=HealthResponse)
async def health():
    """健康检查。"""
    dashscope_ok = bool(os.getenv("DASHSCOPE_API_KEY"))
    return {
        "status": "ok" if dashscope_ok else "degraded",
        "active_sessions": len(_sessions),
        "api_key_valid": dashscope_ok,
    }


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...),
                 model: str = "Qwen Max",
                 session_id: str = "default"):
    """上传法律文档并构建检索索引。"""
    if not files:
        raise HTTPException(400, "No files provided")
    if model not in _MODEL_OPTIONS:
        raise HTTPException(400, f"Unknown model: {model}")

    # 清理旧会话
    if session_id in _sessions:
        old = _sessions.pop(session_id)
        if old.get("temp_dir"):
            shutil.rmtree(old["temp_dir"], ignore_errors=True)

    result = _build_engine_for_session(session_id, files, model)
    return result


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """发送问题，返回流式回答（SSE）以及检索来源。

    支持两种引擎模式：
      - "rag": 传统 RAG 管线（检索→生成）
      - "agent": ReACT Agent（自主决策：检索什么、检索几次、用哪个工具）
    """
    session = _sessions.get(req.session_id)
    if not session:
        raise HTTPException(400, "No session. Upload documents first via /api/upload")
    if req.model not in _MODEL_OPTIONS:
        raise HTTPException(400, f"Unknown model: {req.model}")

    if req.engine_mode == "agent" and "agent" in session:
        chat_engine_or_agent = session["agent"]
    else:
        chat_engine_or_agent = session["engine"]

    async def event_stream():
        try:
            stream_response = chat_engine_or_agent.stream_chat(req.message)
            for token in stream_response.response_gen:
                yield f"data: {token}\n\n"

            # 检索来源
            sources = []
            if hasattr(stream_response, "source_nodes") and stream_response.source_nodes:
                sources = _format_sources(stream_response.source_nodes)

            yield f"data: [SOURCES]{json.dumps(sources, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR]{str(e)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/chat/sync")
async def chat_sync(req: ChatRequest):
    """非流式同步回答，返回完整结果。"""
    session = _sessions.get(req.session_id)
    if not session:
        raise HTTPException(400, "No session. Upload documents first via /api/upload")
    if req.model not in _MODEL_OPTIONS:
        raise HTTPException(400, f"Unknown model: {req.model}")

    if req.engine_mode == "agent" and "agent" in session:
        chat_engine_or_agent = session["agent"]
    else:
        chat_engine_or_agent = session["engine"]

    try:
        response = chat_engine_or_agent.chat(req.message)
        sources = []
        if hasattr(response, "source_nodes") and response.source_nodes:
            sources = _format_sources(response.source_nodes)
        return {
            "answer": response.response,
            "sources": sources,
        }
    except Exception as e:
        raise HTTPException(500, f"Generation failed: {str(e)}")


@app.post("/api/reset")
async def reset(req: ResetRequest):
    """清除指定会话。"""
    if req.session_id in _sessions:
        old = _sessions.pop(req.session_id)
        if old.get("temp_dir"):
            shutil.rmtree(old["temp_dir"], ignore_errors=True)
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
