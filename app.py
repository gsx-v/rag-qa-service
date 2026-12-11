# -*- coding: utf-8 -*-
"""FastAPI 服务化封装：把 CRAG 问答流水线暴露成 HTTP 接口。

设计说明：
- graph 在模块加载时构建一次（向量库加载、模型初始化都慢）——启动慢、请求快；
  如果放在每个请求里构建，QPS 会惨不忍睹。
- Pydantic 模型做入参校验（长度限制自动返回 422）和出参结构化（可追溯：sources）。
- /docs 是 FastAPI 自动生成的交互式接口文档，工程化的"文档沉淀"。
- 当前用同步 def 端点：FastAPI 会把它丢进线程池跑，并发时不会互相卡死；
  真瓶颈在 LLM API 的响应时间，进阶优化方向是流式输出（SSE）+ 异步。
"""
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_core import build_rag_graph

app = FastAPI(title="企业知识库智能问答（CRAG）", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class Source(BaseModel):
    doc_name: str
    snippet: str  # 引用的原文片段（截断到前100字），供前端展示溯源


class AskResponse(BaseModel):
    answer: str
    sources: list[Source] = []
    retried: bool = False  # CRAG 是否触发了改写重试
    latency_ms: int = 0


# 模块加载时构建一次工作流（启动慢、请求快）
crag_graph = build_rag_graph("crag")
# 消融对照组：朴素 RAG（无评分、无改写路由），供评测脚本做对比实验
naive_graph = build_rag_graph("naive")


def _ask(graph, question: str) -> AskResponse:
    t0 = time.perf_counter()
    try:
        result = graph.invoke({"question": question})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答流水线执行失败: {e}")
    return AskResponse(
        answer=result["answer"],
        sources=[Source(**s) for s in result.get("sources", [])],
        retried=result.get("retried", False),
        latency_ms=int((time.perf_counter() - t0) * 1000),
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """CRAG 问答：检索 → 相关性评分 → 生成 / 改写重试 → 兜底。"""
    return _ask(crag_graph, req.question)


@app.post("/ask/naive", response_model=AskResponse)
def ask_naive(req: AskRequest):
    """朴素 RAG 对照接口（消融实验用）：检索 → 直接生成，无评分无改写。"""
    return _ask(naive_graph, req.question)


@app.get("/health")
def health():
    """健康检查：容器编排/运维探活、排查服务是否挂掉的第一入口。"""
    return {"status": "ok"}
