<div align="center">

# 企业知识库智能问答（CRAG）

**LangGraph 编排的 Corrective RAG 问答服务**
**混合检索 → 相关性评分 → 路由（生成 / 改写重试 / 兜底拒答）**

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.134-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C?logo=langchain&logoColor=white)
![Chroma](https://img.shields.io/badge/Chroma-1.5-FF6F00)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

</div>

---

面向企业文档问答场景，解决通用 RAG 盲目采信检索结果的幻觉问题。30 题评测端到端正确率 100%，超纲问题 100% 正确拒答，支持 Docker 一键部署。

## 架构

```mermaid
flowchart TD
    A["文档接入 data/*.txt | *.pdf"] -->|"ingest.py（离线）"| B["分块<br/>300 token / overlap 50"]
    B --> C["智谱 embedding-3 向量化"]
    C --> D[("Chroma 向量库<br/>chroma_crag_db")]
    Q["用户问题 POST /ask"] --> E["混合检索<br/>向量 top4 + BM25 top6"]
    D --> E
    subgraph CRAG["CRAG 流水线（LangGraph）"]
        E --> F{"LLM 相关性评分<br/>结构化输出 yes/no"}
        F -->|"相关"| G["生成答案"]
        F -->|"不相关 · 未改写过"| H["改写问题（仅一轮）"]
        H --> E
        F -->|"不相关 · 已改写过"| I["兜底拒答<br/>承认无法回答"]
    end
    G --> R["answer + sources + retried + latency_ms"]
    I --> R
```

- **CRAG 路由**：LLM 对检索结果结构化评分（yes/no），相关直接生成；不相关自动改写问题重试一轮；仍不相关走确定性兜底节点拒答——把幻觉防线从提示词层挪到架构层
- **混合检索**：向量语义召回 top4 + BM25 关键词召回 top6（字符 bigram 分词），弥补密集向量对专名的区分短板
- **全链路可观测**：每次响应携带引用溯源（sources）、改写标志（retried）、延迟（latency_ms）

## 评测

30 题评测集分三类：语料内 20 题、超纲 5 题（应正确拒答）、模糊表述 5 题。同一评测集、同一检索器，仅路由策略不同的消融对比：

| 指标 | CRAG（本系统） | 朴素 RAG（对照） |
|---|---|---|
| 端到端正确率（normal + ambiguous，25 题） | **100%** | 100% |
| 幻觉抑制率（超纲 5 题） | **100%** | 100%（不同轮次曾观测到 80%） |
| 平均延迟 / P95 | 1203ms / 1591ms | 636ms / 898ms |

> 消融结论：语料内问题上两者打平；CRAG 的价值在超纲问题的**确定性兜底**（朴素 RAG 的拒答依赖 LLM 遵守提示词，是概率行为）与错误可归因。首轮评测曾为 96%，评测定位到一处专名检索失败，引入混合检索后修复至 100%。

评测明细：[eval_results_crag.md](eval_results_crag.md) · [eval_results_naive.md](eval_results_naive.md)

## 快速开始

### 本地运行

```bash
cp .env.example .env        # 填入 DeepSeek / 智谱 API Key（.env 不进 git）
pip install -r requirements.txt
python ingest.py            # 首次或语料变更后：重建向量库
uvicorn app:app --reload    # 启动服务，浏览器打开 http://localhost:8000/docs
```

### Docker 部署

```bash
cp .env.example .env && docker build -t rag-qa .

# 首次：在容器里构建向量库（数据落在挂载目录，只做一次）
docker run --rm --env-file .env -v ./chroma_crag_db:/app/chroma_crag_db rag-qa python ingest.py

# 启动服务
docker run -d -p 8000:8000 --env-file .env -v ./chroma_crag_db:/app/chroma_crag_db --name rag-qa rag-qa
```

## API

交互式文档：`http://localhost:8000/docs`（FastAPI 自动生成）

![FastAPI 自动生成的接口文档](docs_screenshot.png)

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "NBA总冠军次数最多的球队是哪一支？"}'
```

响应包含 `answer`（回答）、`sources`（引用的文档名+原文片段，可溯源）、`retried`（是否触发改写重试）、`latency_ms`（耗时）。入参由 Pydantic 校验：空问题或超 500 字返回 422。

## 项目结构

```
rag-qa-service/
├── app.py                 # FastAPI 服务：/ask /ask/naive /health
├── rag_core.py            # CRAG 流水线核心：混合检索 + LangGraph 图
├── ingest.py              # 离线入库：加载 → 分块 → 嵌入 → Chroma
├── eval.py                # 评测脚本（--mode crag / naive 消融对比）
├── eval_questions.json    # 30 题评测集
├── eval_results_*.md      # 评测结果留档
├── data/                  # 语料：换语料只需替换这里并重跑 ingest.py
├── Dockerfile             # python:3.12-slim + layer 缓存 + HEALTHCHECK
└── .env.example           # 环境变量模板（真实密钥放 .env，不进 git）
```

## 已知限制

1. 文档权限隔离：所有用户共享一个知识库，企业场景需按角色过滤检索
2. 文档增量更新：ingest 为全量重建，需按文档哈希做增量删除/插入
3. 监控告警：仅 /health 探活，缺请求量、错误率、token 成本指标
4. 流式输出：当前同步返回（平均约 1.2s），应改 SSE 流式

## 设计细节

技术选型依据、踩坑记录与消融分析见 [docs/DESIGN.md](docs/DESIGN.md)。
