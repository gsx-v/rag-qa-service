<div align="center">

# 企业知识库智能问答（CRAG）

**LangGraph 编排的 Corrective RAG 问答服务**
**混合检索 → 相关性评分 → 路由（生成 / 改写重试 / 兜底拒答）· 系统化评测 · Docker 一键部署**

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.134-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C?logo=langchain&logoColor=white)
![Chroma](https://img.shields.io/badge/Chroma-1.5-FF6F00)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-4D6BFE)

</div>

---

## ✨ 项目亮点

- **CRAG 矫正式检索**：LLM 对检索结果做结构化相关性评分（yes/no），不相关时自动改写问题重试一轮，仍失败则走确定性兜底节点拒答——把幻觉防线从提示词层挪到**架构层**（消融实验：朴素 RAG 的拒答率在不同轮次间 80%~100% 波动，CRAG 恒为 100%）
- **混合检索（评测驱动的修复）**：向量语义召回 top4 + BM25 关键词召回 top6（字符 bigram 分词）去重合并。纯向量检索对专名区分度弱（"凯文·杜兰特"的目标块只排 14/19），混合检索上线后端到端正确率 **96% → 100%**
- **系统化评测**：30 题三类评测集（语料内 20 / 超纲 5 / 模糊表述 5）× 4 指标 × 消融对照接口，能把错误定位到"检索没找到"还是"找到了没答对"
- **服务化 + 可观测**：引用溯源（`sources`）、改写标志（`retried`）、延迟统计（`latency_ms`）随每个响应返回；Pydantic 入参校验；`/health` 探活 + 容器 `HEALTHCHECK`
- **交付友好**：密钥仅环境变量注入（不进代码 / 镜像 / git），向量库目录挂载持久化，`docker build && docker run` 即起

## 🏗️ 架构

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

- 生成 / 评分：DeepSeek（`deepseek-chat`，temperature=0 保证评测可复现）
- 编排：LangGraph；检索与生成解耦，评分 / 改写 / 兜底每一步都有状态标志位
- 消融对照组：`POST /ask/naive`（无评分、无改写，检索到什么直接生成）

## 📊 评测结果

评测集 `eval_questions.json` 共 30 题，按用途分三类（评测设计，不是随手出题）：

| 类型 | 数量 | 考察点 |
|---|---|---|
| normal | 20 | 语料内问题 → 端到端正确率 |
| out_of_scope | 5 | 语料外问题 → 幻觉抑制（应承认不知道） |
| ambiguous | 5 | 口语化 / 模糊表述 → 改写重试能否挽回 |

指标：**端到端正确率**（关键词命中）、**检索命中率**（期望源文档出现在引用列表，用于把错误归因到检索 / 生成环节）、**改写重试链路**、**幻觉抑制率**（超纲题正确拒答比例）。

### 消融对比（同一评测集、同一检索器，仅路由策略不同）

| 指标 | CRAG（本系统） | 朴素 RAG（消融对照） |
|---|---|---|
| 端到端正确率（normal + ambiguous，25 题） | **100%** | 100% |
| 检索命中率（同上） | **100%** | 100% |
| 幻觉抑制率（out_of_scope，5 题） | **100%** | 100%（不同轮次间曾观测到 80%） |
| 改写重试链路 | 触发 5 题，全部正确走完"改写 → 仍不相关 → 兜底拒答" | 不适用（无评分无改写） |
| 平均延迟 / P95 | 1203ms / 1591ms | 636ms / 898ms |

**一句话结论**：30 题评测中，CRAG 端到端正确率 100%（首轮 96%，评测定位到一处专名检索失败后引入混合检索修复）；5 条超纲问题全部正确承认无法回答；代价是平均延迟约翻倍（1.20s vs 0.64s）——用延迟换来确定性兜底与可观测性。

**消融的诚实解读**：语料内问题上 CRAG 与朴素 RAG 打平——检索质量足够高时，评分路由很少触发、也不带来增益。超纲问题上朴素 RAG 的拒答是**概率行为**（依赖 LLM 自觉遵守提示词，实测不同轮次 80%~100% 波动），CRAG 的兜底是**确定性代码路径**——只要改写后评分仍不相关，必然输出拒答文案。此外 `retried` / `sources` 标志位让每个错误都可归因。

**评测方法的已知局限**：关键词匹配有假阳性（曾观测到"无法确定他现在在哪队，但效力过湖人等队"因含"湖人"被误判命中）。改进方向：人工盲评 / LLM-as-judge / 由他人出题。评测口径在跑评测前固定，跑完不改；同一系统重跑指标有波动（LLM 服务端非严格确定性），结论看多轮表现而非单次数字。

明细见 [`eval_results_crag.md`](eval_results_crag.md) / [`eval_results_naive.md`](eval_results_naive.md)（混合检索上线前的首轮评测留档：`eval_results_v1_chunk300_vectoronly.*`）。

## 🚀 快速开始

### 本地运行

```bash
cp .env.example .env        # 填入 DeepSeek / 智谱 API Key（.env 不进 git）
pip install -r requirements.txt
python ingest.py            # 首次或语料变更后：重建向量库
uvicorn app:app --reload    # 启动服务，浏览器打开 http://localhost:8000/docs
```

### Docker 部署

```bash
cp .env.example .env        # 密钥走环境变量注入，不进镜像、不进 git
docker build -t rag-qa .

# 首次启动：先在容器里构建向量库（数据落在挂载目录，只做一次）
docker run --rm --env-file .env -v ./chroma_crag_db:/app/chroma_crag_db rag-qa python ingest.py

# 启动服务
docker run -d -p 8000:8000 --env-file .env -v ./chroma_crag_db:/app/chroma_crag_db --name rag-qa rag-qa
curl http://localhost:8000/health
```

`-v` 把向量库目录挂载到宿主机：容器删除数据仍在（数据持久化）。

## 🔌 API

交互式文档：`http://localhost:8000/docs`（FastAPI 根据代码自动生成）

![FastAPI 自动生成的接口文档](docs_screenshot.png)

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "NBA总冠军次数最多的球队是哪一支？"}'
```

```json
{
  "answer": "根据提供的资料，NBA总冠军次数最多的球队是波士顿凯尔特人，共获得17次总冠军。",
  "sources": [
    {"doc_name": "NBA.TXT", "snippet": "四、历史记录\n- 总冠军最多：波士顿凯尔特人（17次）……"}
  ],
  "retried": false,
  "latency_ms": 930
}
```

| 字段 | 说明 |
|---|---|
| `answer` | 生成的回答 |
| `sources` | 引用的文档名 + 原文片段（可溯源，前端可做引用展示） |
| `retried` | 是否触发过改写重试（CRAG 路由生效的标志） |
| `latency_ms` | 端到端耗时 |

入参校验由 Pydantic 完成：空问题或超过 500 字自动返回 422。换语料只需把文档放进 `data/` 并重跑 `python ingest.py`，服务代码零改动。

## 🧠 关键技术决策

| 决策 | 备选方案 | 为什么 |
|---|---|---|
| 确定性流水线入口（固定先检索） | agent 式：LLM 自主决定要不要检索 | agent 式行为不稳定，同一问题可能绕过检索直接用参数记忆回答，评测指标无法归因 |
| 混合检索（向量 + BM25） | 仅向量 / 仅关键词 / 重排序模型 | 密集向量对专名区分度弱，BM25 精确命中字面；重排序（rerank）留作后续优化 |
| BM25 用字符 bigram 分词 | jieba 分词 | 无需额外依赖，bigram 可匹配任意连续子串 |
| 改写只允许一轮 | 改写循环直到相关 | 超纲问题会陷入"检索→改写→再检索"死循环；一轮后转确定性兜底 |
| 兜底用固定文案，不再调 LLM | 再让 LLM 礼貌拒绝 | 保证绝不编造，且省一次调用 |
| temperature=0 | 模型默认 1.0 | 事实型问答压低随机性，评测可复现 |
| 入库与服务分离 | 服务启动时重建向量库 | 嵌入慢且按 token 计费，入库是离线操作；服务启动只加载现成库 |

## 📁 项目结构

```
rag-qa-service/
├── app.py                 # FastAPI 服务：/ask /ask/naive /health
├── rag_core.py            # CRAG 流水线核心：混合检索 + LangGraph 图
├── ingest.py              # 离线入库：加载 → 分块 → 嵌入 → Chroma
├── eval.py                # 评测脚本（--mode crag / naive 消融对比）
├── eval_questions.json    # 30 题评测集
├── eval_results_*.md      # 评测结果留档（含混合检索上线前的首轮证据）
├── data/                  # 语料：换语料只需替换这里并重跑 ingest.py
├── Dockerfile             # python:3.12-slim + layer 缓存 + HEALTHCHECK
├── .env.example           # 环境变量模板（真实密钥放 .env，不进 git）
└── chroma_crag_db/        # 向量库（本地生成，git 忽略；Docker 挂载持久化）
```

## ⚠️ 已知限制与后续计划

按优先级排序（交付真实企业客户前必须补齐）：

1. **文档权限隔离**：当前所有用户共享一个知识库，企业场景需按部门 / 角色隔离检索权限
2. **文档增量更新**：`ingest.py` 是全量重建，文档多时嵌入成本高；需按文档哈希做增量删除 / 插入
3. **监控告警**：仅 /health 探活，缺请求量、错误率、延迟分位、token 成本的指标上报与告警
4. **流式输出**：当前同步返回（平均 1~2 秒），长回答体验差；应改 SSE 流式
5. **语料时效性**：评测答案以语料为准而非现实（如语料写"凯尔特人 17 冠"是 2024 年 1 月口径）——企业知识库需建立语料更新机制
6. **成本核算**：每次问答消耗 LLM token + embedding 调用，缺少按请求的成本记录

## 🧯 踩坑记录

- **专名检索失败（评测的价值所在）**：首轮评测 30 题里唯一错的题是"凯文·杜兰特效力于哪支球队"。用相关性分数逐 chunk 排查，发现目标 chunk 只排第 14/19——不同球星的信息块语义高度相似，密集向量分不开；尝试缩小分块（150 / 100 token）排名反而更差。最终加混合检索修复。这正是"检索命中率 vs 端到端正确率分开看"的意义：错误被精确定位到检索环节，而不是笼统的"模型不行"
- **agent 式入口的评测困境**：最初让 LLM 自主决定"要不要检索"，同一问题行为不稳定，指标无法归因；改成确定性流水线后指标才可解释
- **改写重试无限循环**：超纲问题会"检索 → 评分不通过 → 改写 → 再检索"地死循环；加一轮改写上限 + 兜底拒答节点解决
- **入库和服务混在一起**：最初脚本每次运行都清空重建向量库；服务化后必须分离，否则每次启动都重新嵌入，又慢又费钱
- **依赖安装慢 / langchain 依赖体积大**：Docker 构建换清华 PyPI 源；slim 基础镜像 + 先 COPY requirements.txt 再装依赖（layer 缓存，改代码不重装依赖）
- **API Key 安全**：密钥只放 `.env`（.gitignore + .dockerignore 双重排除），运行时环境变量注入，绝不写进代码、镜像和 git

## 🤖 开发方式（AI-Native）

本项目由人负责架构决策、代码评审与最终验收，AI 编码代理（ZCode）负责实现与评测执行。评测发现专名检索缺陷并驱动混合检索改造的完整过程（见踩坑记录第一条），是 AI-Native 研发流程的一个实践样本：**评测不只用来打分，更用来驱动工程决策**。
