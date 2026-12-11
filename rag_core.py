# -*- coding: utf-8 -*-
"""CRAG 问答流水线核心模块。

设计决策：
1. 入库与服务分离：本模块只加载现成的向量库，不重建。文档入库是离线操作（ingest.py），
   服务启动只做一次"加载向量库 + 初始化模型"，之后每个请求复用。
2. 确定性流水线：入口固定为 retrieve，而不是让 LLM 自主决定"要不要检索"。
   原因：agent 式入口有非确定性——同一问题可能直接用参数记忆回答（绕过检索），
   导致评测时检索命中率、改写重试成功率这类指标无法归因。牺牲一点灵活性换取可评测性。
3. 自定义 State：在 question 之外显式维护 sources（引用溯源）和 retried（是否触发改写），
   供 API 层返回给调用方、供评测脚本统计。
4. 改写只允许一轮：grade 不通过时改写重试一次，仍不通过就走兜底节点直接承认无法回答。
   否则超纲问题会陷入"检索→评分→改写→再检索"的无限循环。
5. temperature=0：事实型问答，压低随机性，保证评测可复现。
6. 混合检索：评测发现密集向量对专名区分度弱（"凯文·杜兰特"问题的目标 chunk 只排第
   14/19——不同球星的 chunk 语义高度相似，向量分不开），改用"向量召回 top4 + BM25
   关键词召回 top6 去重合并"。BM25 用字符 bigram 分词（中文无需 jieba），能精确命中
   专名；这是工业界 hybrid retrieval 的标准做法。
"""
import os
import re
from functools import lru_cache
from typing import List, Literal, TypedDict

from dotenv import load_dotenv

load_dotenv()

from langchain_chroma import Chroma
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

COLLECTION_NAME = "agentic_rag_collection"


class RAGState(TypedDict):
    """图的状态。answer/sources/retried 是对外可观测的字段。"""

    question: str
    retried: bool          # 是否触发过"改写重试"
    context: str           # 检索到的上下文拼接
    sources: List[dict]    # [{"doc_name": ..., "snippet": ...}]
    answer: str


class GradeDocuments(BaseModel):
    """文档相关性评分的结构化输出。"""

    binary_score: str = Field(description="文档是否与问题相关，相关'yes'，否则'no'")


GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n"
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, "
    "grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question."
)

REWRITE_PROMPT = (
    "Look at the input and try to reason about the underlying semantic intent / meaning.\n"
    "Here is the initial question:"
    "\n ------- \n"
    "{question}"
    "\n ------- \n"
    "Formulate an improved question. Rewrite it in the same language as the original."
)

GENERATE_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise. Answer in Chinese.\n"
    "Question: {question} \n"
    "Context: {context}"
)

FALLBACK_ANSWER = "抱歉，当前知识库中没有找到足以回答该问题的相关资料，无法回答这个问题。"


def _bigram_tokens(text: str) -> list[str]:
    """字符 bigram 分词：中文无空格分词，bigram 让 BM25 能匹配任意连续子串（如专名）。"""
    text = re.sub(r"\s+", "", text)
    return [text[i:i + 2] for i in range(len(text) - 1)]


@lru_cache(maxsize=1)
def get_hybrid_retriever():
    """混合检索器（进程内单例）：向量召回 + BM25 关键词召回，去重合并。

    BM25 的语料直接从 Chroma 库里拉回已入库的 chunk——保证两路检索的是同一份语料，
    服务仍然只依赖向量库这一个数据源。
    """
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_crag_db")
    embedding = ZhipuAIEmbeddings(
        model="embedding-3",
        api_key=os.getenv("zhipuai_api_key"),
    )
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=persist_dir,
    )
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    stored = vectorstore.get()
    stored_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored["documents"], stored["metadatas"])
    ]
    bm25_retriever = BM25Retriever.from_documents(
        stored_docs, preprocess_func=_bigram_tokens, k=6,
    )

    def retrieve(query: str) -> list[Document]:
        vec_docs = vector_retriever.invoke(query)
        kw_docs = bm25_retriever.invoke(query)
        merged, seen = [], set()
        for d in vec_docs + kw_docs:  # 向量结果优先，BM25 补充专名命中，按内容去重
            if d.page_content not in seen:
                seen.add(d.page_content)
                merged.append(d)
        return merged[:8]

    return retrieve


@lru_cache(maxsize=None)
def build_rag_graph(mode: str = "crag"):
    """构建 CRAG 图（mode="crag"）或朴素 RAG 图（mode="naive"，消融对照组）。

    naive 模式：检索 → 直接生成，去掉相关性评分和改写路由，用于消融对比实验。
    """
    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=os.getenv("DeepSeek_API_KEY"),
        base_url=os.getenv("Base_URL"),
        temperature=0,
    )
    hybrid_retrieve = get_hybrid_retriever()

    def retrieve(state: RAGState) -> dict:
        docs = hybrid_retrieve(state["question"])
        context = "\n\n".join(d.page_content for d in docs)
        sources = [
            {
                "doc_name": os.path.basename(d.metadata.get("source", "unknown")),
                "snippet": d.page_content[:100],
            }
            for d in docs
        ]
        return {"context": context, "sources": sources}

    def grade_documents(state: RAGState) -> Literal["generate_answer", "rewrite_question", "generate_fallback"]:
        """条件边：LLM 给检索结果打分，决定走生成、改写还是兜底。"""
        prompt = GRADE_PROMPT.format(question=state["question"], context=state["context"])
        response = llm.with_structured_output(GradeDocuments).invoke(
            [{"role": "user", "content": prompt}]
        )
        if response.binary_score == "yes":
            return "generate_answer"
        # 已改写过一轮还不相关 → 兜底，防止无限循环
        return "generate_fallback" if state.get("retried") else "rewrite_question"

    def rewrite_question(state: RAGState) -> dict:
        """改写问题后重新检索（相当于用户换了个问法）。"""
        prompt = REWRITE_PROMPT.format(question=state["question"])
        response = llm.invoke([{"role": "user", "content": prompt}])
        return {"question": response.content, "retried": True}

    def generate_answer(state: RAGState) -> dict:
        prompt = GENERATE_PROMPT.format(question=state["question"], context=state["context"])
        response = llm.invoke([{"role": "user", "content": prompt}])
        return {"answer": response.content}

    def generate_fallback(state: RAGState) -> dict:
        """兜底：固定文案承认无法回答，不再调 LLM——省一次调用且保证不编造。"""
        return {"answer": FALLBACK_ANSWER}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rewrite_question", rewrite_question)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("generate_fallback", generate_fallback)

    graph.add_edge(START, "retrieve")

    if mode == "naive":
        # 消融对照：不做评分、不改写，检索到什么直接生成
        graph.add_edge("retrieve", "generate_answer")
        graph.add_edge("generate_answer", END)
    else:
        graph.add_conditional_edges("retrieve", grade_documents)
        graph.add_edge("rewrite_question", "retrieve")
        graph.add_edge("generate_answer", END)
        graph.add_edge("generate_fallback", END)

    return graph.compile()


if __name__ == "__main__":
    # 冒烟测试：python rag_core.py "NBA总冠军最多的球队是哪支？"
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "NBA总冠军最多的球队是哪支？"
    result = build_rag_graph("crag").invoke({"question": question})
    print("答案:", result["answer"])
    print("引用:", [s["doc_name"] for s in result["sources"]])
    print("改写重试:", result.get("retried", False))
