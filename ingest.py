# -*- coding: utf-8 -*-
"""文档入库脚本（离线操作）：加载数据 → 分块 → 向量化 → 写入 Chroma。

与在线服务分离的原因：
- 嵌入计算慢且按 token 计费，不该在服务启动或请求路径里做；
- 服务启动只加载现成的向量库，改语料后重跑本脚本即可，服务代码不用动。

用法：python ingest.py
"""
import glob
import os

from dotenv import load_dotenv

load_dotenv()

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_crag_db")
COLLECTION_NAME = "agentic_rag_collection"

CHUNK_SIZE = 300   # 100 太碎，一条事实会被切成两半导致检索到的片段缺上下文；
CHUNK_OVERLAP = 50  # 300 在当前语料上基本一个 chunk 一条完整知识


def main():
    docs = []
    for pdf_path in glob.glob("./data/*.pdf"):
        docs.extend(PyPDFLoader(pdf_path).load())
    for txt_path in glob.glob("./data/*.txt"):
        docs.extend(TextLoader(txt_path, encoding="utf-8").load())
    print(f"加载 {len(docs)} 个原始文档")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"分块后共 {len(chunks)} 条（chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}）")

    embedding = ZhipuAIEmbeddings(
        model="embedding-3",
        api_key=os.getenv("zhipuai_api_key"),
    )
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=PERSIST_DIR,
    )
    # 全量重建：语料变更是少数情况，重建比增量删除+插入更简单可靠
    vectorstore.reset_collection()
    vectorstore.add_documents(chunks)
    print(f"向量库已重建并写入 {PERSIST_DIR}（collection: {COLLECTION_NAME}）")


if __name__ == "__main__":
    main()
