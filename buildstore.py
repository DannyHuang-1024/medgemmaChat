"""
构建医学向量数据库脚本
从 catalog.json 读取疾病/症状列表，搜索 PubMed 文献，去重后保存到本地 FAISS 向量库
"""
import json
import os
from utils import fetch_pubmed_documents, get_unique_union
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import FAISS
import config


def load_catalog(catalog_path: str) -> list[str]:
    """从 catalog.json 加载关键词列表"""
    with open(catalog_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 合并 diseases 和 symptoms
    keywords = []
    if "diseases" in data:
        keywords.extend(data["diseases"])
    if "symptoms" in data:
        keywords.extend(data["symptoms"])
    if "others" in data:
        keywords.extend(data["others"])

    return keywords


def build_vectorstore(
    catalog_path: str = "./resources/catalog.json",
    output_dir: str = "./data/faiss_index",
    max_results_per_keyword: int = 10,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
):
    """
    构建并保存向量数据库

    Args:
        catalog_path: catalog.json 文件路径
        output_dir: FAISS 向量库保存目录
        max_results_per_keyword: 每个关键词最多获取的文献数
        chunk_size: 文本分块大小
        chunk_overlap: 分块重叠大小
    """
    # 1. 加载关键词
    print("=" * 50)
    print("步骤 1/5: 加载关键词目录")
    print("=" * 50)
    keywords = load_catalog(catalog_path)
    print(f"成功加载 {len(keywords)} 个关键词\n")

    # 2. 搜索文献
    print("=" * 50)
    print("步骤 2/5: 搜索 PubMed 文献")
    print("=" * 50)
    all_doc_lists = []
    for i, keyword in enumerate(keywords, 1):
        print(f"[{i}/{len(keywords)}] 正在搜索: {keyword}...")
        docs = fetch_pubmed_documents(keyword, max_results=max_results_per_keyword)
        if docs:
            all_doc_lists.append(docs)
            print(f"    → 获取 {len(docs)} 篇文献")
        else:
            print(f"    → 无结果")

    print(f"\n搜索完成，共获取 {len(all_doc_lists)} 个文档列表\n")

    # 3. 去重
    print("=" * 50)
    print("步骤 3/5: 文档去重")
    print("=" * 50)
    unique_docs = get_unique_union(all_doc_lists)
    print(f"去重后剩余 {len(unique_docs)} 篇唯一文档\n")

    # 4. 文本分块
    print("=" * 50)
    print("步骤 4/5: 文本分块")
    print("=" * 50)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    splits = text_splitter.split_documents(unique_docs)
    print(f"分块完成，共 {len(splits)} 个文本块\n")

    # 5. 构建并保存向量库
    print("=" * 50)
    print("步骤 5/5: 构建向量库并保存")
    print("=" * 50)
    print("正在生成嵌入向量...")

    embeddings = ZhipuAIEmbeddings(model="embedding-3")

    # 智谱 AI API 限制: 单次最多 64 条，需要分批处理
    BATCH_SIZE = 64

    # 用第一批初始化向量库
    vectorstore = FAISS.from_documents(
        documents=splits[:BATCH_SIZE],
        embedding=embeddings,
    )

    # 分批添加剩余文档
    remaining_splits = splits[BATCH_SIZE:]
    total_batches = (len(splits) + BATCH_SIZE - 1) // BATCH_SIZE
    current_batch = 2

    for i in range(0, len(remaining_splits), BATCH_SIZE):
        batch = remaining_splits[i:i + BATCH_SIZE]
        print(f"    → 处理批次 {current_batch}/{total_batches} ({len(batch)} 个文本块)")
        vectorstore.add_documents(batch)
        current_batch += 1

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 保存到本地
    print(f"正在保存向量库到: {output_dir}")
    vectorstore.save_local(output_dir)

    print("\n" + "=" * 50)
    print("✅ 向量库构建完成!")
    print(f"   - 保存位置: {os.path.abspath(output_dir)}")
    print(f"   - 文档数量: {len(unique_docs)}")
    print(f"   - 文本块数: {len(splits)}")
    print(f"   - 关键词数: {len(keywords)}")
    print("=" * 50)

    return vectorstore


if __name__ == "__main__":
    # 构建向量库
    build_vectorstore(
        catalog_path="./resources/catalog.json",
        output_dir="./data/faiss_index",
        max_results_per_keyword=10,  # 每个关键词获取10篇文献
        chunk_size=1000,
        chunk_overlap=200
    )