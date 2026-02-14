import numpy as np
import config

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatZhipuAI
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_core.load import dumps, loads


# pip install biopython
from Bio import Entrez

Entrez.email = "main532488@gmail.com"
Entrez.api_key = "c19da19752f97ada0d2517c3dba56f219208"

def fetch_pubmed_documents(keyword, max_results=5):
    """
    搜索 PubMed 并直接返回 LangChain Document 对象列表
    """
    # 1. Search: 获取 ID 列表
    print(f"正在搜索: {keyword}...")
    try:
        search_handle = Entrez.esearch(
            db="pubmed", 
            term=keyword, 
            retmax=max_results, 
            sort="relevance"
        )
        search_results = Entrez.read(search_handle)
        search_handle.close()
        
        id_list = search_results["IdList"]
        if not id_list:
            return []
            
        # 2. Fetch: 获取详细 XML 数据
        # 注意：这里使用 retmode="xml" 以便精确解析
        fetch_handle = Entrez.efetch(
            db="pubmed", 
            id=",".join(id_list), 
            rettype="xml", 
            retmode="xml"
        )
        articles = Entrez.read(fetch_handle)['PubmedArticle']
        fetch_handle.close()
        
        documents = []
        
        # 3. Parse & Convert: 转换为 Document 对象
        for article in articles:
            citation = article['MedlineCitation']
            article_data = citation['Article']
            
            # --- 提取核心内容 (Page Content) ---
            title = article_data.get('ArticleTitle', 'No Title')
            
            # 处理摘要 (摘要可能是列表或多段落，需要合并)
            abstract_list = article_data.get('Abstract', {}).get('AbstractText', [])
            if abstract_list:
                # 某些摘要带有标签（如 Methods, Results），转为字符串
                abstract_text = "\n".join([str(text) for text in abstract_list])
            else:
                abstract_text = "No Abstract Available."
            
            # 组合成模型阅读的文本
            page_content = f"Title: {title}\n\nAbstract:\n{abstract_text}"
            
            # --- 提取元数据 (Metadata) ---
            pmid = str(citation['PMID'])
            journal = article_data.get('Journal', {}).get('Title', 'Unknown Journal')
            
            # 尝试提取年份
            try:
                pub_date = article_data.get('Journal', {}).get('JournalIssue', {}).get('PubDate', {})
                year = pub_date.get('Year', 'Unknown Year')
            except:
                year = "Unknown"

            metadata = {
                "source": pmid,      # 很多向量库要求 source 字段
                "title": title,
                "journal": journal,
                "year": year,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            }
            
            # 创建 Document 对象
            doc = Document(page_content=page_content, metadata=metadata)
            documents.append(doc)
            
        return documents

    except Exception as e:
        print(f"发生错误: {e}")
        return []
    
    
def get_key_word(question : str):
    def clean_queries(text):
        """
        Separate answers into a list
        """
        lines = text.split("\n")
        cleaned = [line.strip() for line in lines if line.strip()]
        cleaned = [line for line in cleaned if len(line) < 200] 
        return cleaned
    
    template = ("You are an AI language model assistant. "
    "Your task is to summarize a long text of question from a "
    "patient or a medical consultant. You need to summarize it"
    "to a medical keyword. This keyword is used to search related papers, "
    "documents, or pages\n \n"
    "Please provide 3 different related keywords at the same time, use newline to separate them"
    "Do not include serial numbers."
    "User's question : {question}")
    
    prompt = ChatPromptTemplate.from_template(template)
    
    generate_key_word = (
        prompt
        | ChatZhipuAI(model="glm-4.6", temperature=0)
        | StrOutputParser()
        | clean_queries
    )
    
    return generate_key_word.invoke({"question" : question})
    

def get_unique_union(documents: list[list]):
    """ 
    Unique union of retrieved docs 
    The main purpose of this function is to 
    	1. remove duplicate documents from multiple lists
    	2. return a list containing all unique documents.
    """
    # Flatten list of lists, and convert each Document to string
    flattened_docs = [dumps(doc) for sublist in documents for doc in sublist]
    # Get unique documents
    unique_docs = list(set(flattened_docs))
    # Return
    return [loads(doc) for doc in unique_docs]