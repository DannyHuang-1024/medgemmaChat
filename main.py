from utils import fetch_pubmed_documents
from utils import get_key_word
import config

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatZhipuAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


embeddings = ZhipuAIEmbeddings(
    model="embedding-3",
)

vectorstore = FAISS.load_local("./data/faiss_index", embeddings, allow_dangerous_deserialization=True)

retriever = vectorstore.as_retriever()

template = """Answer the question based only on the following context:
{context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

llm = ChatZhipuAI(
    model_name = "glm-4.7",
    temperature= 0
)

chain = (
    {"context" : retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

question = "Recently I have headache, with my eye uncomfortable, what sickness may I have?"
answer = chain.invoke(question)

print("User: ", question)
print("Anser: ", answer)