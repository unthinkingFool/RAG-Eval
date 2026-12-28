from langchain_community.vectorstores import FAISS
from .vectordb import vectorstore
from langchain.tools import tool



retrieved_context=[]

@tool
def collection_info(query:str)->str:
    
    """
    Search the knowledge vector store for the query related context
    and retrieve the most relevant information to answer the user's question
    """
    global retrieved_context

    docs=vectorstore.similarity_search(query=query,k=3)

    retrieved_context=[doc.page_content for doc in docs]
    return "\n".join(retrieved_context)

