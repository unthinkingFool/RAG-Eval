import os
from typing import List
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE=500
CHUNK_OVERLAP=150

def extract_text_to_chunks(file_path:str)->List[str]:

    "extract text from the pdf and return the chunks from the string"

    docs = PyMuPDFLoader(file_path="../docs/company.pdf").load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = text_splitter.split_documents(docs)

    return chunks



