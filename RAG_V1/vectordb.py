from langchain_community.embeddings import HuggingFaceEmbeddings
from .file_reader import extract_text_to_chunks
from langchain_community.vectorstores import FAISS
from pathlib import Path

db_path = Path("vectordb")
FILE_PATH="../docs/company.pdf"

embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": "cpu"},  
        encode_kwargs={"normalize_embeddings": True},  
    )


if not db_path.exists():

    print("Creating FAISS vector database...")

    chunks = extract_text_to_chunks(FILE_PATH)
   
    
    vectorstore = FAISS.from_documents(
        chunks,
        embedding=embeddings,
    )

    vectorstore.save_local(str(db_path))

    print("Vector database created successfully!")

else:

    print("Loading existing FAISS vector database...")

    
    vectorstore = FAISS.load_local(
        str(db_path),
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("Vector database loaded successfully!")






