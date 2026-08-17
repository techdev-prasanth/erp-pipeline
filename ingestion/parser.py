
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter



DOCUMENT = "D:\\learnings\\ai_learning\\ai_projects\\erp-pipeline\\documents\\growthlabfinal.pdf"

def documents(docs=DOCUMENT):
    loader = PyMuPDFLoader(docs)

    loaded_docs = loader.load()

    chunk = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

    final_chunk = chunk.split_documents(loaded_docs)

    return final_chunk



documents = documents()
print("Documents loaded and chunked successfully.",len(documents))

def add_to_db(): 
    from config import chroma_db

    db = chroma_db().add_documents(documents)
    print("Documents added to the database successfully.",db)
    return db



if __name__ == "__main__":
    add_to_db()