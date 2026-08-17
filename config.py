import os 
import sys

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))


from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)



def chroma_db():
    chroma = Chroma(
        embedding_function=embeddings,
        collection_name="knowledgebase_v1",
        persist_directory="chroma.db"
    )
    return chroma



if __name__ == "__main__":
    chroma_db()