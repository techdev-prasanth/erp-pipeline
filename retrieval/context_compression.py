from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain.agents import create_agent

from langchain_chroma import Chroma

def compressor(docs,query,ret):
    """  
    work as context compressor ,
    """
    model = create_agent(model="groq:openai/gpt-oss-120b")

    llm_compressor = LLMChainExtractor.from_llm(model) 

    retriver = Chroma().as_retriever()
    compressor_retriver = ContextualCompressionRetriever(
        base_compressor=llm_compressor,
        base_retriever=retriver
    )

    return compressor_retriver.invoke(query)



