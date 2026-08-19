import os 
import sys

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))


from langchain.agents import create_agent
from config import embeddings,chroma_db
from dotenv import load_dotenv
from ingestion.parser import load_documents , final_doc

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain.tools import tool
from langchain_cohere import CohereRerank
#
from multi_query import query_generator
from langgraph.checkpoint.memory import InMemorySaver 

load_dotenv(override=True)


@tool
def meta_data_filter():
    """ 
    filter the data by the meta data , use appopriate meta data
    """

    pass

#hybrid search using both dense and sparse retrieval methods


def hybrid_search(docs=final_doc,keyword_weight=0.4,vector_weight=0.6,query=None):
    """ 
    docs : final_doc comes from the parser.py . returns final chunked docs 
    keyword_weight: 0.4 will be 40%
    vector_weight=0.6 will be 60% 
    """
    #final_doc 

    #vector search   uses dense
    vector_search = chroma_db().as_retriever(
        search_type="similarity",
        search_kwargs={"k":3,
                       "filter":{
            "source":"D:\\learnings\\ai_learning\\ai_projects\\erp-pipeline\\documents\\prasanth_Resume.pdf",
                        
                       }},
    )

    #bm25 keyword searhc uses spars
    keyword_search = BM25Retriever.from_documents(docs)
    keyword_search.k = 3

    #ensimble retirver
    ensemble_retriever = EnsembleRetriever(retrievers=[keyword_search,vector_search],weights=[keyword_weight,vector_weight])

    return ensemble_retriever.invoke(query)




while True:
    query = str(input("ask a question: "))

    if query == 0: 
        break
    else:
        print("OG query")
        # query = query_generator(query=query)


        docs = hybrid_search(query=query)

      
        
        #apply the coher reranker model
        re_ranker = CohereRerank(model="rerank-english-v3.0",top_n=10)
        ranked_docs = re_ranker.compress_documents(docs,query)


        context = "\\n\\n".join([ranked_doc.page_content for ranked_doc in ranked_docs])
        
     
        prompt = """
       You are a helpful AI assistant.
Answer the user query using ONLY the provided document context below.
Note that words or headings in the document context might be joined together without spaces. Read carefully.

If the answer is genuinely not in the context, say "I cannot find that in the document."

Context:
{context}

User Query:
{query}
        """

        config = {"configurable":{"thread_id":"user_1"}}
                  
        chat_llm = create_agent(model="groq:openai/gpt-oss-120b",
                                system_prompt=prompt,
                                checkpointer=InMemorySaver(config))

        response = chat_llm.invoke({
                            "messages":[{
                                "role":"user",
                                "content":f""" Context: {ranked_docs}  Question: {query}  """
                            }
                            ]
                        })

        print("="*80)
        print(response["messages"][-1].content)
        print(response)
      
    



