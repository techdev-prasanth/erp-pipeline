import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

from langgraph.graph import StateGraph, START , END
from langchain_groq import ChatGroq
from typing import TypedDict , List , Literal
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_core.documents import Document
from langchain_cohere import CohereRerank

from config import chroma_db

from ingestion.parser import load_documents , add_to_db
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver




class GraphState(TypedDict):
    query : str
    documents : List[Document]
    generation : str
    retry : int


# setup the models

llm = ChatGroq(model="openai/gpt-oss-120b")
re_ranker_model = CohereRerank(model="rerank-english-v3.0",top_n=10)


# hybrid_search 

def retrieval(state : GraphState):
    """
    using hybrid search BM25 + vector search
    used the re ranker model to rank the raw docs
    
    """
    print("COMES To Retrivel - Node 1")
    query = state["query"]

    # get the chunks from vector db 
    vector_search = chroma_db().as_retriever(search_type="similarity",search_kwargs={"k":3})

    # fetch the document chunks not as vectors
    chunks = load_documents()
    #bm25
    keyword_search = BM25Retriever.from_documents(chunks)
    keyword_search.k = 5

    ensemble = EnsembleRetriever(retrievers=[keyword_search,vector_search],weights=[0.4,0.6])

    raw_docs = ensemble.invoke(query)
    ranked_docs = re_ranker_model.compress_documents(raw_docs,query)
    return {"documents":ranked_docs}






def generate(state : GraphState):
    """Generates final answer using verified state context"""

    query = state["query"]
    documents = state["documents"]
    generation = state["generation"]

    print("COMES To Generate -- Node 2")


    context = "\n\n".join([doc.page_content for doc in documents])

    system_prompt = f"""You are a helpful AI assistant.
        Answer the user query using ONLY the provided document context below.
        If the answer is genuinely not in the context, say "I cannot find that in the document."

        Context:
        {context}

        Query: {query}"""

    agent = create_agent(model="groq:openai/gpt-oss-120b",system_prompt=system_prompt)
    print("------re generate --------")
    response = agent.invoke({"messages": [{"role":"user","content":query}] })
    print("respnse",response["messages"][-1].content)

    return {"generation":response["messages"][-1].content}



def re_write(state: GraphState):
    """Re-phrases the query if retrieval failed or returned poor documents"""

    query = state["query"]
    retries = state["retry"]
    prompt = f"Rephrase this search query to make it better for semantic document search: '{query}'"

    new_query = llm.invoke(prompt).content.strip()

    return {"query":new_query,"retry":retries + 1}


def decsion_maker(state : GraphState):
    """
    1 - check the generated answer grounded to the context - YES / NO
    2. check whether the answer is resolve the query - YES / NO

    
    
    """ 

    print("--- DECISION MAKER ---")

    query = state["query"]
    documents = state["documents"]
    generation = state.get("generation","")
    retries = state.get("retry",0)

    if "cannot find" in generation.lower() or "not mentioned" in generation.lower():
        print("--> Information not in context. Ending loop.")
        return END

    context = "\n\n".join([doc.page_content for doc in documents])

    #1 .check whether hallucination happens
    hallucination_prompt = f"""
    You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \\n Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts,
    Context : {context}
    Generation : {generation}
    """ 

    is_grounded = "yes" in  llm.invoke(hallucination_prompt).content.strip().lower()

    print("is_grounded",is_grounded)

    if not is_grounded and retries < 2:
        print("--> Hallucinated! Re-generating...")
        return "generate"

   
    # 2 retrivel evalutor
    retrieval_evaluator_prompt = f"""
    You are a document retrieval evaluator responsible for checking the relevancy of a retrieved document to the user's question. \\n If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \\n Output a binary score 'yes' or 'no'.",
    Retrieved document:
    Query : {query}
    Generation : {generation}
    """

    is_relevancy = "yes" in llm.invoke(retrieval_evaluator_prompt).content.strip().lower()

    print("Is Relevant:", is_relevancy)

    if not is_relevancy and retries < 2: 
        print("--> Not relevant! Re-writing query...")
        return "re_write"

    print("--> Evaluation passed! Terminating graph.")
    return END
    


workflow = StateGraph(GraphState)

workflow.add_node("retrieve",retrieval)
workflow.add_node("generate",generate)
workflow.add_node("re_write",re_write)

workflow.add_edge(START,"retrieve")
workflow.add_edge("retrieve","generate")

workflow.add_conditional_edges("generate",
                               decsion_maker,
                               {
                                   "generate":"generate",
                                   "re_write":"re_write",
                                   END:END
                               })


workflow.add_edge("re_write","retrieve")

memory = InMemorySaver()
app = workflow.compile(checkpointer=memory)


config = {"configurable":{"thread_id":"user_1"}}
while True:
    query = str(input("ask a question: ")).strip()
    if query == 0: 
        break

    inputs = {
        "query":query,
        "retry":0,
        "generation":None
    }

    for output in app.stream(inputs, config=config):
        for node_name, state_value in output.items():
            print(f"Finished Node: {node_name}")

    # Get final generated response from state
    final_state = app.get_state(config)
    print("\n" + "="*80)
    print("FINAL ANSWER:")
    print(final_state.values.get("generation"))
    print("="*80)