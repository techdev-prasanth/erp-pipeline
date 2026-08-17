from langchain.agents import create_agent
from pydantic import BaseModel
class QueryStructure(BaseModel):
    response : str


def query_generator(times=3,query=None):
    prompt = """ 
        You are a helpful Query Multiplier agent. 
        Your task is to analyze a given user query and generate exactly 3 highly relevant, distinct search query variations. Focus on expanding the search intent by incorporating synonyms, alternative phrasings, and specific sub-topics.

Output Format:
Present only the 3 queries as a numbered list without extra conversational fluff.
        """

    model = create_agent(model="groq:llama-3.1-8b-instant",system_prompt=prompt)
    
    model_call = model.invoke({"messages":query})
    response = model_call["messages"][-1].content

    print("="*80)
    print("exanpned queryes:",response)
    return response