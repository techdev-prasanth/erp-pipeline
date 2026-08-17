from langgraph.graph import StateGraph , START , END
from langchain.agents import create_agent
from dotenv import load_dotenv
from typing import TypedDict , Dict
load_dotenv(override=True)


class WikiState(TypedDict):
    answer: str




def wiki_agent(state: WikiState):
    llm = create_agent(model="groq:llama-3.3-70b-versatile")
    response = llm