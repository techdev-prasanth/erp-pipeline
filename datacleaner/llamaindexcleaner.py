from llama_index.llms.groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)

import os

GROQ_API_KEY = os.getenv("GROQ_API_KEY") 

groq = Groq(model="llama-3.3-70b-versatile",api_key=GROQ_API_KEY)

res = groq.complete("what is apple ?")

print(res)