import os 
import sys

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))


from langchain.agents import create_agent
from config import embeddings,chroma_db
from dotenv import load_dotenv

load_dotenv(override=True)



retriever = chroma_db().as_retriever(search_type="similarity", search_kwargs={"k":5})


while True:
    query = str(input("ask a question: "))

    if query == 0: 
        break
    else:
            

        docs = retriever.invoke(query)



        context = "\\n\\n".join([doc.page_content for doc in docs])
        
        print("-----------")
        print()
        for i,j in enumerate(context.split("\\n\\n")):
            print(f"chunk {i}:", j)
            print()
        print("-----------")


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

        chat_llm = create_agent(model="groq:llama-3.3-70b-versatile",system_prompt=prompt)

        response = chat_llm.invoke({
                            "messages":[{
                                "role":"user",
                                "content":f""" Context: {context}  Question: {query}  """
                            }
                            ]
                        })

        print(80*"=")
        print(response["messages"][-1].content)
        print(80*"=")





