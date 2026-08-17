import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
try:
    from multiprocess import resource_tracker
    resource_tracker._resource_tracker._stop = lambda *args, **kwargs: None
except (ImportError, AttributeError):
    pass
import pandas as pd
from dotenv import load_dotenv
load_dotenv(override=True)
from ragas import evaluate


from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

import asyncio
from langchain_groq import ChatGroq
from ragas.llms.base import llm_factory
from ragas.embeddings.base import embedding_factory
from datasets import Dataset
from ragas.run_config import RunConfig
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# LLM as judge
import os
from openai import OpenAI



def evaluater():
    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )

    eval_llm = llm_factory(
        model="openai/gpt-oss-120b",
        provider="openai",
        client=client
    )

    # eval_embeddings = embedding_factory(model="gemini-embedding-001",provider="google")
    eval_embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

    sample_data = {
        "user_input": [
            "what is the college name",
            "Who is the principal of the college?",
            "Where was the program organized?",
        ],
        "retrieved_contexts": [
            [
                "The program was organized by the respected Dignitaries of AJKKSAPTC. Dr. P. Ramesh, Principal, AJKKSAPTC."
            ],
            [
                "Dr. P. Ramesh, Principal, AJKKSAPTC was the chief guest at the event."
            ],
            [
                "The event took place at the main auditorium of AJKKSAPTC, Salem campus."
            ],
        ],
        "response": [
            "The college mentioned in the document is AJKKSAPTC.",
            "The principal of the college is Dr. P. Ramesh.",
            "The program was organized at the main auditorium of AJKKSAPTC, Salem campus.",
        ],
        "reference": [
            "AJKKSAPTC",
            "Dr. P. Ramesh",
            "AJKKSAPTC main auditorium, Salem campus",
        ],
    }

    data_set = Dataset.from_dict(sample_data)

    run_config = RunConfig(max_retries=2,max_workers=1)

    # metrics =[
    #         ContextPrecision(llm=eval_llm), 
    #         ContextRecall(llm=eval_llm), 
    #         Faithfulness(llm=eval_llm), 
    #         AnswerRelevancy(llm=eval_llm,embeddings=eval_embeddings),
    #         ]

    metrics = [
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    ]
    results =evaluate(
            dataset=data_set,
            metrics=metrics,
            llm=eval_llm,
            embeddings=eval_embeddings,
            run_config=run_config,
            raise_exceptions=True
    )
    df = results.to_pandas()
    df.to_csv("D:\\learnings\\ai_learning\\ai_projects\\erp-pipeline\\documents\\score.csv",index=False)
    print(
        df[
            [
                "user_input",
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
            ]
        ]
    )



if __name__ == "__main__":
    evaluater()
