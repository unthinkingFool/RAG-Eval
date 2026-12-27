import os
from dotenv import load_dotenv
load_dotenv()


from tools import collection_info
from objects import ANSWER
from prompt import SYSTEM_PROMPT
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

llm=ChatGroq(
    model="openai/gpt-oss-20b"
)
structured_llm = llm.with_structured_output(
    ANSWER,
    method="json_schema"
)

agent=create_agent(
    model=llm,
    tools=[collection_info],
    system_prompt=SYSTEM_PROMPT,
)

def ask(question:str)->dict:
    """
    Answe the user's question using the context retrieved from the pdf only
    """
    
    result=agent.invoke({
        "messages":[HumanMessage(content=question)]
    })

    final_message = result["messages"][-1].content

    structured_result = structured_llm.invoke(
        final_message
    )

    return structured_result

response=ask("what is the revenue model")
print(response)