import functions_framework
from dotenv import load_dotenv
from flask import Request
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.chat_models import init_chat_model
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import List, Dict, Any


@functions_framework.http
def call_llm(request: Request) -> Dict[str, Any]:
    load_dotenv()

    request_args = request.args
    ai = request_args["ai"]
    user_query = request_args["query"]

    llm = None

    if ai == "openai":
        llm = init_chat_model(model="gpt-4o", model_provider="openai")
    else:
        llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0.9)

    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=user_query)
    ]
    response = llm.invoke(messages)
    output = response.content

    return {"response": output}


if __name__ == "__main__":
    pass
