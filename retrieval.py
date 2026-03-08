import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.chat_message_histories import ChatMessageHistory

#load embedding model
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#load vectorDB
def load_vector_db(persist_directory="db"):
    embeddings = get_embeddings()
    vectorDB = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    return vectorDB



llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_tokens=None,
    timeout=350,
    max_retries=2
)


#system prompt
SYSTEM_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, say you don't know. "
    "Use three sentences maximum and keep the answer concise. "
    "Always say 'Thanks for asking!' at the end."
)

system_message = SystemMessage(content=SYSTEM_PROMPT)


#get history
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


#generate response
vectorDB = load_vector_db()
def generate_response(question, session_id="rag-session"):


    docs = vectorDB.similarity_search_with_score(question, k=5)

    _docs = pd.DataFrame(
        [(question, doc[0].page_content, doc[0].metadata.get("source"),
          doc[0].metadata.get("page"), doc[1]) for doc in docs],
        columns=["query", "paragraph", "document", "page_number", "relevant_score"]
    )

    context = "\n\n".join(_docs["paragraph"])

    history = get_session_history(session_id)

    messages = [system_message]

    for msg in history.messages:
        messages.append(msg)

    messages.append(HumanMessage(content=f"{context}\n\n{question}"))

    result = llm.invoke(messages)

    history.add_user_message(question)
    history.add_ai_message(result.content)

    return result.content



if __name__ == "__main__":

    if "GROQ_API_KEY" not in os.environ:
        raise ValueError("Please set GROQ_API_KEY environment variable")

    while True:
        user_question = input("Enter your question (type 'exit' to quit): ")

        if user_question.lower() == "exit":
            break

        answer = generate_response(user_question, session_id="user12")