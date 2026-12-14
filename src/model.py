import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    try:
        return HuggingFaceEmbeddings(model_name=model_name)
    except RuntimeError as error:
        if "client has been closed" not in str(error).lower():
            raise

        # huggingface_hub shares its HTTP client; recreate it if a previous
        # transient request left that client closed, then retry model loading.
        from huggingface_hub import close_session

        close_session()
        return HuggingFaceEmbeddings(model_name=model_name)


def get_llm():

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        temperature=0
    )
