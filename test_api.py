import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

def main():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the project .env file.")

    question = "What is the Indian Constitution? Explain in 250 words."
    llm = ChatGroq(
        temperature=0,
        groq_api_key=api_key,
        model="openai/gpt-oss-120b",
    )
    response = llm.invoke(question)
    print(response.content)


if __name__ == "__main__":
    main()
