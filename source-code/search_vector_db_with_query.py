import os

from langchain.chains.flare.prompts import PROMPT_TEMPLATE
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import OllamaEmbeddings
from dotenv import load_dotenv

load_dotenv()

url = os.getenv("URL")

def search_vector_db_with_query(user_query: str):
    CHROMA_PATH = "chroma"

    # 🔥 LOCAL OLLAMA EMBEDDINGS (must match create_database.py)
    embedding_function = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=url
    )

    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_function
    )

    results = db.similarity_search_with_relevance_scores(user_query, k=7)

    if not results:
        print("Unable to find matching results.")
        return None

    # Relative filtering instead of hard threshold
    top_score = results[0][1]
    filtered_results = [
        (doc, score)
        for doc, score in results
        if score >= top_score * 0.7
    ]

    return filtered_results


def get_context_text(results):
    document_contents = [
        document.page_content for document, _score in results
    ]

    context_text = "\n\n---\n\n".join(document_contents)
    return context_text


def build_prompt(context_text: str, user_query: str):
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(
        context=context_text,
        user_input=user_query,
        response=""
    )

    return prompt
