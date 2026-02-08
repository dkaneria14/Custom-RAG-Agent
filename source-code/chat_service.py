"""
Chat service module that provides the core RAG functionality
This replaces the main.py script for use with the Flask web app
"""
import os

from create_database import load_documents, split_document, save_to_chroma
from search_vector_db_with_query import (
    search_vector_db_with_query,
    get_context_text,
    build_prompt
)
from langchain_community.llms import Ollama
from dotenv import load_dotenv

load_dotenv()

url = os.getenv("URL")


class ChatService:
    def __init__(self):
        # Local Ollama model
        self.model = Ollama(
            model="tinyllama",
            base_url=url
        )
        self.initialized = False

    def initialize_database(self):
        """Initialize the vector database with documents"""
        if not self.initialized:
            print("Loading documents...")
            document = load_documents()
            print("Splitting documents into chunks...")
            chunks = split_document(document)
            print("Saving to Chroma database...")
            save_to_chroma(chunks)
            self.initialized = True
            print("Database initialized successfully!")

    def format_chat_history(self, chat_history):
        """Format chat history for inclusion in prompt"""
        if not chat_history:
            return ""

        formatted_history = "\n\nPrevious conversation:\n"
        for message in chat_history:
            role = message.get("role", "unknown")
            content = message.get("content", "")
            if role == "user":
                formatted_history += f"User: {content}\n"
            elif role == "assistant":
                formatted_history += f"Assistant: {content}\n"

        return formatted_history

    def build_prompt_with_history(self, context_text, user_query, chat_history):
        """Build prompt including chat history for continuity"""
        history_text = self.format_chat_history(chat_history)

        prompt = f"""Answer the question based only on the following context:
{context_text}
{history_text}

---

Current question: {user_query}"""
        return prompt

    def get_response(self, user_query, chat_history=None):
        if chat_history is None:
            chat_history = []

        # Search the vector database
        search_result_vector = search_vector_db_with_query(user_query)

        # No relevant context → LLM only
        if search_result_vector is None:
            history_text = self.format_chat_history(chat_history)
            prompt = f"{history_text}\n\nUser: {user_query}" if history_text else user_query

            response_text = self.model(prompt)

            return {
                "response": response_text,
                "sources": []
            }

        # ✅ Context found → RAG flow
        context_text = get_context_text(search_result_vector)
        prompt_to_llm = self.build_prompt_with_history(
            context_text,
            user_query,
            chat_history
        )

        response_text = self.model(prompt_to_llm)

        sources = [
            doc.metadata.get("source", None)
            for doc, _score in search_result_vector
        ]

        return {
            "response": response_text,
            "sources": sources,
            "context": context_text
        }


# Singleton instance
chat_service = ChatService()
