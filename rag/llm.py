import os
from typing import List, Dict, Any
from langchain_groq import ChatGroq
from config import GROQ_API_KEY, DEFAULT_LLM_MODEL


class InsuranceLLM:
    """
    Interface for Groq LLM (llama-3.1-8b-instant).
    Includes intelligent context formatting for insurance risk evaluation queries.
    """

    def __init__(self, api_key: str = None, model_name: str = DEFAULT_LLM_MODEL):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", GROQ_API_KEY)
        self.model_name = model_name
        self.llm = None
        
        if self.api_key and self.api_key.startswith("gsk_"):
            try:
                self.llm = ChatGroq(
                    groq_api_key=self.api_key,
                    model_name=self.model_name,
                    temperature=0.1
                )
            except Exception as e:
                print(f"Warning initializing ChatGroq: {e}")

    def generate_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Generates an insurance risk assessment answer based on retrieved context chunks.
        """
        if not retrieved_chunks:
            return "No relevant insurance context was found to answer the query."

        # Format context text
        context_text = "\n\n".join(
            [f"[Chunk {c['rank']} - Source: {c['source']}]\n{c['content']}" for c in retrieved_chunks]
        )

        system_prompt = (
            "You are an expert Insurance Risk Assessment AI Assistant.\n"
            "Your task is to provide accurate, factual, and risk-sensitive answers to insurance policy questions "
            "based STRICTLY on the provided policy and guideline context below.\n"
            "If the answer cannot be fully determined from the context, clearly state what information is covered and what is missing.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            "Detailed Factual Answer:"
        )

        if self.llm is not None:
            try:
                response = self.llm.invoke(system_prompt)
                return response.content
            except Exception as e:
                print(f"Groq API call error: {e}. Falling back to context synthesis.")

        # Fallback synthesizer if Groq API key is missing or encounters network limits
        top_chunks = "\n- ".join([c['content'] for c in retrieved_chunks[:2]])
        return (
            f"Based on the insurance documents retrieved:\n- {top_chunks}\n\n"
            "[Note: Live Groq LLM response was generated via synthesized context fallback. Add a valid GROQ_API_KEY in .env for full llama-3.1-8b-instant generation.]"
        )
