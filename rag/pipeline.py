import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document

from rag.loader import load_pdf_documents
from rag.chunking import chunk_documents
from rag.vectordb import VectorDBManager
from rag.retriever import InsuranceRetriever
from rag.llm import InsuranceLLM
from config import (
    DEFAULT_CHUNK_STRATEGY,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K
)


class RAGPipeline:
    """
    End-to-end RAG orchestrator for Insurance Risk Evaluation.
    Handles document ingestion, dynamic chunking, vector database rebuilds, context retrieval, and answer generation.
    """

    def __init__(
        self,
        file_paths: List[Path] = None,
        chunk_strategy: str = DEFAULT_CHUNK_STRATEGY,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        top_k: int = DEFAULT_TOP_K,
        groq_api_key: str = None
    ):
        self.file_paths = file_paths
        self.chunk_strategy = chunk_strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        
        self.raw_documents: List[Document] = []
        self.chunked_documents: List[Document] = []
        
        self.db_manager = VectorDBManager()
        self.retriever = InsuranceRetriever(self.db_manager)
        self.llm = InsuranceLLM(api_key=groq_api_key)

    def initialize_and_build(self):
        """Loads documents, chunks them according to current strategy/size/overlap, and rebuilds Chroma DB."""
        self.raw_documents = load_pdf_documents(self.file_paths)
        self.chunked_documents = chunk_documents(
            documents=self.raw_documents,
            strategy=self.chunk_strategy,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        self.db_manager.build_vector_db(self.chunked_documents)

    def update_config(
        self,
        chunk_strategy: str = None,
        chunk_size: int = None,
        chunk_overlap: int = None,
        top_k: int = None,
        rebuild: bool = True
    ):
        """Updates pipeline hyperparameters and triggers DB rebuild if chunking parameters changed."""
        changed = False
        if chunk_strategy is not None and chunk_strategy != self.chunk_strategy:
            self.chunk_strategy = chunk_strategy
            changed = True
        if chunk_size is not None and chunk_size != self.chunk_size:
            self.chunk_size = chunk_size
            changed = True
        if chunk_overlap is not None and chunk_overlap != self.chunk_overlap:
            self.chunk_overlap = chunk_overlap
            changed = True
        if top_k is not None:
            self.top_k = top_k

        if changed and rebuild:
            self.initialize_and_build()

    def run_query(self, query: str) -> Dict[str, Any]:
        """
        Executes a single RAG query:
        Retrieves context -> generates answer via LLM -> measures latencies.
        """
        start_total = time.time()
        
        # 1. Retrieve chunks & measure retrieval latency
        retrieved_chunks, retrieval_latency = self.retriever.retrieve(query, top_k=self.top_k)
        
        # 2. LLM Answer Generation
        start_llm = time.time()
        answer = self.llm.generate_answer(query, retrieved_chunks)
        llm_latency = time.time() - start_llm
        
        total_time = time.time() - start_total
        
        return {
            "query": query,
            "retrieved_chunks": retrieved_chunks,
            "answer": answer,
            "retrieval_latency": round(retrieval_latency, 4),
            "llm_latency": round(llm_latency, 4),
            "total_response_time": round(total_time, 4),
            "chunk_strategy": self.chunk_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "total_chunks_in_db": len(self.chunked_documents)
        }
