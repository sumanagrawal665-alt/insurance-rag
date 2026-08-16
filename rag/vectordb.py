import shutil
import time
from pathlib import Path
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_chroma import Chroma
from rag.embeddings import get_embedding_model
from config import VECTOR_DB_DIR, DEFAULT_EMBEDDING_MODEL


class VectorDBManager:
    """Manages ChromaDB collections, persistent storage, DB rebuilds, and similarity search."""

    def __init__(self, persist_dir: Path = VECTOR_DB_DIR, embedding_model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.persist_dir = Path(persist_dir)
        self.embedding_model_name = embedding_model_name
        self.embeddings = get_embedding_model(embedding_model_name)
        self.vector_store = None

    def reset_db(self):
        """Completely clears the persistent Chroma vector store directory."""
        if self.persist_dir.exists():
            try:
                shutil.rmtree(self.persist_dir)
                time.sleep(0.2)
            except Exception as e:
                print(f"Warning clearing vector db dir: {e}")
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store = None

    def build_vector_db(self, documents: List[Document], collection_name: str = "insurance_risk") -> Chroma:
        """
        Recreates and populates the vector store with provided document chunks.
        """
        self.reset_db()
        if not documents:
            raise ValueError("No document chunks provided to build vector database.")

        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.persist_dir),
            collection_name=collection_name
        )
        return self.vector_store

    def get_vector_db(self, collection_name: str = "insurance_risk") -> Chroma:
        """Loads existing Chroma vector store instance."""
        if self.vector_store is None:
            self.vector_store = Chroma(
                persist_directory=str(self.persist_dir),
                embedding_function=self.embeddings,
                collection_name=collection_name
            )
        return self.vector_store

    def similarity_search_with_score(self, query: str, top_k: int = 5) -> Tuple[List[Tuple[Document, float]], float]:
        """
        Performs similarity search against Chroma DB and measures retrieval latency.
        Returns ((document, distance_score), retrieval_time_seconds).
        """
        store = self.get_vector_db()
        start_time = time.time()
        results = store.similarity_search_with_score(query, k=top_k)
        latency = time.time() - start_time
        return results, latency
