from typing import List, Dict, Any, Tuple
from rag.vectordb import VectorDBManager


class InsuranceRetriever:
    """Wrapper class for retrieving top-K relevant chunks with similarity metrics."""

    def __init__(self, db_manager: VectorDBManager):
        self.db_manager = db_manager

    def retrieve(self, query: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], float]:
        """
        Retrieves top_k chunks for a query.
        Returns formatted list of chunk dicts and retrieval latency in seconds.
        """
        results_with_scores, latency = self.db_manager.similarity_search_with_score(query, top_k=top_k)
        
        formatted_chunks = []
        for rank, (doc, score) in enumerate(results_with_scores, start=1):
            # Chroma score is distance metric (L2/cosine distance). Normalize similarity score for display
            similarity_score = round(max(0.0, 1.0 - float(score)), 4)
            formatted_chunks.append({
                "rank": rank,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "distance": round(float(score), 4),
                "similarity_score": similarity_score,
                "metadata": doc.metadata
            })
            
        return formatted_chunks, latency
