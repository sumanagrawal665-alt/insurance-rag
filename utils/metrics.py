import re
import time
import numpy as np
from typing import List, Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def compute_text_similarity(text1: str, text2: str) -> float:
    """Computes cosine similarity between two text strings using TF-IDF."""
    if not text1.strip() or not text2.strip():
        return 0.0
    try:
        vectorizer = TfidfVectorizer().fit_transform([text1, text2])
        vectors = vectorizer.toarray()
        sim = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        return float(np.nan_to_num(sim))
    except Exception:
        return 0.0


def calculate_recall_at_k(retrieved_texts: List[str], ground_truth_keywords: List[str]) -> float:
    """
    Recall@K: Proportion of ground truth keywords present in the retrieved top-K chunks.
    """
    if not ground_truth_keywords:
        return 0.0
    combined_retrieved = " ".join(retrieved_texts).lower()
    matched = sum(1 for kw in ground_truth_keywords if kw.lower() in combined_retrieved)
    return round(matched / len(ground_truth_keywords), 4)


def calculate_precision_at_k(retrieved_texts: List[str], ground_truth_keywords: List[str]) -> float:
    """
    Precision@K: Proportion of top-K retrieved chunks that contain at least one ground truth keyword.
    """
    if not retrieved_texts:
        return 0.0
    relevant_chunks = 0
    for text in retrieved_texts:
        lower_text = text.lower()
        if any(kw.lower() in lower_text for kw in ground_truth_keywords):
            relevant_chunks += 1
    return round(relevant_chunks / len(retrieved_texts), 4)


def calculate_mrr(retrieved_texts: List[str], ground_truth_keywords: List[str]) -> float:
    """
    MRR (Mean Reciprocal Rank): Reciprocal of the rank of the first relevant chunk.
    """
    for rank, text in enumerate(retrieved_texts, start=1):
        lower_text = text.lower()
        if any(kw.lower() in lower_text for kw in ground_truth_keywords):
            return round(1.0 / rank, 4)
    return 0.0


def calculate_context_recall(retrieved_texts: List[str], ideal_answer: str) -> float:
    """
    Context Recall: Cosine similarity between combined retrieved context and the ideal ground truth answer.
    """
    combined_context = " ".join(retrieved_texts)
    return round(compute_text_similarity(combined_context, ideal_answer), 4)


def calculate_context_precision(retrieved_texts: List[str], question: str) -> float:
    """
    Context Precision: Average cosine similarity of each retrieved chunk with respect to the query.
    """
    if not retrieved_texts:
        return 0.0
    scores = [compute_text_similarity(chunk, question) for chunk in retrieved_texts]
    return round(float(np.mean(scores)), 4)


def calculate_answer_relevancy(generated_answer: str, question: str) -> float:
    """
    Answer Relevancy: Semantic similarity between generated answer and input question.
    """
    return round(compute_text_similarity(generated_answer, question), 4)


def calculate_faithfulness(generated_answer: str, retrieved_texts: List[str]) -> float:
    """
    Faithfulness: Measures how well the generated answer is grounded in retrieved context sentences.
    """
    if not generated_answer.strip() or not retrieved_texts:
        return 0.0
    sentences = [s.strip() for s in re.split(r'[.!?]', generated_answer) if len(s.strip()) > 10]
    if not sentences:
        return 1.0
    
    combined_context = " ".join(retrieved_texts)
    grounded_count = 0
    for sentence in sentences:
        sim = compute_text_similarity(sentence, combined_context)
        if sim > 0.15:
            grounded_count += 1
            
    return round(grounded_count / len(sentences), 4)


def evaluate_rag_metrics(
    question: str,
    retrieved_chunks: List[str],
    generated_answer: str,
    ground_truth_keywords: List[str],
    ideal_answer: str,
    retrieval_latency: float,
    total_response_time: float
) -> Dict[str, Any]:
    """
    Aggregates all evaluation metrics for a single RAG query run.
    """
    recall_k = calculate_recall_at_k(retrieved_chunks, ground_truth_keywords)
    precision_k = calculate_precision_at_k(retrieved_chunks, ground_truth_keywords)
    mrr = calculate_mrr(retrieved_chunks, ground_truth_keywords)
    c_recall = calculate_context_recall(retrieved_chunks, ideal_answer)
    c_precision = calculate_context_precision(retrieved_chunks, question)
    a_relevancy = calculate_answer_relevancy(generated_answer, question)
    faithfulness = calculate_faithfulness(generated_answer, retrieved_chunks)

    return {
        "Recall@K": recall_k,
        "Precision@K": precision_k,
        "MRR": mrr,
        "Context Recall": c_recall,
        "Context Precision": c_precision,
        "Answer Relevancy": a_relevancy,
        "Faithfulness": faithfulness,
        "Latency": round(retrieval_latency, 4),
        "Response Time": round(total_response_time, 4)
    }
