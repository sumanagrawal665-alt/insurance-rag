from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd

from rag.pipeline import RAGPipeline
from utils.metrics import evaluate_rag_metrics
from config import EVALUATION_BENCHMARK


class RAGEvaluator:
    """
    Evaluator module that runs benchmark test suites against a RAG pipeline instance
    and aggregates retrieval & answer quality metrics.
    """

    def __init__(self, pipeline: RAGPipeline, benchmark: List[Dict[str, Any]] = EVALUATION_BENCHMARK):
        self.pipeline = pipeline
        self.benchmark = benchmark

    def evaluate_benchmark(self) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Runs evaluation on all questions in the benchmark.
        Returns detailed per-question evaluation DataFrame and aggregated metric averages dictionary.
        """
        detailed_results = []
        
        for item in self.benchmark:
            q_id = item["id"]
            question = item["question"]
            keywords = item["ground_truth_keywords"]
            ideal_answer = item["ideal_answer"]

            # Run RAG Pipeline query
            pipeline_output = self.pipeline.run_query(question)
            retrieved_texts = [c["content"] for c in pipeline_output["retrieved_chunks"]]
            generated_answer = pipeline_output["answer"]
            retrieval_latency = pipeline_output["retrieval_latency"]
            total_response_time = pipeline_output["total_response_time"]

            # Calculate individual query metrics
            metrics = evaluate_rag_metrics(
                question=question,
                retrieved_chunks=retrieved_texts,
                generated_answer=generated_answer,
                ground_truth_keywords=keywords,
                ideal_answer=ideal_answer,
                retrieval_latency=retrieval_latency,
                total_response_time=total_response_time
            )

            record = {
                "Question ID": q_id,
                "Question": question,
                "Strategy": self.pipeline.chunk_strategy,
                "Chunk Size": self.pipeline.chunk_size,
                "Overlap": self.pipeline.chunk_overlap,
                "Top K": self.pipeline.top_k,
                **metrics
            }
            detailed_results.append(record)

        df_results = pd.DataFrame(detailed_results)

        # Calculate average metrics across benchmark
        metric_columns = [
            "Recall@K", "Precision@K", "MRR",
            "Context Recall", "Context Precision",
            "Answer Relevancy", "Faithfulness",
            "Latency", "Response Time"
        ]
        
        avg_metrics = {
            col: round(float(df_results[col].mean()), 4) for col in metric_columns if col in df_results
        }
        avg_metrics.update({
            "Strategy": self.pipeline.chunk_strategy,
            "Chunk Size": self.pipeline.chunk_size,
            "Overlap": self.pipeline.chunk_overlap,
            "Top K": self.pipeline.top_k
        })

        return df_results, avg_metrics
