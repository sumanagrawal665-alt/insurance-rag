import os
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from rag.pipeline import RAGPipeline
from rag.evaluation import RAGEvaluator
from config import (
    CHUNK_STRATEGIES,
    CHUNK_SIZES,
    CHUNK_OVERLAPS,
    TOP_K_OPTIONS,
    RESULTS_CSV_PATH,
    OUTPUTS_DIR,
    EVALUATION_BENCHMARK
)

# Configure plot styles
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
sns.set_theme(style="darkgrid")


def generate_experiment_plots(df_results: pd.DataFrame, output_dir: Path = OUTPUTS_DIR) -> Dict[str, str]:
    """
    Generates research grade visualization plots from benchmark experiment results.
    Saves plots as high-resolution PNGs in the outputs/ directory.
    Returns dictionary mapping plot names to file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_plots = {}

    if df_results.empty:
        return generated_plots

    # 1. Chunk Size vs Retrieval Accuracy (Recall@K and Context Recall)
    fig, ax = plt.subplots(figsize=(8, 5))
    size_grp = df_results.groupby('Chunk Size')[['Recall@K', 'Context Recall', 'Precision@K']].mean().reset_index()
    ax.plot(size_grp['Chunk Size'], size_grp['Recall@K'], marker='o', linewidth=2.5, label='Recall@K', color='#1f77b4')
    ax.plot(size_grp['Chunk Size'], size_grp['Context Recall'], marker='s', linewidth=2.5, label='Context Recall', color='#ff7f0e')
    ax.plot(size_grp['Chunk Size'], size_grp['Precision@K'], marker='^', linewidth=2.5, label='Precision@K', color='#2ca02c')
    ax.set_title('Impact of Chunk Size on Retrieval Accuracy Metrics', fontsize=13, fontweight='bold')
    ax.set_xlabel('Chunk Size (Characters / Tokens)', fontsize=11)
    ax.set_ylabel('Score (0.0 - 1.0)', fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=True)
    fig.tight_layout()
    p1 = output_dir / "chunk_size_vs_accuracy.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    generated_plots["Chunk Size vs Accuracy"] = str(p1)

    # 2. Chunk Size vs Latency
    fig, ax = plt.subplots(figsize=(8, 5))
    lat_grp = df_results.groupby('Chunk Size')[['Latency', 'Response Time']].mean().reset_index()
    ax.plot(lat_grp['Chunk Size'], lat_grp['Latency'], marker='o', linewidth=2.5, label='Retrieval Latency (s)', color='#e377c2')
    ax.plot(lat_grp['Chunk Size'], lat_grp['Response Time'], marker='d', linewidth=2.5, label='Total Response Time (s)', color='#d62728')
    ax.set_title('Chunk Size vs Retrieval Latency & Response Time', fontsize=13, fontweight='bold')
    ax.set_xlabel('Chunk Size', fontsize=11)
    ax.set_ylabel('Time (Seconds)', fontsize=11)
    ax.legend(frameon=True)
    fig.tight_layout()
    p2 = output_dir / "chunk_size_vs_latency.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    generated_plots["Chunk Size vs Latency"] = str(p2)

    # 3. Chunk Strategy Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(9, 5))
    strat_grp = df_results.groupby('Strategy')[['Recall@K', 'Precision@K', 'MRR', 'Context Recall']].mean().reset_index()
    strat_melted = strat_grp.melt(id_vars='Strategy', var_name='Metric', value_name='Score')
    sns.barplot(data=strat_melted, x='Strategy', y='Score', hue='Metric', ax=ax, palette='viridis')
    ax.set_title('Performance Comparison across Chunking Strategies', fontsize=13, fontweight='bold')
    ax.set_xlabel('Chunking Strategy', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=True, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.xticks(rotation=15)
    fig.tight_layout()
    p3 = output_dir / "chunk_strategy_comparison.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    generated_plots["Chunk Strategy Comparison"] = str(p3)

    # 4. Precision vs Recall Scatter Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df_results,
        x='Recall@K',
        y='Precision@K',
        hue='Strategy',
        size='Chunk Size',
        sizes=(40, 200),
        ax=ax,
        alpha=0.85,
        palette='Set2'
    )
    ax.set_title('Precision@K vs Recall@K Tradeoff by Strategy & Chunk Size', fontsize=13, fontweight='bold')
    ax.set_xlabel('Recall@K', fontsize=11)
    ax.set_ylabel('Precision@K', fontsize=11)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.tight_layout()
    p4 = output_dir / "precision_vs_recall.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    generated_plots["Precision vs Recall"] = str(p4)

    # 5. MRR Comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    mrr_grp = df_results.groupby(['Strategy', 'Chunk Size'])['MRR'].mean().reset_index()
    sns.barplot(data=mrr_grp, x='Chunk Size', y='MRR', hue='Strategy', ax=ax, palette='crest')
    ax.set_title('Mean Reciprocal Rank (MRR) by Chunk Size and Strategy', fontsize=13, fontweight='bold')
    ax.set_xlabel('Chunk Size', fontsize=11)
    ax.set_ylabel('MRR Score', fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.tight_layout()
    p5 = output_dir / "mrr_comparison.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    generated_plots["MRR Comparison"] = str(p5)

    return generated_plots


def run_research_experiment_suite(
    strategies: List[str] = None,
    chunk_sizes: List[int] = None,
    overlaps: List[int] = None,
    top_ks: List[int] = None,
    output_csv: Path = RESULTS_CSV_PATH,
    quick_mode: bool = False
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Executes an automated grid-search research experiment suite evaluating combinations of
    chunk strategies, sizes, overlaps, and top_k settings.
    Saves compiled metric results into results.csv and generates graphs in outputs/.
    """
    strategies = strategies or CHUNK_STRATEGIES
    chunk_sizes = chunk_sizes or CHUNK_SIZES
    overlaps = overlaps or CHUNK_OVERLAPS
    top_ks = top_ks or TOP_K_OPTIONS

    if quick_mode:
        # Reduced parameter set for fast demonstration execution
        strategies = strategies[:3]
        chunk_sizes = [256, 512, 1024]
        overlaps = [20, 50]
        top_ks = [3, 5]

    all_experiment_records = []
    
    # Initialize RAG Pipeline
    pipeline = RAGPipeline(
        chunk_strategy=strategies[0],
        chunk_size=chunk_sizes[0],
        chunk_overlap=overlaps[0],
        top_k=top_ks[0]
    )
    pipeline.initialize_and_build()

    total_runs = len(strategies) * len(chunk_sizes) * len(overlaps) * len(top_ks)
    print(f"Starting research experiment grid search: {total_runs} combinations...")

    run_counter = 0
    for strat in strategies:
        for size in chunk_sizes:
            for overlap in overlaps:
                # Skip invalid overlap >= size
                if overlap >= size:
                    continue
                for tk in top_ks:
                    run_counter += 1
                    print(f"[{run_counter}/{total_runs}] Strategy: {strat} | Size: {size} | Overlap: {overlap} | Top-K: {tk}")

                    pipeline.update_config(
                        chunk_strategy=strat,
                        chunk_size=size,
                        chunk_overlap=overlap,
                        top_k=tk,
                        rebuild=True
                    )

                    evaluator = RAGEvaluator(pipeline)
                    _, avg_metrics = evaluator.evaluate_benchmark()
                    all_experiment_records.append(avg_metrics)

    df_compiled = pd.DataFrame(all_experiment_records)
    
    # Save CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_compiled.to_csv(output_csv, index=False)
    print(f"Experiment results saved to {output_csv}")

    # Generate graphs
    plot_paths = generate_experiment_plots(df_compiled, OUTPUTS_DIR)
    
    return df_compiled, plot_paths


if __name__ == "__main__":
    # Run a quick demonstration sweep if executed directly
    df_res, plots = run_research_experiment_suite(quick_mode=True)
    print(f"Completed experiment suite with {len(df_res)} evaluated grid configurations.")
