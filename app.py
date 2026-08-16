import os
import time
from pathlib import Path
import pandas as pd
import streamlit as st

from config import (
    CHUNK_STRATEGIES,
    CHUNK_SIZES,
    CHUNK_OVERLAPS,
    TOP_K_OPTIONS,
    DEFAULT_CHUNK_STRATEGY,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K,
    DATA_DIR,
    OUTPUTS_DIR,
    RESULTS_CSV_PATH,
    EVALUATION_BENCHMARK
)
from rag.pipeline import RAGPipeline
from rag.evaluation import RAGEvaluator
from experiments.experiment import generate_experiment_plots, run_research_experiment_suite

# Page Config
st.set_page_config(
    page_title="Insurance RAG Benchmark - Chunking & Retrieval Evaluation",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design Aesthetics
st.markdown("""
<style>
    /* Dark glassmorphism theme styling */
    .stApp {
        background-color: #0e1117;
        color: #e0e6ed;
    }
    
    .main-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }
    
    .main-title {
        color: #38bdf8;
        font-size: 26px;
        font-weight: 700;
        margin: 0;
    }
    
    .main-subtitle {
        color: #94a3b8;
        font-size: 14px;
        margin-top: 6px;
    }

    .metric-card {
        background: #1e293b;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #334155;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    
    .metric-val {
        font-size: 22px;
        font-weight: 700;
        color: #38bdf8;
    }
    
    .metric-lbl {
        font-size: 12px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .chunk-box {
        background: #1e293b;
        border-left: 4px solid #38bdf8;
        padding: 14px;
        border-radius: 6px;
        margin-bottom: 12px;
        border-top: 1px solid #334155;
        border-right: 1px solid #334155;
        border-bottom: 1px solid #334155;
    }

    .chunk-header {
        font-weight: 600;
        color: #f8fafc;
        font-size: 14px;
        margin-bottom: 6px;
        display: flex;
        justify-content: space-between;
    }

    .similarity-badge {
        background: #0284c7;
        color: #ffffff;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 11px;
    }

    .answer-box {
        background: #0f172a;
        border: 1px solid #38bdf8;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "pipeline" not in st.session_state:
    with st.spinner("Initializing RAG Pipeline and Vector Database..."):
        pipeline = RAGPipeline(
            chunk_strategy=DEFAULT_CHUNK_STRATEGY,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            top_k=DEFAULT_TOP_K
        )
        pipeline.initialize_and_build()
        st.session_state.pipeline = pipeline
        st.session_state.db_rebuilt = True

if "last_results" not in st.session_state:
    st.session_state.last_results = None

# Header Banner
st.markdown("""
<div class="main-header">
    <div class="main-title">🛡️ Insurance Risk Evaluation RAG Benchmark</div>
    <div class="main-subtitle">Evaluating the Impact of Chunk Size and Chunking Strategy on Retrieval Quality and Answer Relevancy</div>
</div>
""", unsafe_allow_html=True)

# SIDEBAR CONTROLS
st.sidebar.header("⚙️ RAG Hyperparameters")

# Groq API Key Input
api_key_env = os.getenv("GROQ_API_KEY", "")
groq_api_key = st.sidebar.text_input(
    "Groq API Key (llama-3.1-8b-instant)",
    value=api_key_env,
    type="password",
    help="Enter Groq API Key for live LLM responses"
)

st.sidebar.divider()

# PDF Document Upload
st.sidebar.subheader("📄 Document Repository")
uploaded_files = st.sidebar.file_uploader(
    "Upload Custom Insurance PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

saved_pdf_paths = []
if uploaded_files:
    for u_file in uploaded_files:
        save_path = DATA_DIR / u_file.name
        with open(save_path, "wb") as f:
            f.write(u_file.read())
        saved_pdf_paths.append(save_path)
    st.sidebar.success(f"Uploaded {len(uploaded_files)} PDF(s) to data directory.")

st.sidebar.divider()

# Strategy & Chunk Size Controls
st.sidebar.subheader("📐 Chunking Configuration")

chunk_strategy = st.sidebar.radio(
    "Chunking Strategy",
    options=CHUNK_STRATEGIES,
    index=CHUNK_STRATEGIES.index(st.session_state.pipeline.chunk_strategy)
)

chunk_size = st.sidebar.select_slider(
    "Chunk Size (Characters / Tokens)",
    options=CHUNK_SIZES,
    value=st.session_state.pipeline.chunk_size
)

chunk_overlap = st.sidebar.select_slider(
    "Chunk Overlap",
    options=CHUNK_OVERLAPS,
    value=st.session_state.pipeline.chunk_overlap
)

top_k = st.sidebar.select_slider(
    "Top K Retrieved Chunks",
    options=TOP_K_OPTIONS,
    value=st.session_state.pipeline.top_k
)

# Vector DB Rebuild Action
if st.sidebar.button("🔄 Rebuild Vector Database", type="primary", use_container_width=True):
    with st.spinner("Rebuilding Vector Database with new chunking settings..."):
        file_paths = saved_pdf_paths if saved_pdf_paths else list(DATA_DIR.glob("*.pdf"))
        st.session_state.pipeline = RAGPipeline(
            file_paths=file_paths,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            groq_api_key=groq_api_key
        )
        st.session_state.pipeline.initialize_and_build()
        st.session_state.db_rebuilt = True
        st.sidebar.success(f"Vector DB rebuilt with {len(st.session_state.pipeline.chunked_documents)} chunks!")


# MAIN DASHBOARD TABS
tab_qa, tab_research = st.tabs(["💬 Q&A & Retrieval Inspector", "📊 Research Benchmark & Visualizations"])

# TAB 1: Q&A INTERFACE
with tab_qa:
    st.markdown("### Ask Insurance Policy & Risk Questions")
    
    # Preset sample questions
    st.markdown("**Sample Benchmark Questions:**")
    cols_q = st.columns(5)
    sample_qs = [
        "What is covered under fire insurance?",
        "How is premium calculated?",
        "What are exclusions?",
        "What documents are required for claim settlement?",
        "How is flood damage evaluated?"
    ]
    
    selected_query = ""
    for idx, (col, q_text) in enumerate(zip(cols_q, sample_qs)):
        if col.button(f"Q{idx+1}", help=q_text, use_container_width=True):
            selected_query = q_text

    user_query = st.text_input(
        "Enter custom question or choose from above:",
        value=selected_query if selected_query else "What is covered under fire insurance?"
    )

    if st.button("🚀 Run Retrieval & Generate Answer", type="primary"):
        if not user_query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Executing similarity search & LLM generation..."):
                st.session_state.pipeline.update_config(
                    chunk_strategy=chunk_strategy,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    top_k=top_k,
                    rebuild=False
                )
                if groq_api_key:
                    st.session_state.pipeline.llm.api_key = groq_api_key
                
                results = st.session_state.pipeline.run_query(user_query)
                st.session_state.last_results = results

    # Display Query Results
    if st.session_state.last_results:
        res = st.session_state.last_results
        
        st.markdown("---")
        st.markdown("#### 🎯 LLM Risk Evaluation Response")
        st.markdown(f"""
        <div class="answer-box">
            <div style="color: #38bdf8; font-weight: 600; margin-bottom: 8px;">Generated Risk Assessment:</div>
            <div style="font-size: 15px; leading: 1.6;">{res['answer']}</div>
        </div>
        """, unsafe_allow_html=True)

        # Performance summary metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-card"><div class="metric-val">{res["total_chunks_in_db"]}</div><div class="metric-lbl">Total Chunks in DB</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><div class="metric-val">{res["top_k"]}</div><div class="metric-lbl">Top-K Retrieved</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><div class="metric-val">{res["retrieval_latency"]}s</div><div class="metric-lbl">Retrieval Latency</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric-card"><div class="metric-val">{res["total_response_time"]}s</div><div class="metric-lbl">Total Response Time</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 🔍 Retrieved Document Chunks & Similarity Scores")
        
        for chunk in res["retrieved_chunks"]:
            st.markdown(f"""
            <div class="chunk-box">
                <div class="chunk-header">
                    <span>Rank #{chunk['rank']} | Source: {chunk['source']}</span>
                    <span class="similarity-badge">Similarity: {chunk['similarity_score']} (Dist: {chunk['distance']})</span>
                </div>
                <div style="color: #cbd5e1; font-size: 13.5px;">{chunk['content']}</div>
            </div>
            """, unsafe_allow_html=True)


# TAB 2: RESEARCH BENCHMARK & VISUALIZATIONS
with tab_research:
    st.markdown("### 🔬 Research Experiment Benchmarks & Visualizations")
    
    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        if st.button("🧪 Run Automated Research Experiment Suite", type="primary"):
            with st.spinner("Running grid search experiment across strategies & sizes..."):
                df_exp, plots = run_research_experiment_suite(quick_mode=True)
                st.success(f"Completed experiment suite with {len(df_exp)} evaluated grid configurations!")

    st.markdown("---")
    
    # Display Visualizations
    st.markdown("#### 📈 Research Graphs")
    
    # Check if plot files exist, if not generate them from current results.csv
    if RESULTS_CSV_PATH.exists():
        df_results_csv = pd.read_csv(RESULTS_CSV_PATH)
        plot_dict = generate_experiment_plots(df_results_csv, OUTPUTS_DIR)
    else:
        plot_dict = {}

    if plot_dict:
        g_cols = st.columns(2)
        plot_items = list(plot_dict.items())
        for idx, (title, img_path) in enumerate(plot_items):
            col_target = g_cols[idx % 2]
            with col_target:
                st.markdown(f"**{title}**")
                st.image(img_path, use_column_width=True)
    else:
        st.info("No graphs found. Click 'Run Automated Research Experiment Suite' above to generate plots.")

    st.markdown("---")
    st.markdown("#### 📋 Grid Search Results Table (`experiments/results.csv`)")
    
    if RESULTS_CSV_PATH.exists():
        df_csv = pd.read_csv(RESULTS_CSV_PATH)
        st.dataframe(df_csv, use_container_width=True)
        st.download_button(
            "📥 Download Results CSV",
            data=df_csv.to_csv(index=False),
            file_name="rag_chunking_research_results.csv",
            mime="text/csv"
        )
