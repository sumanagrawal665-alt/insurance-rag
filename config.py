import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base Directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = BASE_DIR / "chroma_db"
OUTPUTS_DIR = BASE_DIR / "outputs"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
RESULTS_CSV_PATH = EXPERIMENTS_DIR / "results.csv"

# Ensure required directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

# Models
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_LLM_MODEL = "llama-3.1-8b-instant"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Chunking Configuration
CHUNK_STRATEGIES = [
    "Fixed-size",
    "Recursive Character",
    "Semantic Chunking",
    "Sentence-based",
    "Token-based"
]

CHUNK_SIZES = [128, 256, 512, 768, 1024]
CHUNK_OVERLAPS = [0, 20, 50, 100]
TOP_K_OPTIONS = [3, 5, 10]

DEFAULT_CHUNK_STRATEGY = "Recursive Character"
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5

# Example Benchmark Evaluation Dataset
EVALUATION_BENCHMARK = [
    {
        "id": "q1",
        "question": "What is covered under fire insurance?",
        "ground_truth_keywords": ["fire", "explosion", "lightning", "combustion", "property damage", "dwelling", "smoke"],
        "ideal_answer": "Fire insurance covers loss or damage caused by accidental fire, lightning, gas explosions, smoke damage, and property destruction resulting from firefighting efforts."
    },
    {
        "id": "q2",
        "question": "How is premium calculated?",
        "ground_truth_keywords": ["premium", "risk factor", "sum insured", "deductible", "age", "claim history", "valuation", "rate"],
        "ideal_answer": "Insurance premiums are calculated based on the total sum insured, assessed risk profile, property location, coverage scope, chosen deductibles, and historical claims data."
    },
    {
        "id": "q3",
        "question": "What are exclusions?",
        "ground_truth_keywords": ["exclusions", "war", "intentional damage", "wear and tear", "nuclear risk", "fraud", "illegal acts", "pre-existing"],
        "ideal_answer": "Exclusions are specific risks, hazards, or circumstances explicitly not covered by the insurance policy, such as deliberate acts, war, nuclear hazards, normal wear and tear, and fraudulent claims."
    },
    {
        "id": "q4",
        "question": "What documents are required for claim settlement?",
        "ground_truth_keywords": ["documents", "claim form", "FIR", "repair estimates", "medical bills", "policy copy", "proof of loss", "inspection report"],
        "ideal_answer": "Claim settlement requires a completed claim form, original insurance policy, police FIR (if applicable), proof of loss, repair estimates, photographic evidence, and formal surveyor reports."
    },
    {
        "id": "q5",
        "question": "How is flood damage evaluated?",
        "ground_truth_keywords": ["flood", "water level", "surveyor", "structural integrity", "submergence", "depreciation", "salvage value"],
        "ideal_answer": "Flood damage is evaluated by certified loss surveyors inspecting water crest levels, structural impact, damaged inventory, machinery submergence duration, salvage assessment, and applicable policy deductibles."
    }
]
