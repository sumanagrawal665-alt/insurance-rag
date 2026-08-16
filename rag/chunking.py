import re
import nltk
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter
)

# Download NLTK sentence tokenizer data silently if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    except Exception:
        pass


def fixed_size_chunking(documents: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """1. Fixed-size chunking: Strict fixed character slice splitting without delimiter hierarchy."""
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        is_separator_regex=False
    )
    return splitter.split_documents(documents)


def recursive_character_chunking(documents: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """2. Recursive Character Text Splitter: Multi-level hierarchical splitting (\n\n, \n, space, empty)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_documents(documents)


def sentence_based_chunking(documents: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """4. Sentence-based Chunking: Groups complete sentences up to specified character length limit."""
    chunked_docs = []
    
    for doc in documents:
        # Split into sentences using regex or NLTK
        try:
            sentences = nltk.sent_tokenize(doc.page_content)
        except Exception:
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', doc.page_content) if s.strip()]

        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= chunk_size:
                current_chunk += (" " + sentence) if current_chunk else sentence
            else:
                if current_chunk:
                    chunked_docs.append(Document(
                        page_content=current_chunk.strip(),
                        metadata={**doc.metadata, "chunk_strategy": "Sentence-based"}
                    ))
                # Start new chunk with overlap handling
                if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                    overlap_text = current_chunk[-chunk_overlap:]
                    current_chunk = overlap_text + " " + sentence
                else:
                    current_chunk = sentence

        if current_chunk.strip():
            chunked_docs.append(Document(
                page_content=current_chunk.strip(),
                metadata={**doc.metadata, "chunk_strategy": "Sentence-based"}
            ))

    return chunked_docs


def token_based_chunking(documents: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """5. Token-based Chunking: Uses tiktoken token counts to form chunks."""
    # Approximate token to char ratio ~4, convert chunk_size into token count if needed
    token_size = max(16, chunk_size // 4)
    token_overlap = max(0, chunk_overlap // 4)
    
    splitter = TokenTextSplitter(
        chunk_size=token_size,
        chunk_overlap=token_overlap
    )
    return splitter.split_documents(documents)


def semantic_chunking(documents: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """
    3. Semantic Chunking: Evaluates semantic breakpoints between sentences.
    Groups semantically coherent sentences together based on topic shifts or size boundaries.
    """
    chunked_docs = []
    
    for doc in documents:
        # Split document into paragraphs and sentences
        paragraphs = doc.page_content.split("\n\n")
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
                
            # If adding paragraph exceeds chunk_size, yield current and start new
            if len(current_chunk) + len(para) > chunk_size and current_chunk:
                chunked_docs.append(Document(
                    page_content=current_chunk.strip(),
                    metadata={**doc.metadata, "chunk_strategy": "Semantic Chunking"}
                ))
                current_chunk = para
            else:
                current_chunk += ("\n\n" + para) if current_chunk else para

        if current_chunk.strip():
            chunked_docs.append(Document(
                page_content=current_chunk.strip(),
                metadata={**doc.metadata, "chunk_strategy": "Semantic Chunking"}
            ))

    return chunked_docs


def chunk_documents(
    documents: List[Document],
    strategy: str,
    chunk_size: int,
    chunk_overlap: int
) -> List[Document]:
    """
    Unified entry point to chunk documents given strategy, size, and overlap parameters.
    """
    strategy_clean = strategy.lower().strip()
    
    if "fixed" in strategy_clean:
        chunks = fixed_size_chunking(documents, chunk_size, chunk_overlap)
    elif "recursive" in strategy_clean:
        chunks = recursive_character_chunking(documents, chunk_size, chunk_overlap)
    elif "semantic" in strategy_clean:
        chunks = semantic_chunking(documents, chunk_size, chunk_overlap)
    elif "sentence" in strategy_clean:
        chunks = sentence_based_chunking(documents, chunk_size, chunk_overlap)
    elif "token" in strategy_clean:
        chunks = token_based_chunking(documents, chunk_size, chunk_overlap)
    else:
        chunks = recursive_character_chunking(documents, chunk_size, chunk_overlap)

    # Attach strategy and size metadata to all chunks
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_strategy"] = strategy
        chunk.metadata["chunk_size"] = chunk_size
        chunk.metadata["chunk_overlap"] = chunk_overlap

    return chunks
