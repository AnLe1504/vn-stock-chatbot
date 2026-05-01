"""
================================================================================
FILE:         ingest_docs.py
PURPOSE:      One-shot setup script. Reads every .txt file in docs/, splits
              the text into chunks, runs each chunk through a multilingual
              embedding model, and writes the resulting vectors + text +
              metadata into a FAISS index at faiss_index/.
CALLED BY:    Run manually by the developer (you) once before the first
              time the chatbot starts. Re-run only when docs/ contents change.
              NOT called from agent.py — agent.py only READS faiss_index/.
DEPENDS ON:   langchain-community  → DirectoryLoader / TextLoader / FAISS
              langchain-text-splitters → RecursiveCharacterTextSplitter
              langchain-huggingface → HuggingFaceEmbeddings
              faiss-cpu            → the underlying vector index
              sentence-transformers → the actual embedding model
              First run: downloads the embedding model (~470MB) from HuggingFace
              into the local cache (~/.cache/huggingface). Subsequent runs reuse it.
================================================================================
"""

# ==============================================================================
# IMPORTS
# ==============================================================================

# Load .env so HF_TOKEN and other secrets are available as environment
# variables before HuggingFace libraries try to read them.
from dotenv import load_dotenv
load_dotenv()   # must run before importing HuggingFace libraries

# `Path` gives us platform-safe filesystem paths.
from pathlib import Path

# `DirectoryLoader` walks a folder and loads every matching file as a
# LangChain `Document`. `TextLoader` is the per-file loader for .txt files.
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# `RecursiveCharacterTextSplitter` cuts long text into chunks.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# `HuggingFaceEmbeddings` wraps sentence-transformers: text → 384-number vector.
from langchain_huggingface import HuggingFaceEmbeddings

# `FAISS` is LangChain's wrapper around Facebook's FAISS vector index.
# Unlike ChromaDB, FAISS is pure Python/NumPy — no native server, no process
# exit bugs. save_local() / load_local() handle persistence.
from langchain_community.vectorstores import FAISS


# ==============================================================================
# CONFIGURATION CONSTANTS
# ==============================================================================

DOCS_DIR = "docs"

# Where the FAISS index will be saved. Two files are written:
#   faiss_index/index.faiss  — the binary vector index
#   faiss_index/index.pkl    — the document texts + metadata (pickle)
PERSIST_DIR = "faiss_index"

# Must match the model used in rag_tool.py — same model = same vector space.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def main():
    """Build the FAISS knowledge base from docs/ in 5 sequential steps."""

    # --------------------------------------------------------------------------
    # STEP 1: Load documents from docs/ folder
    # --------------------------------------------------------------------------
    print(f"[1/5] Loading .txt files from {DOCS_DIR}/ ...")
    loader = DirectoryLoader(
        DOCS_DIR,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"      Loaded {len(documents)} document(s).")
    if len(documents) == 0:
        raise RuntimeError(f"No .txt files found in {DOCS_DIR}/.")

    # --------------------------------------------------------------------------
    # STEP 2: Split into chunks
    # --------------------------------------------------------------------------
    print(f"[2/5] Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}) ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", "", ": ", "; "],
    )
    chunks = splitter.split_documents(documents)
    print(f"      Produced {len(chunks)} chunk(s).")

    # --------------------------------------------------------------------------
    # STEP 3: Load the embedding model
    # --------------------------------------------------------------------------
    print(f"[3/5] Loading embedding model: {EMBEDDING_MODEL_NAME} ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    print("      Embedding model ready.")

    # --------------------------------------------------------------------------
    # STEP 4: Build FAISS index and embed chunks
    # --------------------------------------------------------------------------
    # FAISS.from_documents() embeds every chunk and builds an in-memory index.
    # save_local() then writes two files to PERSIST_DIR:
    #   index.faiss — binary vector index (for fast nearest-neighbor search)
    #   index.pkl   — Python pickle of Document objects (texts + metadata)
    # This is pure Python; no background threads, no process exit.
    print(f"[4/5] Embedding chunks and writing FAISS index to {PERSIST_DIR}/ ...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    Path(PERSIST_DIR).mkdir(exist_ok=True)
    vectorstore.save_local(PERSIST_DIR)
    print(f"      FAISS index saved.")

    # --------------------------------------------------------------------------
    # STEP 5: Confirm success
    # --------------------------------------------------------------------------
    # Reload from disk to prove the save worked, then count stored docs.
    # FAISS.load_local() requires allow_dangerous_deserialization=True because
    # it loads a pickle file — safe here since we just wrote it ourselves.
    reloaded = FAISS.load_local(
        PERSIST_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    count = reloaded.index.ntotal   # FAISS native attr: number of indexed vectors
    print(f"[5/5] Verification:")
    print(f"      Stored {count} vector(s) in FAISS index.")

    if count != len(chunks):
        print(
            f"      WARNING: stored count ({count}) != split chunks ({len(chunks)})."
        )

    print()
    print("      Smoke query: 'foreign ownership limit'")
    sample_results = reloaded.similarity_search("foreign ownership limit", k=1)
    if sample_results:
        top = sample_results[0]
        snippet = top.page_content[:200].replace("\n", " ")
        source = top.metadata.get("source", "unknown")
        print(f"      → top match (source: {source}):")
        print(f"        {snippet}...")
    else:
        print("      → WARNING: smoke query returned no results.")

    print()
    print("Done. The chatbot's RAG tool can now query faiss_index/.")


if __name__ == "__main__":
    main()
