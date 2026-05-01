# ─────────────────────────────────────────────────────────────────────────────
# FILE:       tools/rag_tool.py
# PURPOSE:    Tool 3 of the VN Stock Bot. Searches the local FAISS vector index
#             (built by ingest_docs.py) and returns the top 4 matching text
#             chunks from the VN market knowledge documents.
# CALLED BY:  agent.py — imported alongside the other 2 tools.
# DEPENDS ON: langchain-community  — FAISS vector store wrapper
#             langchain-huggingface — loads the sentence-transformer model
#             sentence-transformers — the actual embedding model weights
#             faiss-cpu            — the underlying index
#             langchain-core       — @tool decorator
# ─────────────────────────────────────────────────────────────────────────────

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ==============================================================================
# CONFIGURATION CONSTANTS
# ==============================================================================

# Must match ingest_docs.py exactly — same model = same 384-dimensional space.
# If these differ, query vectors and stored document vectors are incompatible.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Absolute path to faiss_index/ so this works from any working directory.
# __file__ is this file's path → dirname twice gets the project root.
FAISS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "faiss_index"
)

# How many text chunks to return per query.
TOP_K = 4


# ==============================================================================
# THE TOOL FUNCTION
# ==============================================================================

@tool
def search_market_knowledge(query: str) -> str:
    """Search the local VN stock market knowledge base for rules, regulations,
    and sector information. Uses semantic similarity to find relevant passages.

    USE THIS TOOL when the user asks about:
        - Market rules or regulations ("What are the price limits?")
        - Foreign ownership limits / FOL / room ngoại
        - Settlement cycle / T+2
        - Trading sessions — ATO (At The Open), ATC (At The Close)
        - Stock exchanges — HOSE, HNX, UPCoM differences
        - Sector overviews — banking, real estate, steel, tech, retail
        - FTSE emerging market upgrade / KRX system
        - Beginner questions ("How does the Vietnamese market work?")
        - VN30 index composition or purpose
        - General investing-in-Vietnam questions

    DO NOT use this tool for:
        - Live stock prices → use get_stock_price
        - Current macro data (GDP, inflation) → use get_macro_data

    ARGUMENTS:
        query: The user's question in plain text. English or Vietnamese both work.

    RETURNS:
        A multi-line string with up to 4 relevant text passages, each labeled
        with its source document filename. Returns an error string on failure.
    """

    # --------------------------------------------------------------------------
    # STEP 1: Load the embedding model
    # --------------------------------------------------------------------------
    # Converts the query string into a 384-number vector so FAISS can compare
    # it against stored document vectors. Model weights are cached locally
    # after the first download, so subsequent calls are fast.
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    except Exception as e:
        return (
            f"Could not load the embedding model ({type(e).__name__}). "
            "Ensure sentence-transformers is installed."
        )

    # --------------------------------------------------------------------------
    # STEP 2: Load the FAISS index from disk
    # --------------------------------------------------------------------------
    # FAISS.load_local() reads two files:
    #   faiss_index/index.faiss  — the binary vector index
    #   faiss_index/index.pkl    — the document texts + metadata (pickle)
    # allow_dangerous_deserialization=True is required because loading a pickle
    # is technically a deserialization operation. Safe here because WE wrote
    # this file ourselves via ingest_docs.py.
    try:
        vectorstore = FAISS.load_local(
            FAISS_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception as e:
        return (
            f"Could not load the FAISS index at '{FAISS_DIR}' "
            f"({type(e).__name__}). "
            "Run `python ingest_docs.py` first to build it."
        )

    # --------------------------------------------------------------------------
    # STEP 3: Run similarity search
    # --------------------------------------------------------------------------
    # FAISS converts `query` to a vector, then finds the TOP_K stored chunks
    # with the smallest cosine distance. Returns a list of Document objects.
    try:
        results = vectorstore.similarity_search(query, k=TOP_K)
    except Exception as e:
        return f"Search failed ({type(e).__name__}). Try re-running ingest_docs.py."

    if not results:
        return "No relevant passages found. Re-run ingest_docs.py."

    # --------------------------------------------------------------------------
    # STEP 4: Format results as a readable string
    # --------------------------------------------------------------------------
    output_parts = []
    for i, doc in enumerate(results, start=1):
        # metadata["source"] is the full file path stored at ingest time;
        # basename() strips the directory so we show just the filename.
        source_name = os.path.basename(doc.metadata.get("source", "unknown"))
        block = f"[Result {i} — Source: {source_name}]\n{doc.page_content.strip()}"
        output_parts.append(block)

    return "\n\n".join(output_parts)


# ==============================================================================
# STANDALONE SMOKE TEST
# ==============================================================================
if __name__ == "__main__":
    print("--- Test 1: Foreign ownership limit ---")
    print(search_market_knowledge.invoke({
        "query": "What is the foreign ownership limit for banking stocks?"
    }))

    print("\n--- Test 2: Price limits ---")
    print(search_market_knowledge.invoke({
        "query": "What are the daily price movement limits on HOSE?"
    }))

    print("\n--- Test 3: Sector question ---")
    print(search_market_knowledge.invoke({
        "query": "Which companies are in the banking sector in Vietnam?"
    }))
