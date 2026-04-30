"""
================================================================================
FILE:         ingest_docs.py
PURPOSE:      One-shot setup script. Reads every .txt file in docs/, splits
              the text into chunks, runs each chunk through a multilingual
              embedding model, and writes the resulting vectors + text +
              metadata into a persistent ChromaDB at chroma_db/.
CALLED BY:    Run manually by the developer (you) once before the first
              time the chatbot starts. Re-run only when docs/ contents change.
              NOT called from agent.py — agent.py only READS chroma_db/.
DEPENDS ON:   langchain-community  → DirectoryLoader / TextLoader
              langchain-text-splitters → RecursiveCharacterTextSplitter
              langchain-huggingface → HuggingFaceEmbeddings (wraps sentence-transformers)
              langchain-chroma     → Chroma (LangChain's interface to ChromaDB)
              chromadb             → the underlying vector DB
              sentence-transformers → the actual embedding model
              First run: downloads the embedding model (~470MB) from HuggingFace
              into the local cache (~/.cache/huggingface). Subsequent runs reuse it.
================================================================================
"""

# ==============================================================================
# IMPORTS
# ==============================================================================

# `Path` gives us platform-safe filesystem paths. We use it instead of raw
# strings so this script works whether you're on macOS, Linux, or Windows.
from pathlib import Path

# `DirectoryLoader` walks a folder and loads every matching file as a
# LangChain `Document`. `TextLoader` is the per-file loader for .txt files.
# We pass TextLoader to DirectoryLoader so it knows HOW to read each file.
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# `RecursiveCharacterTextSplitter` cuts long text into chunks. "Recursive"
# means it tries to split on natural boundaries first (paragraphs, then
# sentences, then words) before resorting to mid-word cuts.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# `HuggingFaceEmbeddings` is a LangChain wrapper around the sentence-transformers
# library. Its job: take a chunk of text, return a 384-number vector.
from langchain_huggingface import HuggingFaceEmbeddings

# `Chroma` is LangChain's wrapper around the chromadb vector database.
# We use the .from_documents() class method to build the DB in one call.
from langchain_chroma import Chroma


# ==============================================================================
# CONFIGURATION CONSTANTS
# ==============================================================================
# Defining these at the top (instead of hardcoded inside function calls) makes
# them easy to find and tweak. If you ever change the docs folder name or
# swap embedding models, you edit one line here, not several scattered ones.

# Folder containing the source .txt files we want to index.
DOCS_DIR = "docs"

# Where ChromaDB will persist its database files. This folder is .gitignored —
# anyone cloning the repo regenerates it by running this script.
PERSIST_DIR = "chroma_db"

# The embedding model name. This specific model:
#   - Outputs 384-dimensional vectors (each chunk → 384 numbers)
#   - Was trained on 50+ languages including Vietnamese
#   - Is small (~120MB params) and fast on CPU
# If you swap this for a different model, you MUST re-run this script —
# query-time embeddings and stored embeddings must come from the same model.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Chunk size in CHARACTERS (not tokens). 500 is a good middle ground for
# expository prose: roughly 70-100 tokens, comfortably under the model's
# 512-token cap, and small enough that a retrieved chunk is "about" one topic.
CHUNK_SIZE = 500

# Chunk overlap = how many trailing characters of one chunk are repeated as
# the leading characters of the next chunk. 50 chars (~10% overlap) prevents
# a sentence that crosses a chunk boundary from being lost. Without overlap,
# "The FOL for banks is" might end one chunk and "30%" start the next; with
# overlap, both chunks contain the full statement.
CHUNK_OVERLAP = 50


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
# We wrap the work in a function called from `if __name__ == "__main__":` so
# the file can also be imported (e.g. for tests) without auto-running.

def main():
    """Build the ChromaDB knowledge base from docs/ in 5 sequential steps."""

    # --------------------------------------------------------------------------
    # STEP 1: Load documents from docs/ folder
    # --------------------------------------------------------------------------
    # DirectoryLoader walks DOCS_DIR for files matching the glob pattern,
    # then uses the loader_cls (TextLoader) to read each one. Each file
    # becomes a langchain Document object with:
    #   .page_content → the file's text
    #   .metadata     → {"source": "<filepath>"} — added automatically
    # The metadata is the key reason we use TextLoader: when chunks are
    # retrieved later, we still know which file they came from for citation.
    print(f"[1/5] Loading .txt files from {DOCS_DIR}/ ...")
    loader = DirectoryLoader(
        DOCS_DIR,
        glob="**/*.txt",          # ** means recurse into subfolders too
        loader_cls=TextLoader,    # how to read each matched file
        loader_kwargs={"encoding": "utf-8"},  # important for Vietnamese characters
    )
    documents = loader.load()
    # `documents` is a list of Document objects, one per file.
    print(f"      Loaded {len(documents)} document(s).")
    if len(documents) == 0:
        # Fail fast with a clear error rather than building an empty DB.
        raise RuntimeError(
            f"No .txt files found in {DOCS_DIR}/. "
            f"Check the folder exists and contains .txt files."
        )

    # --------------------------------------------------------------------------
    # STEP 2: Split into chunks
    # --------------------------------------------------------------------------
    # The splitter cuts each document into pieces of ~CHUNK_SIZE characters
    # with CHUNK_OVERLAP characters shared between adjacent chunks. It tries
    # natural boundaries first: paragraph breaks → newlines → sentence ends
    # → spaces → individual chars. This avoids cutting in the middle of words.
    print(f"[2/5] Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}) ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Order matters: splitter tries each separator in order until chunks
        # are small enough. Default list works well for English+Vietnamese prose.
        separators=["\n\n", "\n", ". ", " ", "", ": ", "; "],
    )
    # split_documents preserves each parent's .metadata on every child chunk —
    # that's how the source filename survives the split.
    chunks = splitter.split_documents(documents)
    print(f"      Produced {len(chunks)} chunk(s).")

    # --------------------------------------------------------------------------
    # STEP 3: Load the embedding model
    # --------------------------------------------------------------------------
    # On the first run this will DOWNLOAD the model (~120MB params + tokenizer
    # files = ~470MB total) from HuggingFace Hub into ~/.cache/huggingface/.
    # Subsequent runs find it cached and load instantly.
    # The model is a calculator: it has no memory, no DB. Its only job is
    # text → 384-number vector. We'll feed chunks to it in STEP 4.
    print(f"[3/5] Loading embedding model: {EMBEDDING_MODEL_NAME} ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    print("      Embedding model ready.")

    # --------------------------------------------------------------------------
    # STEP 4: Create ChromaDB and embed chunks
    # --------------------------------------------------------------------------
    # Chroma.from_documents does three things in one call:
    #   1. For each chunk, calls embeddings.embed_documents() to get a vector
    #   2. Writes (chunk text, vector, chunk metadata) to a SQLite + parquet
    #      store inside persist_directory
    #   3. Returns a Chroma object you could query right now (we won't —
    #      Tool 6 will load from disk later instead)
    # The persist_directory argument is what makes this on-disk vs in-memory.
    # Without it, the DB would vanish when this script exits.
    print(f"[4/5] Embedding chunks and writing ChromaDB to {PERSIST_DIR}/ ...")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    print(f"      ChromaDB persisted.")

    # --------------------------------------------------------------------------
    # STEP 5: Confirm success
    # --------------------------------------------------------------------------
    # Sanity check the DB has the expected number of chunks. If chunks were
    # somehow lost during embedding, this number would be wrong.
    # ._collection is Chroma's underlying chromadb collection; .count() asks
    # the DB how many vectors it stores.
    count = db._collection.count()
    print(f"[5/5] Verification:")
    print(f"      Stored {count} chunk(s) in ChromaDB.")

    # Mismatch means something got dropped during embed/store — surface loudly.
    if count != len(chunks):
        print(
            f"      WARNING: stored count ({count}) does not match split "
            f"chunks ({len(chunks)}). Investigate before relying on the DB."
        )

    # Quick smoke query: ask the DB for chunks similar to a question we know
    # at least one of our docs should answer. If this returns gibberish, the
    # embedding/storage pipeline is broken even if count() looks right.
    print()
    print("      Smoke query: 'foreign ownership limit'")
    sample_results = db.similarity_search("foreign ownership limit", k=1)
    if sample_results:
        # Print the first 200 chars of the top match + its source.
        top = sample_results[0]
        snippet = top.page_content[:200].replace("\n", " ")
        source = top.metadata.get("source", "unknown")
        print(f"      → top match (source: {source}): {snippet}...")
    else:
        print("      → WARNING: smoke query returned no results.")

    print()
    print("Done. The chatbot's RAG tool can now query chroma_db/.")


# Standard Python entry-point pattern. This block only runs when you execute
# `python ingest_docs.py` directly. If another file imports this module, the
# main() function is available but doesn't auto-run.
if __name__ == "__main__":
    main()
