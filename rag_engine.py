"""
RAG Engine — On-Device Document Retrieval
==========================================
Uses Ollama embeddings for vector search over banking documents.
No external APIs, no cloud — everything runs locally.

Usage:
    rag = RAGEngine(docs_dir="docs/", model="gemma3:4b-it-qat")
    rag.index()
    results = rag.query("What is the home loan interest rate?", top_k=3)
"""

import os
import json
import hashlib
import numpy as np
from pathlib import Path
from typing import Optional

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


class RAGEngine:
    def __init__(
        self,
        docs_dir: str = "docs",
        embedding_model: str = "nomic-embed-text",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ):
        self.docs_dir = Path(docs_dir)
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.chunks: list[dict] = []       # {"text": ..., "source": ..., "chunk_id": ...}
        self.embeddings: np.ndarray = None  # shape: (n_chunks, dim)
        self.indexed = False

        self.cache_path = self.docs_dir / ".rag_cache.json"

    # ── Chunking ───────────────────────────────────────────────
    def _load_documents(self) -> list[dict]:
        """Load all .txt and .md files from docs_dir."""
        docs = []
        if not self.docs_dir.exists():
            self.docs_dir.mkdir(parents=True, exist_ok=True)
            print(f"📁 Created docs directory: {self.docs_dir}/")
            print(f"   Drop your .txt or .md banking documents here and re-run.")
            return docs

        for ext in ("*.txt", "*.md"):
            for fpath in sorted(self.docs_dir.glob(ext)):
                text = fpath.read_text(encoding="utf-8", errors="ignore").strip()
                if text:
                    docs.append({"text": text, "source": fpath.name})

        print(f"📄 Loaded {len(docs)} document(s) from {self.docs_dir}/")
        return docs

    def _chunk_text(self, text: str, source: str) -> list[dict]:
        """Split text into overlapping chunks by paragraph boundaries."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        chunks = []
        current = ""
        for para in paragraphs:
            if len(current) + len(para) > self.chunk_size and current:
                chunks.append({
                    "text": current.strip(),
                    "source": source,
                    "chunk_id": f"{source}#{len(chunks)}",
                })
                # Keep overlap
                words = current.split()
                overlap_words = words[-self.chunk_overlap // 5 :] if len(words) > 10 else []
                current = " ".join(overlap_words) + "\n\n" + para
            else:
                current = current + "\n\n" + para if current else para

        if current.strip():
            chunks.append({
                "text": current.strip(),
                "source": source,
                "chunk_id": f"{source}#{len(chunks)}",
            })

        return chunks

    # ── Embedding ──────────────────────────────────────────────
    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        """Get embeddings from Ollama for a batch of texts."""
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("ollama package not installed")

        embeddings = []
        for i, text in enumerate(texts):
            try:
                resp = ollama.embed(model=self.embedding_model, input=text)
                # Handle both old and new Ollama API response formats
                if hasattr(resp, 'embeddings'):
                    emb = resp.embeddings[0] if isinstance(resp.embeddings[0], list) else resp.embeddings
                elif isinstance(resp, dict):
                    emb = resp.get("embeddings", [resp.get("embedding", [])])[0]
                else:
                    emb = resp[0]
                embeddings.append(emb)
            except Exception as e:
                print(f"  ⚠️ Embedding failed for chunk {i}: {e}")
                # Zero vector fallback
                if embeddings:
                    embeddings.append([0.0] * len(embeddings[0]))
                else:
                    embeddings.append([0.0] * 768)

            if (i + 1) % 10 == 0:
                print(f"  Embedded {i + 1}/{len(texts)} chunks...")

        return np.array(embeddings, dtype=np.float32)

    def _cosine_similarity(self, query_emb: np.ndarray, corpus_emb: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and all corpus vectors."""
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
        corpus_norm = corpus_emb / (np.linalg.norm(corpus_emb, axis=1, keepdims=True) + 1e-9)
        return corpus_norm @ query_norm.T

    # ── Index & Query ──────────────────────────────────────────
    def index(self) -> int:
        """Load documents, chunk, and embed. Returns number of chunks."""
        docs = self._load_documents()
        if not docs:
            print("⚠️  No documents to index. Add .txt/.md files to docs/ folder.")
            self.indexed = False
            return 0

        # Chunk all documents
        self.chunks = []
        for doc in docs:
            self.chunks.extend(self._chunk_text(doc["text"], doc["source"]))

        print(f"🔪 Created {len(self.chunks)} chunks (avg {self.chunk_size} chars)")

        # Check cache
        content_hash = hashlib.md5(
            json.dumps([c["text"] for c in self.chunks]).encode()
        ).hexdigest()

        if self.cache_path.exists():
            try:
                cache = json.loads(self.cache_path.read_text())
                if cache.get("hash") == content_hash:
                    self.embeddings = np.array(cache["embeddings"], dtype=np.float32)
                    self.indexed = True
                    print(f"⚡ Loaded cached embeddings ({self.embeddings.shape})")
                    return len(self.chunks)
            except Exception:
                pass

        # Embed
        print(f"🧮 Computing embeddings with {self.embedding_model}...")
        texts = [c["text"] for c in self.chunks]
        self.embeddings = self._embed_batch(texts)
        self.indexed = True

        # Cache
        try:
            cache_data = {
                "hash": content_hash,
                "embeddings": self.embeddings.tolist(),
            }
            self.cache_path.write_text(json.dumps(cache_data))
            print(f"💾 Cached embeddings to {self.cache_path}")
        except Exception as e:
            print(f"⚠️  Could not cache: {e}")

        print(f"✅ Indexed {len(self.chunks)} chunks ({self.embeddings.shape})")
        return len(self.chunks)

    def query(self, question: str, top_k: int = 3) -> list[dict]:
        """Retrieve the most relevant chunks for a question."""
        if not self.indexed or self.embeddings is None or len(self.chunks) == 0:
            return []

        query_emb = self._embed_batch([question])
        scores = self._cosine_similarity(query_emb[0], self.embeddings).flatten()

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0.15:  # relevance threshold
                results.append({
                    "text": self.chunks[idx]["text"],
                    "source": self.chunks[idx]["source"],
                    "score": float(scores[idx]),
                })

        return results

    def get_context(self, question: str, top_k: int = 3, max_chars: int = 2000) -> str:
        """Get formatted context string for injection into LLM prompt."""
        results = self.query(question, top_k)
        if not results:
            return ""

        context_parts = []
        total_chars = 0
        for r in results:
            if total_chars + len(r["text"]) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 100:
                    context_parts.append(
                        f"[Source: {r['source']}, Relevance: {r['score']:.0%}]\n{r['text'][:remaining]}..."
                    )
                break
            context_parts.append(
                f"[Source: {r['source']}, Relevance: {r['score']:.0%}]\n{r['text']}"
            )
            total_chars += len(r["text"])

        return "\n\n---\n\n".join(context_parts)

    def status(self) -> str:
        """Return a human-readable status string."""
        if not self.indexed:
            return "RAG: Not indexed (add docs to docs/ folder)"
        return f"RAG: {len(self.chunks)} chunks from {len(set(c['source'] for c in self.chunks))} document(s)"
