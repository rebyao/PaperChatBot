"""RAG module: Qdrant vector store + agent_framework context provider."""

import sys
import uuid
from pathlib import Path

from openai import AsyncOpenAI
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from agent_framework import BaseContextProvider

COLLECTION = "papers"
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072
CHUNK_SIZE = 500    # max chars per chunk
CHUNK_OVERLAP = 50  # overlap chars between chunks
TOP_K = 15
VECTOR_POOL = 50        # vector candidates before hybrid reranking
SCORE_THRESHOLD = 0.5  # vector cosine minimum (0–1)
USE_HYDE = False        # embed a hypothetical answer instead of the raw query
VECT_PROB = 0.7
BM25_PROB = 0.3 

class QdrantRAG:
    def __init__(self, path: str = "./qdrant_data"):
        self.client = QdrantClient(path=path)
        self.openai = AsyncOpenAI()
        self._ensure_collection()

    def _ensure_collection(self):
        names = {c.name for c in self.client.get_collections().collections}
        if COLLECTION not in names:
            self.client.create_collection(
                COLLECTION,
                vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
            )

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        resp = await self.openai.embeddings.create(model=EMBED_MODEL, input=texts)
        return [d.embedding for d in resp.data]

    async def ingest_pdf(self, pdf_path: str) -> int:
        """Parse PDF, chunk, embed, and upsert into Qdrant. Returns chunk count."""
        filename = Path(pdf_path).name
        reader = PdfReader(pdf_path)

        # Build full document text, tracking page boundaries
        page_boundaries: list[tuple[int, int]] = []  # (char_offset, page_num)
        full_text = ""
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                page_boundaries.append((len(full_text), i + 1))
                full_text += text + "\n\n"

        if not full_text.strip():
            return 0

        def page_for_offset(offset: int) -> int:
            page_num = page_boundaries[0][1] if page_boundaries else 1
            for start, pnum in page_boundaries:
                if start <= offset:
                    page_num = pnum
                else:
                    break
            return page_num

        meta = reader.metadata or {}
        title = (getattr(meta, "title", None) or "").strip()

        # One chunk per natural paragraph (split on blank lines); skip noise (<20 chars)
        chunks: list[dict] = []
        offset = 0
        for block in full_text.split("\n\n"):
            text = " ".join(block.split())
            if len(text) >= 20:
                chunks.append({
                    "text": text,
                    "source": filename,
                    "page": page_for_offset(offset),
                    "title": title,
                })
            offset += len(block) + 2

        if not chunks:
            return 0

        embeddings: list[list[float]] = []
        texts = [c["text"] for c in chunks]
        for i in range(0, len(texts), 100):
            embeddings.extend(await self._embed(texts[i : i + 100]))

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{filename}:{c['page']}:{idx}")),
                vector=emb,
                payload=c,
            )
            for idx, (c, emb) in enumerate(zip(chunks, embeddings))
        ]
        self.client.upsert(collection_name=COLLECTION, points=points)
        return len(points)

    async def _hyde_query(self, query: str) -> str:
        """Generate a hypothetical document passage for the query (HyDE)."""
        resp = await self.openai.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Write a concise academic passage (3-4 sentences) from a research paper "
                        "that directly answers the question below. Use formal academic language "
                        "and domain-specific terminology. Output only the passage, no preamble."
                    ),
                },
                {"role": "user", "content": query},
            ],
            max_tokens=200,
            temperature=0,
        )
        return resp.choices[0].message.content.strip()
    
    async def search(
        self,
        query: str,
        k: int = TOP_K,
        threshold: float = SCORE_THRESHOLD,
        use_hyde: bool = USE_HYDE,
    ) -> list[dict]:
        """Hybrid BM25 + vector search with optional HyDE.

        1. Embed query (or HyDE hypothesis) → vector search for VECTOR_POOL candidates
        2. BM25 over candidates using original query (title-boosted)
        3. Normalize BM25 to [0,1]; hybrid = 0.5 * vec + 0.5 * bm25_norm
        4. Sort by hybrid score, take top-k, filter by vector threshold
        """
        if not query.strip():
            return []

        # Vector search
        if use_hyde:
            embed_text = await self._hyde_query(query)
            print(f"\n[HyDE] {embed_text!r}", file=sys.stderr)
        else:
            embed_text = query
        [query_vec] = await self._embed([embed_text])
        results = self.client.query_points(
            collection_name=COLLECTION, query=query_vec,
            limit=VECTOR_POOL, with_payload=True,
        )
        points = results.points
        if not points:
            return []

        # BM25 over candidate pool (chunk text only)
        bm25 = BM25Okapi([p.payload["text"].lower().split() for p in points])
        bm25_raw = bm25.get_scores(query.lower().split())

        bm25_min, bm25_max = float(min(bm25_raw)), float(max(bm25_raw))
        bm25_norm = (
            [(s - bm25_min) / (bm25_max - bm25_min) for s in bm25_raw]
            if bm25_max > bm25_min
            else [0.0] * len(bm25_raw)
        )

        candidates = sorted(
            [
                {
                    "point": p,
                    "vec_score": p.score,
                    "bm25_norm": bm25_norm[i],
                    "hybrid": VECT_PROB * p.score + BM25_PROB * bm25_norm[i],
                }
                for i, p in enumerate(points)
            ],
            key=lambda x: x["hybrid"],
            reverse=True,
        )

        print(f"\n[RAG] query={query!r}  threshold={threshold}", file=sys.stderr)
        for c in candidates[:k]:
            flag = "✓" if c["vec_score"] >= threshold else "✗"
            print(
                f"  {flag} hybrid={c['hybrid']:.4f}"
                f"  vec={c['vec_score']:.4f}  bm25={c['bm25_norm']:.4f}"
                f"  {c['point'].payload['source']} p{c['point'].payload['page']}",
                file=sys.stderr,
            )

        return [
            {**c["point"].payload, "score": round(c["hybrid"], 4)}
            for c in candidates[:k]
            if c["vec_score"] >= threshold
        ]

    def list_sources(self) -> list[str]:
        """Return distinct source filenames in the store."""
        sources = set()
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=COLLECTION, limit=100, offset=offset,
                with_payload=["source"], with_vectors=False,
            )
            for r in records:
                sources.add(r.payload["source"])
            if offset is None:
                break
        return sorted(sources)

# important Agentframework
class RagContextProvider(BaseContextProvider):
    """Injects relevant paper chunks into the agent context before each run."""

    def __init__(self, rag: QdrantRAG):
        super().__init__(source_id="rag")
        self.rag = rag

    async def before_run(self, *, agent, session, context, state, **kwargs):
        if not context.input_messages:
            return
        query = context.input_messages[-1].text or ""
        results = await self.rag.search(query)
        if not results:
            context.extend_instructions(
                self.source_id,
                "No relevant excerpts were found in the paper library for this question. "
                "You must inform the user that the question cannot be answered from the available papers.",
            )
            return

        ctx_text = "\n\n---\n\n".join(
            f"[{r['source']} page {r['page']} | relevance: {r['score']}]\n{r['text']}"
            for r in results
        )
        context.extend_instructions(
            self.source_id,
            "The following excerpts from the paper library are relevant to the user's question. "
            f"Prioritize these when answering and cite the source:\n\n{ctx_text}",
        )
