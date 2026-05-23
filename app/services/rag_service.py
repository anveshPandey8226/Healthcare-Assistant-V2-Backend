"""
RAG Pipeline — ChromaDB vector store + Gemini embeddings (REST, no gRPC)
"""
import chromadb
from chromadb.config import Settings as ChromaSettings
from pathlib import Path
from loguru import logger
from app.core.config import settings
import pypdf
import httpx
from app.services.embedding_service import embedding_service


class RAGService:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._initialized = False

    async def initialize(self):
        """Load knowledge base documents into ChromaDB."""
        kb_dir = Path(settings.KNOWLEDGE_BASE_DIR)
        if not kb_dir.exists():
            kb_dir.mkdir(parents=True)
            logger.warning(f"Knowledge base directory created at {kb_dir}")

        if self.collection.count() > 0:
            logger.info(f"ChromaDB already has {self.collection.count()} documents. Skipping load.")
            self._initialized = True
            return

        logger.info("Initializing RAG knowledge base...")
        docs = []

        for txt_file in kb_dir.glob("*.txt"):
            text = txt_file.read_text(encoding="utf-8")
            docs.extend(self._chunk_text(text, source=txt_file.name))

        for pdf_file in kb_dir.glob("*.pdf"):
            text = self._extract_pdf_text(pdf_file)
            docs.extend(self._chunk_text(text, source=pdf_file.name))

        if docs:
            await self._add_documents(docs)
            logger.info(f"Loaded {len(docs)} chunks into ChromaDB.")
        else:
            logger.warning("No documents found in knowledge base directory.")

        self._initialized = True

    def _extract_pdf_text(self, path: Path) -> str:
        reader = pypdf.PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def _chunk_text(self, text: str, source: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]:
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i: i + chunk_size])
            if chunk.strip():
                chunks.append({"text": chunk, "source": source, "chunk_index": len(chunks)})
        return chunks

    async def _add_documents(self, docs: list[dict]):
        texts = [d["text"] for d in docs]
        # Batch in groups of 100 (API limit)
        all_embeddings = embedding_service.embed_documents(texts)
        ids = [f"{d['source']}_{d['chunk_index']}" for d in docs]
        metadatas = [{"source": d["source"]} for d in docs]
        self.collection.add(documents=texts, embeddings=all_embeddings, ids=ids, metadatas=metadatas)

    async def retrieve(self, query: str, n_results: int = 4) -> list[dict]:
        if not self._initialized:
            await self.initialize()

        if self.collection.count() == 0:
            return []

        query_embedding = embedding_service.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        return [
            {
                "content": doc,
                "source": results["metadatas"][0][i].get("source", "unknown"),
                "relevance_score": round(1 - results["distances"][0][i], 3),
            }
            for i, doc in enumerate(results["documents"][0])
        ]

    async def add_pdf_document(self, pdf_bytes: bytes, filename: str) -> dict:
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(pdf_bytes)
            tmp_path = f.name
        try:
            text = self._extract_pdf_text(Path(tmp_path))
            chunks = self._chunk_text(text, source=filename)
            if chunks:
                await self._add_documents(chunks)
            return {"success": True, "chunks_added": len(chunks), "filename": filename}
        finally:
            os.unlink(tmp_path)


# Singleton
rag_service = RAGService()