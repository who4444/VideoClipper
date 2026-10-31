
import logging
from pathlib import Path
from typing import List, Dict, Tuple
from .bm25_index import BM25Index

logger = logging.getLogger(__name__)

# Default persist directory for BM25 index
DEFAULT_BM25_PERSIST_PATH = str(
    Path(__file__).resolve().parents[2] / "bm25_data" / "bm25_index.pkl"
)


class HybridRetriever:
    """
    BM25 retriever with disk persistence.
    Dense scores come from Qdrant and are merged in QdrantRAGPipeline
    using the weights defined here.
    """
    
    def __init__(self, bm25_weight: float = 0.5, dense_weight: float = 0.5,
                 persist_path: str = None):
        """
        Initialize hybrid retriever.
        
        Args:
            bm25_weight: Weight for BM25 scores (0-1)
            dense_weight: Weight for dense embedding scores (0-1)
            persist_path: Path for BM25 index persistence (auto-loads if exists)
        """
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        # Normalize weights
        total_weight = bm25_weight + dense_weight
        self.bm25_weight = bm25_weight / total_weight
        self.dense_weight = dense_weight / total_weight

        # Initialize BM25 with persistence
        self.persist_path = persist_path or DEFAULT_BM25_PERSIST_PATH
        self.bm25_index = BM25Index(persist_path=self.persist_path)

        logger.info(f"HybridRetriever initialized (BM25={self.bm25_weight:.2f}, "
                    f"Dense={self.dense_weight:.2f}, "
                    f"BM25 docs={self.bm25_index.index_size})")
        
    def add_documents(self, documents: List[str], doc_ids: List[str],
                     metadata: List[Dict] = None) -> None:
        """
        Add new documents to the BM25 index incrementally.
        Only updates BM25 (dense embeddings are stored in Qdrant).
        
        Args:
            documents: New document texts
            doc_ids: Document identifiers
            metadata: Optional metadata for each document
        """
        self.bm25_index.add_documents(documents, doc_ids, metadata)
    
    def remove_content(self, content_id: str) -> int:
        return self.bm25_index.remove_by_content_id(content_id)

    def bm25_only_retrieve(self, query: str, top_k: int = 10,
                           content_id: str = None) -> Tuple[List[str], List[float]]:
        """
        Retrieve using BM25 only (no dense embeddings needed).
        
        Args:
            query: Query text
            top_k: Number of results to return
            content_id: Optional content scope
            
        Returns:
            Tuple of (doc_ids, scores)
        """
        return self.bm25_index.retrieve(query, top_k, content_id=content_id)
    
    @property
    def bm25_ready(self) -> bool:
        """Whether the BM25 index is populated and ready for queries."""
        return self.bm25_index.is_ready

    @property
    def bm25_doc_count(self) -> int:
        """Number of documents in the BM25 index."""
        return self.bm25_index.index_size
