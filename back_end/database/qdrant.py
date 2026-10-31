import logging
from typing import List, Dict, Optional
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)
from config.config import Config

logger = logging.getLogger(__name__)


class QdrantDB:
    """
    Qdrant vector database integration for storing and retrieving embeddings.
    """
    
    def __init__(self, url: str = "http://localhost:6333", timeout: int = 30):
        """
        Initialize Qdrant client and create collections if needed.
        
        Args:
            url: Qdrant server URL
            timeout: Request timeout in seconds
        """
        self.client = QdrantClient(url=url, timeout=timeout)
        self.document_collection = Config.QDRANT_DOC_COLLECTION
        self.frame_collection = Config.QDRANT_FRAME_COLLECTION

        # Create document collection if it doesn't exist
        if not self.client.collection_exists(self.document_collection):
            self.client.create_collection(
                collection_name=self.document_collection,            
                vectors_config=VectorParams(size=Config.QDRANT_TEXT_EMBEDDING_DIM, distance=Distance.COSINE)
            )
            logger.info(f"Created collection '{self.document_collection}'")
        
        # Create frame collection if it doesn't exist
        if not self.client.collection_exists(self.frame_collection):
            self.client.create_collection(
                collection_name=self.frame_collection,            
                vectors_config=VectorParams(size=Config.QDRANT_FRAME_EMBEDDING_DIM, distance=Distance.COSINE)
            )
            logger.info(f"Created collection '{self.frame_collection}'")
    
    def upsert(self, ids: List[int], vectors: np.ndarray, payloads: List[Dict], collection_type: str = "document") -> bool:
        """
        Insert or update vectors with their payloads.
        
        Args:
            ids: List of point IDs
            vectors: Embeddings array (n, vector_dim)
            payloads: List of payload dicts with document metadata
            collection_type: Type of collection - "document" or "frame"
            
        Returns:
            Success status
        """
        if len(ids) != len(vectors) or len(ids) != len(payloads):
            raise ValueError("ids, vectors, and payloads must have same length")
                
        # Create points
        points = [
            PointStruct(
                id=int(ids[i]),
                vector=vectors[i].tolist() if isinstance(vectors[i], np.ndarray) else vectors[i],
                payload=payloads[i]
            )
            for i in range(len(ids))
        ]
        
        try:
            collection_name = self.document_collection if collection_type == "document" else self.frame_collection
            self.client.upsert(
                collection_name=collection_name,
                points=points
            )
            logger.info(f"Upserted {len(points)} points to '{collection_name}'")
            return True
        except Exception as e:
            logger.error(f"Error upserting points: {e}")
            return False
    
    def _get_collection_name(self, collection_type: str) -> str:
        """
        Get collection name based on type.
        
        Args:
            collection_type: Type of collection - "document" or "frame"
            
        Returns:
            Collection name
        """
        return self.document_collection if collection_type == "document" else self.frame_collection
    
    def search_both_collections(self, text_query_vector: np.ndarray,
                               frame_query_vector: np.ndarray,
                               limit: int = 10,
                               content_id: str = None) -> List[Dict]:
        """
        Search both text and frame collections simultaneously.
        Returns combined results sorted by score.
        
        Args:
            text_query_vector: Query embedding for text (BGE-M3, 1024-dim)
            frame_query_vector: Query embedding for frames (CLIP, 768-dim)
            limit: Maximum number of results per collection
            content_id: Optional content scope
            
        Returns:
            List of search results from both collections with collection_type metadata
        """
        combined_results = []
        query_filter = None
        if content_id:
            query_filter = Filter(
                must=[FieldCondition(key="content_id", match=MatchValue(value=content_id))]
            )
        
        # Normalize text query vector
        text_query_vector = text_query_vector / np.linalg.norm(text_query_vector)
        
        # Search document collection
        try:
            doc_results = self.client.query_points(
                collection_name=self.document_collection,
                query=text_query_vector.tolist(),
                limit=limit,
                query_filter=query_filter,
            )
            for result in doc_results.points:
                combined_results.append({
                    "id": result.id,
                    "score": result.score,
                    "payload": result.payload,
                    "collection_type": "document"
                })
        except Exception as e:
            logger.error(f"Error searching document collection: {e}")
        
        # Normalize frame query vector
        frame_query_vector = frame_query_vector / np.linalg.norm(frame_query_vector)
        
        # Search frame collection
        try:
            frame_results = self.client.query_points(
                collection_name=self.frame_collection,
                query=frame_query_vector.tolist(),
                limit=limit,
                query_filter=query_filter,
            )
            for result in frame_results.points:
                combined_results.append({
                    "id": result.id,
                    "score": result.score,
                    "payload": result.payload,
                    "collection_type": "frame"
                })
        except Exception as e:
            logger.error(f"Error searching frame collection: {e}")
        
        for result in combined_results:
            result["raw_score"] = result["score"]
            result["score"] = max(0.0, min(1.0, float(result["score"])))

        combined_results.sort(key=lambda x: x["score"], reverse=True)
        return combined_results[:limit * 2]

    def delete_content_vectors(self, content_id: str) -> int:
        if not content_id:
            return 0

        query_filter = Filter(
            must=[FieldCondition(key="content_id", match=MatchValue(value=content_id))]
        )
        selector = FilterSelector(filter=query_filter)
        for collection_name in (self.document_collection, self.frame_collection):
            self.client.delete(
                collection_name=collection_name,
                points_selector=selector,
            )
        logger.info(f"Deleted vectors for content {content_id}")
        return 2

    def get_collection_info(self, collection_type: str = "document") -> Optional[Dict]:
        """
        Get collection statistics.
        
        Args:
            collection_type: Type of collection - "document" or "frame"
            
        Returns:
            Collection info with point count and vector config
        """
        collection_name = self._get_collection_name(collection_type)
        
        try:
            info = self.client.get_collection(collection_name)
            vectors = getattr(getattr(info, "config", None), "params", None)
            vectors = getattr(vectors, "vectors", None)
            return {
                "name": collection_name,
                "points_count": getattr(info, "points_count", 0) or 0,
                "vectors_count": getattr(info, "vectors_count", 0) or 0,
                "vector_size": getattr(vectors, "size", None),
                "status": str(getattr(info, "status", "unknown")),
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return None
    
