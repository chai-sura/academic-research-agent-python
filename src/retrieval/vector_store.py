import faiss
import numpy as np

class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)

    def add_embeddings(self, embeddings: np.ndarray):
        """
        Add embeddings to FAISS Index.
        """
        self.index.add(embeddings)
    
    def search(self, query_vector: np.ndarray, top_k: int = 3):
        """
        Search top_k nearest embeddings.
        Returns distances and indices
        """
        query_vector = np.array([query_vector])
        distances, indices = self.index.search(query_vector, top_k)
        return distances[0], indices[0]