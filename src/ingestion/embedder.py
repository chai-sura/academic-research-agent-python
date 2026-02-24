from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    def __init__(self, model_name:str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_texts(self, texts):
        """
        Takes list of texts and returns numpy array of embeddings.
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True) # L2 normalize
        return embeddings

    def embed_query(self, query: str):
        """
        Embed a single query.
        """
        embedding = self.model.encode([query], convert_to_numpy=True)[0]
        embedding = embedding / np.linalg.norm(embedding) # L2 normalize
        return embedding