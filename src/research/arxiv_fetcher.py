import arxiv
import os
import re
import numpy as np
from src.ingestion.embedder import Embedder


class ArxivFetcher:
    def __init__(self, download_dir="data"):
        self.download_dir = download_dir
        os.makedirs(download_dir, exist_ok=True)
        self.embedder = Embedder()

    def _sanitize_topic(self, topic: str):
        topic = topic.lower()
        topic = re.sub(r'[^\w\s-]', '', topic)
        topic = topic.strip().replace(" ", "_")
        return topic

    def search_and_download(self, query: str, fetch_k: int = 8, keep_k: int = 3):
        print(f"\nSearching arXiv for: {query}")

        topic_name = self._sanitize_topic(query)

        search = arxiv.Search(
            query=query,
            max_results=fetch_k,
            sort_by=arxiv.SortCriterion.Relevance
        )

        results = list(search.results())

        if not results:
            print("No results found.")
            return []

        # Embed topic
        topic_vector = self.embedder.embed_query(query)

        # Embed abstracts
        abstracts = [r.summary for r in results]
        abstract_vectors = self.embedder.embed_texts(abstracts)

        # Compute cosine similarity
        similarities = np.dot(abstract_vectors, topic_vector.T).flatten()

        # Select top semantically similar papers
        top_indices = similarities.argsort()[-keep_k:][::-1]

        selected_results = [results[i] for i in top_indices]

        downloaded_files = []

        for idx, result in enumerate(selected_results, start=1):
            print(f"\nSelected (semantic match): {result.title}")

            temp_path = result.download_pdf(dirpath=self.download_dir)

            new_filename = f"{topic_name}_{idx}.pdf"
            new_path = os.path.join(self.download_dir, new_filename)

            if os.path.exists(new_path):
                os.remove(new_path)

            os.rename(temp_path, new_path)
            downloaded_files.append(new_path)

        return downloaded_files