from src.ingestion.pdf_loader import load_pdf_text
from src.ingestion.chunker import clean_text, chunk_text
from src.ingestion.embedder import Embedder
from src.retrieval.vector_store import VectorStore
from src.llm.llm_generator import LLMGenerator
from src.research.arxiv_fetcher import ArxivFetcher

from dotenv import load_dotenv
import os

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")



if __name__ == "__main__":
    
    # ask a research topic
    topic = input("Enter research topic: ")

    fetcher = ArxivFetcher(download_dir="data")
    pdf_files = fetcher.search_and_download(topic)

    # process all PDFs
    all_chunks = []
    metadata = []

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path}")

        text = load_pdf_text(pdf_path)
        cleaned = clean_text(text)
        chunks = chunk_text(cleaned, chunk_size=350, overlap=100)

        for chunk in chunks:
            all_chunks.append(chunk)
            metadata.append(pdf_path)

    print(f"\nTotal chunks across all papers: {len(all_chunks)}")

    #create embeddings for the chunks
    embedder = Embedder()
    embeddings = embedder.embed_texts(all_chunks)
    
    print(f"\nEmbedding shape: {embeddings.shape}")

    #create FAISS index
    dimension = embeddings.shape[1]
    vector_store = VectorStore(dimension)
    vector_store.add_embeddings(embeddings)

    print("Unified FAISS index created.")

    #initilize LLM generator
    llm = LLMGenerator(api_key=os.getenv("GROQ_API_KEY"))

    #loop
    while True:
        query = input("\nEnter your question (or type 'exit' to quit): ")

        if query.lower() == "exit":
            print("Exiting Academic RAG Assistant.")
            break

        # embed query
        query_vector = embedder.embed_query(query)

        # retrieve top chunks
        distances, indices = vector_store.search(query_vector, top_k=3)

        print("\nRetrieved Chunk Sources:\n")

        top_chunks = []
        for rank, idx in enumerate(indices):
            print(f"Rank {rank+1} -> Chunk ID: {idx}")
            print(all_chunks[idx][:200])
            print("-----\n")
            top_chunks.append(all_chunks[idx])

        context = "\n\n".join(top_chunks)

        # Generate answer
        answer = llm.generate(context=context, question=query)

        print("\nFINAL ANSWER:\n")
        print(answer)