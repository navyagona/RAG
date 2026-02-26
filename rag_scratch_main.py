import numpy as np
import requests
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")

# API Endpoints
# Using popular open models
EMBEDDING_API_URL = "https://api-inference.huggingface.co/pipeline/feature-extraction/sentence-transformers/all-MiniLM-L6-v2"
GENERATION_API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"

headers = {"Authorization": f"Bearer {HF_TOKEN}"}

def query_hf(payload, url):
    response = requests.post(url, headers=headers, json=payload)
    return response.json()

def get_embedding(text):
    """Get embeddings using Hugging Face Inference API."""
    response = query_hf({"inputs": text, "options": {"wait_for_model": True}}, EMBEDDING_API_URL)
    # The API returns a list (the vector)
    return response

def cosine_similarity(v1, v2):
    """Calculate the cosine similarity between two vectors."""
    v1 = np.array(v1)
    v2 = np.array(v2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def load_knowledge_base(file_path):
    """Load and process the knowledge base into chunks."""
    with open(file_path, 'r') as f:
        content = f.read()
    chunks = [line.strip() for line in content.split('\n') if line.strip()]
    return chunks

def build_vector_store(chunks):
    """Embed all chunks and return a list of (chunk, embedding) tuples."""
    print("Indexing knowledge base with Hugging Face...")
    vector_store = []
    for chunk in chunks:
        embedding = get_embedding(chunk)
        vector_store.append((chunk, embedding))
    return vector_store

def retrieve(query, vector_store, top_k=2):
    """Retrieve the most relevant chunks for a query."""
    query_embedding = get_embedding(query)
    similarities = []
    for chunk, embedding in vector_store:
        sim = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return [chunk for chunk, sim in similarities[:top_k]]

def generate_answer(query, context_chunks):
    """Generate an answer using the retrieved context via HF Inference API."""
    context = "\n".join(context_chunks)
    prompt = f"""<s>[INST] Answer the following question using ONLY the provided context.
    If the answer is not in the context, say "I don't know".
    
    Context:
    {context}
    
    Question: {query} [/INST]"""
    
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 200, "temperature": 0.1}
    }
    
    response = query_hf(payload, GENERATION_API_URL)
    
    # Mistral-7B returns a list with generated_text
    if isinstance(response, list) and len(response) > 0:
        full_text = response[0].get("generated_text", "")
        # Remove the prompt from the response
        answer = full_text.split("[/INST]")[-1].strip()
        return answer
    return "Error generating response."

def main():
    knowledge_file = "knowledge.txt"
    chunks = load_knowledge_base(knowledge_file)
    vector_store = build_vector_store(chunks)
    
    print("\nRAG System Ready (Hugging Face Version)")
    while True:
        query = input("\nQuery (or 'exit'): ")
        if query.lower() == 'exit':
            break
        
        print("Retrieving...")
        context = retrieve(query, vector_store)
        print(f"Retrieved context: {context}")
        
        print("Generating...")
        answer = generate_answer(query, context)
        print(f"\nAnswer: {answer}")

if __name__ == "__main__":
    main()
