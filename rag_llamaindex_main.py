import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Load environment variables
load_dotenv()
hf_token = os.getenv("HUGGINGFACE_API_KEY")

# Global settings for LlamaIndex to use Hugging Face
Settings.llm = HuggingFaceLLM(
    model_name="mistralai/Mistral-7B-Instruct-v0.2", 
    token=hf_token
)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def main():
    # 1. Load data
    if not os.path.exists("data"):
        os.makedirs("data")
    with open("data/knowledge.txt", "w") as f:
        with open("knowledge.txt", "r") as src:
            f.write(src.read())
            
    documents = SimpleDirectoryReader("data").load_data()
    
    # 2. Create index
    index = VectorStoreIndex.from_documents(documents)
    
    # 3. Create query engine
    query_engine = index.as_query_engine()
    
    print("\nLlamaIndex RAG System Ready (Hugging Face Version)")
    while True:
        query = input("\n[LlamaIndex] Query (or 'exit'): ")
        if query.lower() == 'exit':
            break
        
        print("Running LlamaIndex pipeline...")
        response = query_engine.query(query)
        print(f"\nAnswer: {response}")

if __name__ == "__main__":
    main()
