import os
import numpy as np
import requests
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import pypdf
import io

# Import logic from existing scripts (refactored for backend use)
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    mode: str  # "scratch", "langchain", or "llamaindex"

# Global variable to store PDF text
pdf_content = ""

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global pdf_content
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    try:
        content = await file.read()
        pdf_reader = pypdf.PdfReader(io.BytesIO(content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        
        pdf_content = text.strip()
        # Also write to a temporary file for LangChain/LlamaIndex if needed
        with open("pdf_knowledge.txt", "w", encoding="utf-8") as f:
            f.write(pdf_content)
            
        return {"message": f"Successfully uploaded and extracted {len(pdf_content)} characters from {file.filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

# --- Common Utilities ---
def load_knowledge():
    chunks = []
    if os.path.exists("knowledge.txt"):
        with open("knowledge.txt", "r") as f:
            chunks.extend([line.strip() for line in f.readlines() if line.strip()])
    
    if pdf_content:
        # Split PDF content into smaller chunks for retrieval
        pdf_chunks = [p.strip() for p in pdf_content.split("\n") if p.strip()]
        chunks.extend(pdf_chunks)
        
    return chunks

# --- Scratch Logic ---
EMBEDDING_API_URL = "https://api-inference.huggingface.co/pipeline/feature-extraction/sentence-transformers/all-MiniLM-L6-v2"
GENERATION_API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}

def query_hf(payload, url):
    response = requests.post(url, headers=headers, json=payload)
    return response.json()

def scratch_rag(query):
    chunks = load_knowledge()
    # Embeddings for chunks (in a real app, this would be cached)
    chunk_embeddings = [query_hf({"inputs": c, "options": {"wait_for_model": True}}, EMBEDDING_API_URL) for c in chunks]
    query_embedding = query_hf({"inputs": query, "options": {"wait_for_model": True}}, EMBEDDING_API_URL)
    
    similarities = []
    for i, chunk_emb in enumerate(chunk_embeddings):
        v1, v2 = np.array(query_embedding), np.array(chunk_emb)
        sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        similarities.append((chunks[i], sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    context = "\n".join([x[0] for x in similarities[:2]])
    
    prompt = f"<s>[INST] Answer using context: {context}\nQuestion: {query} [/INST]"
    resp = query_hf({"inputs": prompt, "parameters": {"max_new_tokens": 200}}, GENERATION_API_URL)
    if isinstance(resp, list) and len(resp) > 0:
        return resp[0].get("generated_text", "").split("[/INST]")[-1].strip()
    return "Error in Scratch RAG."

# --- LangChain Logic ---
def langchain_rag(query):
    # Use both knowledge.txt and pdf_knowledge.txt if they exist
    files = ["knowledge.txt"]
    if os.path.exists("pdf_knowledge.txt"):
        files.append("pdf_knowledge.txt")
        
    all_docs = []
    for file in files:
        loader = TextLoader(file)
        all_docs.extend(CharacterTextSplitter(chunk_size=1000, chunk_overlap=0).split_documents(loader.load()))
        
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = DocArrayInMemorySearch.from_documents(all_docs, embeddings)
    retriever = vectorstore.as_retriever()
    
    template = "Answer based only on context:\n{context}\nQuestion: {question}"
    prompt = ChatPromptTemplate.from_template(template)
    llm = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2", temperature=0.1, huggingfacehub_api_token=HF_TOKEN)
    
    chain = ({"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)), "question": RunnablePassthrough()} 
             | prompt | llm | StrOutputParser())
    return chain.invoke(query)

# --- LlamaIndex Logic ---
def llamaindex_rag(query):
    Settings.llm = HuggingFaceLLM(model_name="mistralai/Mistral-7B-Instruct-v0.2", token=HF_TOKEN)
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    if not os.path.exists("data"): os.makedirs("data")
    # Sync knowledge and PDF content to data directory
    with open("data/knowledge.txt", "w") as f:
        if os.path.exists("knowledge.txt"):
            with open("knowledge.txt", "r") as src: f.write(src.read())
    
    if os.path.exists("pdf_knowledge.txt"):
        with open("data/pdf_knowledge.txt", "w") as f:
            with open("pdf_knowledge.txt", "r") as src: f.write(src.read())
            
    documents = SimpleDirectoryReader("data").load_data()
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()
    return str(query_engine.query(query))

@app.post("/query")
async def handle_query(request: QueryRequest):
    try:
        if request.mode == "scratch":
            answer = scratch_rag(request.query)
        elif request.mode == "langchain":
            answer = langchain_rag(request.query)
        elif request.mode == "llamaindex":
            answer = llamaindex_rag(request.query)
        else:
            raise HTTPException(status_code=400, detail="Invalid mode")
        
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
