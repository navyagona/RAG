import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()
hf_token = os.getenv("HUGGINGFACE_API_KEY")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    # 1. Load data
    loader = TextLoader("knowledge.txt")
    documents = loader.load()
    
    # 2. Split data
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    docs = text_splitter.split_documents(documents)
    
    # 3. Create vector store and retriever
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = DocArrayInMemorySearch.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever()
    
    # 4. Define prompt
    template = """Answer the question based only on the following context:
    {context}
    
    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    # 5. Build chain using Hugging Face Endpoint
    repo_id = "mistralai/Mistral-7B-Instruct-v0.2"
    llm = HuggingFaceEndpoint(
        repo_id=repo_id,
        max_length=128,
        temperature=0.1,
        huggingfacehub_api_token=hf_token,
    )
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("\nLangChain RAG System Ready (Hugging Face Version)")
    while True:
        query = input("\n[LangChain] Query (or 'exit'): ")
        if query.lower() == 'exit':
            break
        
        print("Running LangChain pipeline...")
        response = chain.invoke(query)
        print(f"\nAnswer: {response}")

if __name__ == "__main__":
    main()
