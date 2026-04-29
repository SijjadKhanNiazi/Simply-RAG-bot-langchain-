import os
from dotenv import load_dotenv
from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

DB_DIR = "./banks_chroma_db"
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

if os.path.exists(DB_DIR):
    print(" Loading existing database...")
    vector_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
else:
    print(" Creating new database with IDs...")
    loader = JSONLoader(file_path="banks.json", jq_schema=".[]", text_content=False)
    docs = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    
   
    ids = [f"doc_chunk_{i}" for i in range(len(chunks))]
    
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=DB_DIR,
        ids=ids 
    )
    print(f"✅ Storage complete with {len(ids)} chunks.")

# Retriever setup
retriever = vector_db.as_retriever(search_kwargs={"k": 3})


llm_endpoint = HuggingFaceEndpoint(
    repo_id="MiniMaxAI/MiniMax-M2.7",
    task="text-generation",
    temperature=0.1,  
    repetition_penalty=1.1,
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)
model = ChatHuggingFace(llm=llm_endpoint)

template = """
You are a helpful Financial Assistant. Your task is to provide a clean, structured, and concise answer based ONLY on the provided context.

Rules:
1. Do not show your internal reasoning or confusion.
2. If the context contains different loan types (Auto, Home, Personal), clearly mention the type.
3. Use a bulleted list or a table for comparison.
4. If the interest rate is '0' or 'Not Disclosed', mention it clearly as 'Not available'.
5. Provide a final recommendation based on the user's query.

Context:
{context}

Question: 
{question}

Final Structured Answer:"""

prompt = ChatPromptTemplate.from_template(template)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)


user_query = "Which bank provides the lowest interest rate on personal loans?"
response = rag_chain.invoke(user_query)

print("\n--- AI Response ---")
print(response)