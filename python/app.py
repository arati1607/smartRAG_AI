from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import os
import sqlite3
from langchain_community.utilities import SQLDatabase

# Dynamic import handling for LangChain Ollama
try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# -----------------------------------------------------------------------------
# 1. Application Initialization
# -----------------------------------------------------------------------------
app = FastAPI(
    title="Hybrid RAG & Intelligent Router Microservice",
    description="Enterprise API Gateway routing queries to Vector RAG, Text-to-SQL, or Direct LLM.",
    version="1.0.0"
)

# Ensure Llama 3.2 can be reached from inside Docker
ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# -----------------------------------------------------------------------------
# 2. Pydantic Schemas
# -----------------------------------------------------------------------------
class RouteQuery(BaseModel):
    """Route user query to the appropriate data pipeline."""
    datasource: Literal["vectorstore", "relational_db", "direct_llm"] = Field(
        ...,
        description=(
            "Select 'vectorstore' for unstructured documentation, resumes, policies, or PDF questions. "
            "Select 'relational_db' for tabular transactional data, balances, or user metrics. "
            "Select 'direct_llm' for conversational greetings, chit-chat, or common general questions."
        )
    )

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    question: str
    routed_to: str
    pipeline_result: dict

# -----------------------------------------------------------------------------
# 3. Router Initialization
# -----------------------------------------------------------------------------
# FIX: Added base_url=ollama_url so the router doesn't get trapped inside Docker
llm = ChatOllama(model="llama3.2", temperature=0, base_url=ollama_url)
structured_router = llm.with_structured_output(RouteQuery)

router_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert request router in an enterprise backend architecture. "
        "Analyze the user query and choose the single best target data source.\n\n"
        "RULES & EXAMPLES:\n"
        "- Questions about resumes, candidate experience, or PDFs -> 'vectorstore'\n"
        "  Example: 'What architecture pattern was implemented at Agiliad?' -> vectorstore\n"
        "- Questions about numbers, metrics, or tabular data -> 'relational_db'\n"
        "  Example: 'Show me total sales for 2025' -> relational_db\n"
        "- General chit-chat -> 'direct_llm'\n"
        "  Example: 'Hello!' -> direct_llm"
    ),
    ("human", "{question}")
])
router_chain = router_prompt | structured_router

# -----------------------------------------------------------------------------
# 4. Pipeline Execution Handlers
# -----------------------------------------------------------------------------
vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

def execute_vector_rag(query: str) -> dict:
    try:
        retrieved_docs = retriever.invoke(query)
        context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
        
        if not context_text.strip():
            return {
                "pipeline": "Vector Search",
                "retrieval_status": "No relevant documents found in ChromaDB.",
                "answer": "I don't have enough context in the knowledge base to answer this."
            }

        qa_prompt = (
            f"You are an AI assistant. Answer the question based ONLY on the provided context.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}"
        )
        response = llm.invoke(qa_prompt)

        return {
            "pipeline": "Hybrid Vector Search",
            "retrieval_status": f"Successfully retrieved {len(retrieved_docs)} chunks from ChromaDB.",
            "answer": str(response.content)
        }
    except Exception as e:
        return {
            "pipeline": "Vector Search Error",
            "retrieval_status": "Failed to query ChromaDB",
            "answer": f"Database error: {str(e)}"
        }

# FIX: Added missing placeholder functions to prevent NameError crashes
def execute_text_to_sql(query: str) -> dict:
    return {"pipeline": "SQL Agent", "answer": "SQL pipeline is not yet built."}

def execute_direct_llm(query: str) -> dict:
    response = llm.invoke(query)
    return {"pipeline": "Direct LLM", "answer": str(response.content)}

# -----------------------------------------------------------------------------
# 5. HTTP Endpoints
# -----------------------------------------------------------------------------
@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "intelligent-query-router"}

@app.post("/api/v1/query", response_model=QueryResponse)
def handle_incoming_query(request: QueryRequest):
    cleaned_query = request.question.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")

    try:
        decision: RouteQuery = router_chain.invoke({"question": cleaned_query})
        target_source = decision.datasource

        if target_source == "vectorstore":
            result = execute_vector_rag(cleaned_query)
        elif target_source == "relational_db":
            result = execute_text_to_sql(cleaned_query)
        else:
            result = execute_direct_llm(cleaned_query)

        return QueryResponse(
            question=cleaned_query,
            routed_to=target_source,
            pipeline_result=result
        )
    except Exception as exc:
        # FIX: Force Python to print the exact error if it crashes again!
        import traceback
        print("CRASH DETAILS:")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Execution failed: {str(exc)}"
        )