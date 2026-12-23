# C:\Users\User\Desktop\rag-cli\router.py

from typing import Literal
from pydantic import BaseModel, Field
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# 1. Structured output definition
class RouteQuery(BaseModel):
    """Route a user query to the most appropriate data source."""
    datasource: Literal["vectorstore", "relational_db", "direct_llm"] = Field(
        description=(
            "Select 'vectorstore' for unstructured documentation, resumes, or policy questions. "
            "Select 'relational_db' for tabular/transactional queries (user records, revenue, stats). "
            "Select 'direct_llm' for general chit-chat, greetings, or common logic."
        )
    )

# 2. Router initialization using Ollama
llm = ChatOllama(model="llama3.2", temperature=0)
structured_router = llm.with_structured_output(RouteQuery)

system_prompt = """You are an expert request router in an enterprise backend platform.
Analyze the incoming query and select the single best data source."""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{question}")
])

# Runnable chain to import into FastAPI
question_router = prompt | structured_router