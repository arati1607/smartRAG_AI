import os
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings

# -------------------------------------------------------------------
# 1. Prepare Evaluation Dataset (Question, Generated Answer, Context)
# -------------------------------------------------------------------
eval_data = {
    "question": [
        "What did Arati do at Agiliad Technologies?",
        "Which backend technologies does Arati specialize in?"
    ],
    "answer": [
        "At Agiliad Technologies, Arati worked as a Java Backend Developer building REST APIs and backend services using Java, Spring Boot, Spring Data JPA, and PostgreSQL.",
        "Arati specializes in Java, Spring Boot, Microservices, REST APIs, PostgreSQL, and Kafka."
    ],
    "contexts": [
        [
            "Developed backend services and REST APIs using Java, Spring Boot, Spring Data JPA and PostgreSQL for hospital, device, and examination data at Agiliad Technologies (07/2022 - 09/2025)."
        ],
        [
            "Senior Backend Engineer with expertise in Java, Spring Boot microservices architecture, REST API design, PostgreSQL, and Apache Kafka."
        ]
    ]
}

dataset = Dataset.from_dict(eval_data)

# -------------------------------------------------------------------
# 2. Configure Local Evaluator Models (Ollama + HuggingFace)
# -------------------------------------------------------------------
print("⚙️ Initializing local evaluator models (Llama 3.2)...")

# Wrap Ollama LLM and HuggingFace Embeddings for RAGAS
evaluator_llm = LangchainLLMWrapper(ChatOllama(model="llama3.2"))
evaluator_embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
)

# -------------------------------------------------------------------
# 3. Execute RAGAS Benchmark
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("📊 Running RAGAS Evaluation Pipeline...")
    print("Evaluating: Faithfulness, Answer Relevancy, and Context Precision...\n")
    
    results = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )

    # -------------------------------------------------------------------
    # 4. Display Results
    # -------------------------------------------------------------------
    print("\n================ RAGAS EVALUATION REPORT ================")
    print(results)
    
    df = results.to_pandas()
    print("\nDetailed Metric Scores Per Question:")
    print(df[["question", "faithfulness", "answer_relevancy", "context_precision"]])