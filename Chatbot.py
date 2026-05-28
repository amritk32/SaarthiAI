from langchain_ollama import ChatOllama ,OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import JSONLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json


def convert_json_to_nlp(data: dict) -> str:

    final_text = []

    # =========================================================
    # DATASET INSIGHTS
    # =========================================================

    final_text.append("DATASET INSIGHTS:\n")

    dataset_insights = data.get("dataset_insights", {})

    for column, details in dataset_insights.items():

        missing = details.get("Missing_Values_Pct", "Unknown")
        skewness = details.get("Skewness", "Unknown")
        outliers = details.get("Outliers_Pct", "Unknown")

        recommendation = details.get(
            "Analyzer_Recommendation", {}
        ).get("imputation_strategy", "Unknown")

        text = (
            f"Column '{column}' has "
            f"{missing}% missing values, "
            f"skewness of {skewness}, "
            f"and {outliers}% outliers. "
            f"Recommended imputation strategy is '{recommendation}'."
        )

        final_text.append(text)

    # =========================================================
    # PREPROCESSOR INSIGHTS
    # =========================================================

    final_text.append("\nPREPROCESSOR INSIGHTS:\n")

    preprocessor = data.get("preprocessor_insights", {})

    for column, details in preprocessor.items():

        strategy = details.get("strategy")
        encoding = details.get("encoding")
        imputation = details.get("imputation")
        danger = details.get("Danger")
        action = details.get("Action")

        if strategy:

            text = (
                f"Column '{column}' uses "
                f"'{strategy}' imputation strategy."
            )

            final_text.append(text)

        if encoding:

            text = (
                f"Column '{column}' uses "
                f"'{encoding}' encoding."
            )

            final_text.append(text)

        if imputation:

            text = (
                f"Column '{column}' missing values are handled using "
                f"'{imputation}' imputation."
            )

            final_text.append(text)

        if danger:

            text = (
                f"Column '{column}' is marked as "
                f"'{danger}' and action suggested is '{action}'."
            )

            final_text.append(text)

    # =========================================================
    # MODEL RECOMMENDATIONS
    # =========================================================

    final_text.append("\nMODEL RECOMMENDATIONS:\n")

    model_info = data.get("model_recommendations", {})

    primary_models = model_info.get("Primary_Models", [])
    secondary_models = model_info.get("Secondary_Models", [])

    reasoning = model_info.get("Reasoning", "")
    distortion = model_info.get("Distortion_level", "")

    final_text.append(
        f"Primary recommended models are: "
        f"{', '.join(primary_models)}."
    )

    final_text.append(
        f"Secondary recommended models are: "
        f"{', '.join(secondary_models)}."
    )

    final_text.append(
        f"Reasoning behind recommendation: {reasoning}"
    )

    final_text.append(
        f"Detected dataset distortion level is '{distortion}'."
    )

    return "\n".join(final_text)


# LLM1

LLM1 = ChatOllama(
    model = "phi3",
    temperature = 0.1
)


with open("experiment_logs.json","r") as f:
    data = json.load(f)

nlp_text = convert_json_to_nlp(data)
# 


# Prompt

prompt = PromptTemplate(
    input_variables = ["content"],
    template = """
    You are a senior data scientist your task is to analyze the report and give technical and statistical explanation.

    Here is the data report {content}. (Explain why which model performed better than other model and how 
    performance of the models depend upon the statistical preprocessing.)

    Rules:
    1) Do not Hallucinate.
    2) Do not give out of context information.
    3) Stay grounded.
    4) Only give explanation about the content strictly.
    5) If user asks something irrelavant then reply as "Sorry, I can't understand" 
"""
)

# Embedding Model

embedding_model = OllamaEmbeddings(
    model = "nomic-embed-text"
)

# Text Splitter

chunks = []

# Dataset Insights Chunk
dataset_chunk = Document(
    page_content="\n".join(
        [
            text for text in nlp_text.split("\n")
            if "DATASET INSIGHTS" in text
            or "missing values" in text
            or "skewness" in text
            or "outliers" in text
        ]
    )
)

# Preprocessor Chunk
preprocessor_chunk = Document(
    page_content="\n".join(
        [
            text for text in nlp_text.split("\n")
            if "PREPROCESSOR INSIGHTS" in text
            or "encoding" in text
            or "imputation" in text
            or "strategy" in text
        ]
    )
)

# Model Recommendation Chunk
model_chunk = Document(
    page_content="\n".join(
        [
            text for text in nlp_text.split("\n")
            if "MODEL RECOMMENDATIONS" in text
            or "recommended models" in text
            or "Reasoning behind recommendation" in text
            or "distortion level" in text
        ]
    )
)

chunks.extend([
    dataset_chunk,
    preprocessor_chunk,
    model_chunk
])

documents = [Document(page_content = nlp_text)]

# Vector Database

vector_database = FAISS.from_documents(
    chunks,
    embedding_model
)

# Retriever
retriever = vector_database.as_retriever(
    search_type = "similarity",
    search_kwargs = {"k":3}
)

# Final Pipeline

final_pipeline = prompt | LLM1 | StrOutputParser()

# Chatbot
def chatbot(query : str):
    # Semantic Search
    retrieved_docs = retriever.invoke(query)

    # Combine retrieved chunks
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # Final Prompt Input

    response = final_pipeline.invoke(
        {"content":context}
    )

    return response

user_query = input("Ask Nexus AI... \n")

response = chatbot(user_query)

print(response)