from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from pydantic import BaseModel
from langchain_core.output_parsers import JsonOutputParser
from logs import ExperimentLogs

import json
import torch

# =========================================================
# GPU / DEVICE DETECTION
# =========================================================

HAS_CUDA = torch.cuda.is_available()

# =========================================================
# SMART MODEL ROUTING
# =========================================================

USE_LOCAL_LLM = False

# =========================================================
# PRIMARY CLOUD MODEL
# =========================================================

if not USE_LOCAL_LLM:

    LLM = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key="AIzaSyDrgfk2RE92aFrN7XLkNmhCLf0rTkRFzQA",
        temperature=0.1,
        max_output_tokens=10000,
    )

# =========================================================
# LOCAL OLLAMA FALLBACK
# =========================================================

else:

    # BEST FOR GTX 1650
    LOCAL_MODEL = "phi3"

    LLM = ChatOllama(
        model=LOCAL_MODEL,
        temperature=0.1,
    )

# =========================================================
# LOGS
# =========================================================

logs = ExperimentLogs()

with open("experiment_logs.json", "r") as f:
    experiment_logs = json.load(f)

analyzer_logs = experiment_logs["dataset_insights"]
preprocessor_logs = experiment_logs["preprocessor_insights"]

# =========================================================
# STRUCTURED OUTPUT SCHEMA
# =========================================================

class MetaData(BaseModel):

    risky_columns: list[str] = []

    preprocessing_mismatches: dict = {}

    improvement_suggestions: list[str] = []

    reasoning: str = ""


# =========================================================
# CONTEXT COMPRESSION
# Prevent gigantic prompts
# =========================================================

compressed_analyzer = str(analyzer_logs)[:4000]
compressed_preprocessor = str(preprocessor_logs)[:4000]

# =========================================================
# PROMPT TEMPLATE
# =========================================================

parser = JsonOutputParser(pydantic_object=MetaData)

prompt = PromptTemplate(
    input_variables=[
        "analyzer",
        "preprocessor",
        "format_instructions"
    ],

    template="""

You are SaarthiAI,
an elite AI and Machine Learning Engineer.

You specialize in:
- preprocessing validation
- ML pipeline auditing
- feature engineering
- AutoML reasoning
- model optimization

=========================================================

DATASET ANALYZER INSIGHTS:
{analyzer}

=========================================================

PREPROCESSOR INSIGHTS:
{preprocessor}

=========================================================

YOUR TASKS:

1. Detect dangerous preprocessing decisions.
2. Compare analyzer recommendations vs actual preprocessing.
3. Detect feature engineering risks.
4. Explain mismatches.
5. Suggest optimizations.
6. Suggest memory-efficient preprocessing.
7. Suggest GPU-friendly optimizations.
8. Suggest better ML approaches if needed.

=========================================================

IMPORTANT RULES:

- Think like a senior ML engineer.
- Be highly analytical.
- Explain clearly.
- Avoid hallucinations.

=========================================================

CRITICAL : You must write a detailed 'reasoning' field (5 - 10) sentences minimum 
Explain your thought process step by step do not leave the field empty
{format_instructions}
"""
)

# =========================================================
# FINAL PROMPT
# =========================================================

chain = prompt | LLM | parser

try:
    response = chain.invoke({
        "analyzer" : compressed_analyzer,
        "preprocessor" : compressed_preprocessor,
        "format_instructions" : parser.get_format_instructions()
    })

    print("\n=====Saarthi AI response=====\n")
    print("Risky Columns: ",response.get("risky_columns"))
    print("Mismatches: ",response.get("preprocessing_mismatches"))
    print("Suggestions: ",response.get("improvement_suggestions"))
    print("\n=====Reasoning=====\n")
    print(response.get("reasoning"))

except Exception as e:
    print("\nLLM Error: \n",str(e))

    raw = (prompt|LLM).invoke({
        "analyzer" : compressed_analyzer,
        "preprocessor" : compressed_preprocessor,
        "format_instructions" : parser.get_format_instructions(),
    })

    print("\nRAW Output: \n",raw.content)