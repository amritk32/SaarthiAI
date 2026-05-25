from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from pydantic import BaseModel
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
        max_output_tokens=1200,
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
# STRUCTURED LLM
# =========================================================

structured_LLM = LLM.with_structured_output(MetaData)

# =========================================================
# CONTEXT COMPRESSION
# Prevent gigantic prompts
# =========================================================

compressed_analyzer = str(analyzer_logs)[:4000]
compressed_preprocessor = str(preprocessor_logs)[:4000]

# =========================================================
# PROMPT TEMPLATE
# =========================================================

prompt = PromptTemplate(
    input_variables=[
        "analyzer",
        "preprocessor"
    ],

    template="""

You are NexusAI,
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
- Never return invalid JSON.

=========================================================

RETURN STRICTLY THIS JSON FORMAT:

{{
    "risky_columns": [],

    "preprocessing_mismatches": {{}},

    "improvement_suggestions": [],

    "reasoning": ""
}}

"""
)

# =========================================================
# FINAL PROMPT
# =========================================================

formatted_prompt = prompt.format(
    analyzer=compressed_analyzer,
    preprocessor=compressed_preprocessor
)

# =========================================================
# SAFE INVOCATION
# =========================================================

try:

    response = structured_LLM.invoke(formatted_prompt)

    print("\n========== NEXUS AI RESPONSE ==========\n")

    print(response)

except Exception as e:

    print("\nLLM ERROR:\n")

    print(str(e))