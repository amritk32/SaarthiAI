from langchain_core.prompts import PromptTemplate
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from logs import ExperimentLogs
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
import json

LLM = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    api_key = "AIzaSyDrgfk2RE92aFrN7XLkNmhCLf0rTkRFzQA",
    temperature = 0.1,
    max_output_tokens = 1000
)

logs = ExperimentLogs()

with open("experiment_logs.json","r") as f:
    experiment_logs = json.load(f)

analyzers_ = experiment_logs["dataset_insights"]
preprocessors_ = experiment_logs["preprocessor_insights"]

class MetaData(BaseModel):
    risky_columns : list[str] = []
    preprocessing_mismatches : dict = {}
    improvement_suggestions : list[str] = []
    reasoning : str = ""


structured_LLM = LLM.with_structured_output(MetaData)

prompt = PromptTemplate(
input_variables=["analyzer", "preprocessor"],
template="""
You are an expert AI and Machine Learning Engineer.

Analyze the following metadata logs carefully.

Analyzer Insights:
{analyzer}

Preprocessor Insights:
{preprocessor}

Your Tasks:

1. Compare analyzer recommendations with actual preprocessing choices.
2. Detect risky preprocessing decisions.
3. Explain preprocessing mismatches.
4. Suggest better preprocessing alternatives.
5. Provide detailed reasoning.

IMPORTANT:
Return output ONLY in the following JSON structure:

{{
"risky_columns": ["column1", "column2"],

"preprocessing_mismatches": {{
    "column_name": "reason"
}},

"improvement_suggestions": [
    "suggestion1",
    "suggestion2"
],

"reasoning": "Detailed explanation here"

}}

Rules:

- Never return empty JSON.
- Never skip fields.
- If no risky columns exist return [].
- If no mismatches exist return {{}}.
- Output must strictly match schema.
  """
)

formatted_prompt = prompt.format(
    analyzer = analyzers_,
    preprocessor = preprocessors_
)

response = structured_LLM.invoke(formatted_prompt)

