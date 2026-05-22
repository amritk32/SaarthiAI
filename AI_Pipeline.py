from langchain_core.prompts import PromptTemplate
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from logs import ExperimentLogs
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
import json

LLM = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    api_key = "AIzaSyDrgfk2RE92aFrN7XLkNmhCLf0rTkRFzQA",
    temperature = 0.1
)

logs = ExperimentLogs()

with open("experiment_logs.json","r") as f:
    experiment_logs = json.load(f)

analyzers_ = experiment_logs["dataset_insights"]
preprocessors_ = experiment_logs["preprocessor_insights"]

class MetaData(BaseModel):
    risky_columns : list[str]
    preprocessing_mismatches : dict
    improvement_suggestions : list[str]
    reasoning : str


structured_LLM = LLM.with_structured_output(MetaData)

prompt = PromptTemplate(
    input_variables = ["analyzer","preprocessor"],
    template = """
    You are an expert AI and Machine Learning Engineer.

    Analyze the following metadata Logs carefully.

    Analyzer Insights: {analyzer}

    Preprocessor Insights : {preprocessor}

    Your Task:
    1) Compare analyzer recommendations with actual preprocessing Choices.

    2) Explain possible reasons why recommended analyzer insights were better or worse in comparison with
    preprocessing Decision.

    3) Detect risky preprocessing decisions.

    4) Suggest Improvements (Example - If model performed bad with mean_imputation suggest why mean failed
    and what alternative can be used for that column).

    Return Detailed Reasoning
"""
)

formatted_prompt = prompt.format(
    analyzer = analyzers_,
    preprocessor = preprocessors_
)

response = structured_LLM.invoke(formatted_prompt)

print(response)