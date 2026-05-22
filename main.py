from logs import ExperimentLogs
from Analyzer import DataAnalyzer, ModelRecommender
from Preprocessor import Preprocessor
from Models import classifiers, Regressor
from ModelRunner import RunModels
from Basemodel import Train
import pandas as pd

if __name__ == "__main__":
    df = pd.read_csv("path.csv")
    target = "Target_var" 
    y = df[target]

    # Train Test Split
    
    brain = DataAnalyzer(df,target,task_type="regression/classification(auto detection)")
    analyzer_insights = brain.analyze_numeric_columns()
    preprocessor = Preprocessor(brain.X_train,brain.y_train,analyzer_insights,target)


    # Train Preprocessing
    X_train_processed = preprocessor.fit_transform(analyzer_insights)
    X_test_processed = preprocessor.transform(brain.X_test)

    _preprocessor_insights = preprocessor.preprocessor_Insights()

    logger = ExperimentLogs()
    logger.log_dataset_insights(analyzer_insights,_preprocessor_insights)
    logger.save_logs()