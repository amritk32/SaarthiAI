import logging
import json
import os

class ExperimentLogs:
    def __init__(self):
        self.log_file = "experiment_logs.json"

        if os.path.exists(self.log_file):
            with open(self.log_file, "r") as f:
                self.logs = json.load(f)

        else:
            self.logs = {}

        return None
    
    def log_dataset_insights(self, analyzer_insights,preprocessor_insights,model_recommendations):
        self.logs["dataset_insights"] = analyzer_insights
        self.logs["preprocessor_insights"] = preprocessor_insights
        self.logs["model_recommendations"] = model_recommendations

        return self.logs
    
    def log_model_insights(self,leaderboard):
        self.logs["model_results"] = leaderboard

        return self.logs
        
        

    def save_logs(self):

        with open(self.log_file, "w") as f:
            json.dump(self.logs, f, indent=4,default=str)

        print(f"Logs saved to {self.log_file}")
