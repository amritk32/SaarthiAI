import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

class DataAnalyzer:
    def __init__(self,d_f, target_column,task_type):
        """
        Initialize the DataAnalyzer for Automated MLOps Pipeline.
        """
        dataframe = d_f
        self.df = dataframe.copy()
        self.X = dataframe.drop(columns=target_column)
        self.y = dataframe[target_column]
        # self.dangerous_cols = []
        self.X_train , self.X_test , self.y_train, self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=42) 
        self.target_column = target_column
        self.features = [col for col in self.df.columns if col != self.target_column]
        self.task = task_type
        self.analysis_df = self.X_train.copy()
        # Select Numeric and Categorical Columns
        self.num_cols = self.df[self.features].select_dtypes(include=np.number).columns.tolist()
        self.cat_cols = self.df[self.features].select_dtypes(include=['object', 'category']).columns.tolist()
        
        self.insights = {}
        self.dangerous = {}
        self.categorical_insights = {}

        return None
        
    
    def _detect_outliers_iqr(self, series):
        """Helper function to count outliers using the IQR method."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = ((series < lower_bound) | (series > upper_bound)).sum()
        return int(outliers)

    def analyze_numeric_columns(self):
        """
        For each numeric column detect skewness, Outliers percentage, missing values, 
        and determine imputation strategy based on missing percentage.
        """
        total_rows = len(self.analysis_df)
        recomended_strategy = None

        
        for col in self.num_cols:
            col_data = self.analysis_df[col]
            non_null = len(col_data.dropna())
            missing_count = col_data.isnull().sum()
            missing_pct = (missing_count / total_rows) * 100
            

            
            
            # Detect Skewness and Outliers % (calculated on non-null data)
            skewness = col_data.skew()
            outliers_cnt = self._detect_outliers_iqr(col_data.dropna())
            if non_null > 0:
                outliers_pct = (outliers_cnt/len(col_data.dropna()))*100
            else:
                outliers_pct = 0
            # Missing Value Rules Engine (As specified)
            missing_action = ""
            if missing_pct == 0:
                recomended_strategy = "no_imputation_needed"
                missing_action = "No Missing Values"
            elif missing_pct < 5.0:
                # 1) < 5% -> Imputation (Based on outliers and normal distribution percentage)
                if abs(skewness) > 0.9 or outliers_pct > 5.0:
                    recomended_strategy = "median"
                    missing_action = "Impute -> (Suggestion: Median due to High Outliers/Skewness(threshold = 0.9))"
                else:
                    recomended_strategy = "mean"
                    missing_action = "Impute -> (Suggestion: Mean due to Normal Distribution)"
                    
            elif 5.0 <= missing_pct <= 80.0:
                # 2) 5% to 80% -> Requires user decision based on business importance
                missing_action = "User Decision Required"
                recomended_strategy = "user_decision"
                
            else:
                # 3) > 80% -> Suggest Drop
                recomended_strategy = "drop"
                missing_action = "Suggested action -> Drop"

            # Store insights
            self.insights[col] = {
                'Missing_Values_Pct': round(missing_pct, 2),
                'Skewness': round(skewness, 4),
                'Outliers_Pct': round(outliers_pct, 2),
                "Analyzer_Recommendation" : {
                    "imputation_strategy" : recomended_strategy
                }
            }

        return self.insights

    def analyze_categorical_columns(self):
        self.cat_cols = self.df[self.features].select_dtypes(include = ['object','category']).columns.tolist()
        encoder_Suggestion = ""
        for col in self.cat_cols:
            unique_count = self.analysis_df[col].nunique()
            unique_pct = (unique_count/len(self.analysis_df))*100

            missing_pct = self.analysis_df[col].isnull().sum()/len(self.analysis_df)*100

            if unique_count == 2: encoder_Suggestion = "ordinal_encoding"
            elif unique_count <= 10: encoder_Suggestion = "one_hot_encoding"
            elif unique_count <= 50 : encoder_Suggestion = "frequency_encoding"
            else:  encoder_Suggestion = "user_decision"

            self.categorical_insights[col] = {
                'Unique_Values_Count' : unique_count,
                'Unique_Pct' : round(unique_pct,4),
                'Missing_Pct' : round(missing_pct,4),
                # "Analyzer_Recomendation" : "most_frequent",
                "Encoding_Suggestion" : encoder_Suggestion
            }

        return self.categorical_insights
    

    def analyze_dangerous_columns(self):
        for col in self.analysis_df:
            if col == self.target_column:
                continue

            unique_ratio = self.df[col].nunique()/len(self.analysis_df)
            col_lower = col.lower()

            suspicious_keywords = [
                "id",
                "uuid",
                "serial",
                "index",
                "key"
            ]
            if (unique_ratio > 0.95 and any(k in col_lower for k in suspicious_keywords)):

                self.dangerous[col] = {
                    "Column_Name" : col,
                    "Cardinality_Ratio" : unique_ratio,
                    "Danger" : "Highly_Cardinal",
                    "Analyzer_Suggestion" : "Drop"
                }

        return self.dangerous








class ModelRecommender:
    def __init__(self, task_type, total_features, num_features, data_insights):
        """
        Initializes the Model Recommender.
        
        Parameters:
        - task_type: 'regression' or 'classification'
        - total_features: Total number of features in the dataset
        - num_features: Number of numerical features
        - data_insights: Dictionary containing insights from DataAnalyzer 
                         (Skewness, Outliers_Pct for each numeric column)
        """
        self.task_type = task_type.lower()
        self.total_features = total_features
        self.num_features = num_features
        self.data_insights = data_insights
        
        self.recommendations = {
            'Primary_Models': [],
            'Secondary_Models': [],
            'Reasoning': "",
            'Distortion_level':""
        }

    def _assess_data_distortion(self):
        """
        Analyzes the insights to determine the overall level of data distortion 
        (skewness and outliers).
        Returns a distortion score (Low, Medium, High).
        """
        high_skew_count = 0
        high_outlier_count = 0
        
        if not self.data_insights:
            return "Medium" # Default fallback if no insights provided

        for col, insights in self.data_insights.items():
            # Check Skewness (Threshold usually > 0.75 or < -0.75 for high skew)
            if abs(insights.get('Skewness', 0)) > 0.9:
                high_skew_count += 1
                
            # Check Outliers (Threshold > 5% is considered high for linear models)
            if insights.get('Outliers_Pct', 0) > 5.0:
                high_outlier_count += 1

        skew_ratio = high_skew_count / self.num_features if self.num_features > 0 else 0
        outlier_ratio = high_outlier_count / self.num_features if self.num_features > 0 else 0

        # Logic for High Distortion
        if skew_ratio > 0.5 or outlier_ratio > 0.2:
             return "High"
        # Logic for Low Distortion
        elif skew_ratio < 0.1 and outlier_ratio < 0.05:
            return "Low"
        else:
            return "Medium"

    def recommend_models(self):
        """
        Recommends models based on the task type and data distortion level.
        """
        distortion_level = self._assess_data_distortion()

        if self.task_type == 'regression':
            if distortion_level == "High":
                self.recommendations['Primary_Models'] = [
                    'XGBoost Regression', 
                    'LightGBM Regression', 
                    'CatBoost Regression',
                    'Random Forest Regression'
                ]
                self.recommendations['Secondary_Models'] = [
                    'ElasticNet Regression ',
                    'Ridge Regression'
                ]
                self.recommendations['Reasoning'] = (
                    "High Skewness or Many Outliers detected. "
                    "Decision: Tree-based and Gradient Boosting algorithms are recommended "
                )
            
            elif distortion_level  == "Medium":
                 self.recommendations['Primary_Models'] = [
                    'Linear Regression',
                    'XGBoost Regression', 
                    'Elastic Net Regression', 
                    'SGD Regression'
                ]
                 self.recommendations['Secondary_Models'] = [
                    'CatBoost Regression',
                    'LightGBM Regression',
                    'Ridge Regression'
                 ]
                 self.recommendations['Reasoning'] = (
                    "Low to Medium skewness with fewer outliers detected (Almost Gaussian). "
                    "Decision: Linear Models are recommended as the data shows approximately linear relationships."
                 )
            else:
                self.recommendations['Primary_Models'] = [
                    'Linear Regression',
                    'Ridge Regression',
                    'Lasso Regression',
                    'SGD Regression'
                ]
                self.recommendations['Secondary_Models'] = [
                    'Elastic Net Regression',
                    'LightGBM Regression',
                    'XGBoost Regression'
                 ]
                self.recommendations['Reasoning'] = (
                    "Low to Medium skewness with fewer outliers detected (Almost Gaussian). "
                    "Decision: Linear Models are recommended as the data shows approximately linear relationships."
                 )

        
        elif self.task_type == 'classification':
             if distortion_level == "High":
                self.recommendations['Primary_Models'] = [
                    'XGBoost Classifier', 
                    'LightGBM Classifier', 
                    'CatBoost Classifier',
                    'Random Forest Classifier'
                ]
                self.recommendations['Secondary_Models'] = [
                    'Ridge Classifier',
                    'Logistic Regression'
                ]
                self.recommendations['Reasoning'] = (
                    "Data has high skewness and many outliers. "
                    "Decision: Tree-based and Gradient Boosting algorithms (XGBoost, LightGBM, CatBoost, Random Forest) "
                )
            
             elif distortion_level == "Medium":
                 self.recommendations['Primary_Models'] = [
                    'Logistic Regression',
                    'SGD Classifier',
                    'Ridge Classifier (L2)',
                    'CatBoost Classifier',
                ]
                 self.recommendations['Secondary_Models'] = [
                    'LightGBM Classifier ',
                    'XGBoost Classifier'
                 ]
                 self.recommendations['Reasoning'] = (
                    "Low to Medium skewness with fewer outliers detected (Almost Gaussian). "
                    "Decision: Linear Classifiers (Logistic Regression, SGD Classifier, L1/L2 Classifiers) "
                    "are recommended as the data allows for clear linear decision boundaries."
                 )
             else:
                 self.recommendations['Primary_Models'] = [
                    'Logistic Regression',
                    'SGD Classifier',
                    'Ridge Classifier (L2)',
                    'Lasso Classifier'
                ]
                 self.recommendations['Secondary_Models'] = [
                    'LightGBM Classifier (Fast baseline)',
                    'XGBoost Classifier',
                    'CatBoost Classifier'
                 ]
                 self.recommendations['Reasoning'] = (
                    "Low to Medium skewness with fewer outliers detected (Almost Gaussian). "
                    "Decision: Linear Classifiers (Logistic Regression, SGD Classifier, L1/L2 Classifiers) "
                    "are recommended as the data allows for clear linear decision boundaries."
                 )
                 
        self.recommendations["Distortion_level"] = distortion_level
        return self.recommendations

    def generate_recommendation_report(self, output_file='model_recommendation_report.txt'):
        """Saves the recommendations to a text file."""
        self.recommend_models()
        
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("🤖 MODEL RECOMMENDER ENGINE 🤖\n")
            f.write("="*70 + "\n")
            f.write(f"Task Detected: {self.task_type.upper()}\n")
            f.write(f"Data Distortion Level: {self._assess_data_distortion()}\n")
            f.write("-" * 70 + "\n\n")
            
            f.write("🧠 REASONING:\n")
            f.write(f"{self.recommendations['Reasoning']}\n\n")
            
            f.write("🏆 PRIMARY RECOMMENDED MODELS:\n")
            for idx, model in enumerate(self.recommendations['Primary_Models'], 1):
                f.write(f"  {idx}. {model}\n")
            
            f.write("\n🥈 SECONDARY MODELS (Worth Testing):\n")
            for idx, model in enumerate(self.recommendations['Secondary_Models'], 1):
                f.write(f"  {idx}. {model}\n")
                
        print(f"✅ Model recommendations pushed to {output_file}")