from Analyzer import DataAnalyzer , ModelRecommender
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split



class Preprocessor:
    def __init__(self,X_train,y_train,insights,target_name,impute):
        self.df = X_train.copy()
        self.y_train = y_train
        self.imputation_choice = impute
        self.target_name = target_name
        self.insights = insights
        self.fill_values = {}
        self.preprocessor_insights = {}
        self.median_imputed = []
        self.mean_imputed = []
        self.constant_imputed = []
        self.groupby_mean_imputed = []
        self.groupby_median_imputed = []
        self.dropped = []
        self.not_dropped = []

        return None

    def fit_transform(self,analyzer_insights):
        self.num_cols = self.df.select_dtypes(include = np.number).columns.tolist()
        # Categorical Preprocessing Still Pending
        self.cat_cols = self.df.select_dtypes(include = ['object','category']).columns.tolist()
        current_decision = ""
        for col in self.num_cols:
            if col in self.insights:
                missing_pct = self.insights[col]['Missing_Values_Pct']
                skewness = analyzer_insights[col]['Skewness']
                
                # 0% Missing - Skip
                if missing_pct == 0:
                    continue
                
                print(f"\n📊 Column: '{col}' | Missing: {missing_pct}% | Skewness: {skewness}")
                
                # Condition 1: Less than 5% Missing
                if missing_pct < 5.0:
                    suggestion = "Median" if abs(skewness) > 1.0 else "Mean"
                    print(f"💡 Analyzer Suggestion: {suggestion} (Based on Skewness)")
                    
                    config = self.imputation_choice[col]
                    strategy = config["strategy"]
                    if strategy == "": 
                        strategy = suggestion.lower()
                        
                    if strategy == 'median':
                        current_decision = "median"
                        self.median_imputed.append(col)
                        median_value = self.df[col].median()
                        self.fill_values[col] = median_value
                        self.df[col] = self.df[col].fillna(median_value)
                        print(f"✅ Imputed '{col}' with Median.")
                    elif strategy == 'mean':
                        current_decision = "mean"
                        self.mean_imputed.append(col)
                        mean_value = self.df[col].mean()
                        self.fill_values[col] = mean_value
                        self.df[col] = self.df[col].fillna(mean_value)
                        print(f"✅ Imputed '{col}' with Mean.")
                    else:
                        print(f"❌ Invalid choice. Skipping '{col}'.")

                # Condition 2: 5% to 80% Missing
                elif 5.0 <= missing_pct <= 80.0:
                    print("⚠️ Missing data is between 5% and 80%.")
                    print("Options: 1. Mean | 2. Median | 3. Constant | 4. Groupby Mean | 5. Groupby Median")
                    config = self.imputation_choice[col]
                    strategy = config["strategy"]
                    
                    if strategy == 'mean':
                        current_decision = "mean"
                        self.mean_imputed.append(col)
                        mean_value = self.df[col].mean()
                        self.fill_values[col] = mean_value
                        self.df[col] = self.df[col].fillna(mean_value)
                    elif strategy == 'median':
                        current_decision = "median"
                        self.median_imputed.append(col)
                        median_value = self.df[col].median()
                        self.fill_values[col] = median_value
                        self.df[col] = self.df[col].fillna(median_value)
                    elif strategy == 'constant':
                        val = config["value"]
                        current_decision = f"Constant Value {val}"
                        self.constant_imputed.append(col)
                        self.fill_values[col] = float(val)
                        self.df[col] = self.df[col].fillna(float(val))
                    elif strategy in ['groupby_mean', 'groupby_median']:
                        # Groupby ke liye user se column puchna padega
                        group_col = config["group_col"]
                        if group_col in self.df.columns :
                            # Agar groupby column target me ba ya df me 
                            if strategy == 'groupby_mean':
                                mapping = self.df.groupby(group_col)[col].mean().to_dict()
                                self.fill_values[col] = {
                                "strategy": "groupby_mean",
                                "group_col": group_col,
                                "mapping": mapping
                                }
                                current_decision = f"groupby_mean: {group_col}"
                                self.groupby_mean_imputed.append(col)
                                self.df[col] = self.df[col].fillna(
                                self.df[group_col].map(mapping)
                                )
                            else:
                                mapping = self.df.groupby(group_col)[col].median().to_dict()
                                self.fill_values[col] = {
                                "strategy": "groupby_median",
                                "group_col": group_col,
                                "mapping": mapping
                                }
                                current_decision = f"groupby_median: {group_col}"
                                self.groupby_median_imputed.append(col)
                                self.df[col] = self.df[col].fillna(
                                self.df[group_col].map(mapping)
                                )
                            print(f"✅ Filled '{col}' using {strategy} grouped by '{group_col}'.")
                        else:
                            print(f"❌ Column '{group_col}' not found. Skipping.")
                    else:
                        print(f"❌ Invalid choice. Skipping '{col}'.")

                # Condition 3: Greater than 80% Missing
                elif missing_pct > 80.0:
                    print("🚨 High Missing Data! Analyzer Suggestion: DROP")
                    config = self.imputation_choice[col]
                    strategy = config["strategy"]
                    if strategy == 'drop':
                        column = col
                        current_decision = f"dropped:{column}"
                        self.dropped.append(col)
                        self.fill_values[col] = f"Dropped Columns {column}"
                        self.df = self.df.drop(columns=[col])
                        print(f"🗑️ Dropped column '{col}'.")
                    else:
                        current_decision = f"column_kept:{col}"
                        self.not_dropped.append(col)
                        print(f"⚠️ Column '{col}' kept as per user request. (Please handle missing values manually)")

                self.preprocessor_insights[col] = {
                    "missing_pct" : missing_pct,
                    "skewness": skewness,
                    "strategy" : current_decision,
                    "fill_value" : self.fill_values.get(col,None) 
                }

        print("\n✨ Interactive Preprocessing Complete!")
        return self.df
    
    def preprocessor_Insights(self):

        return self.preprocessor_insights
    
    def transform(self, X_test):

        X_test = X_test.copy()

        for col, value in self.fill_values.items():

            # =====================================
            # DROPPED COLUMNS
            # =====================================

            if isinstance(value, str):

                if "Dropped Columns" in value:

                    X_test = X_test.drop(
                        columns=[col],
                        errors="ignore"
                    )

                continue

            # =====================================
            # GROUPBY STRATEGIES
            # =====================================

            if isinstance(value, dict):

                if value["strategy"] == "groupby_mean":

                    X_test[col] = X_test[col].fillna(
                        X_test[value["group_col"]].map(
                            value["mapping"]
                        )
                    )

                elif value["strategy"] == "groupby_median":

                    X_test[col] = X_test[col].fillna(
                        X_test[value["group_col"]].map(
                            value["mapping"]
                        )
                    )

                continue

            # =====================================
            # NORMAL NUMERIC FILL
            # =====================================

            if isinstance(value, (int, float,np.integer ,np.floating)):

                X_test[col] = X_test[col].fillna(value)

        return X_test


