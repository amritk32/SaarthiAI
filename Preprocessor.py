from Analyzer import DataAnalyzer , ModelRecommender
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder



class Preprocessor:
    def __init__(self,X_train,y_train,insights,target_name,impute,cat_impute,cat_insights,danger_insights,danger_choice):
        self.df = X_train.copy()
        self.y_train = y_train
        self.imputation_choice = impute
        self.cat_impute_choice = cat_impute
        self.danger_c = danger_choice
        self.target_name = target_name
        self.insights = insights
        self.categorical_insights = cat_insights
        self.fill_values = {}
        self.preprocessor_insights = {}
        self.median_imputed = []
        self.cat_dropped = []
        self.danger = danger_insights
        self.mean_imputed = []
        self.cat_imputed = []
        self.constant_imputed = []
        self.groupby_mean_imputed = []
        self.encoders = {}
        self.cat_fill_values = {}
        self.groupby_median_imputed = []
        self.dropped = []
        self.cat_imputation_config = {}
        self.not_dropped = []

        

    def fit_transform(self,analyzer_insights):
        

        self.num_cols = self.df.select_dtypes(include = np.number).columns.tolist()
        # Categorical Preprocessing Still Pending
        self.cat_cols = self.df.select_dtypes(exclude = np.number).columns.tolist()
        current_decision = ""
        for col in self.num_cols:
            if col in self.insights:
                missing_pct = self.insights[col]['Missing_Values_Pct']
                skewness = analyzer_insights[col]['Skewness']

                unique_count = self.df[col].nunique()
                unique_ratio = unique_count/len(self.df)

                # if (unique_ratio >= 0.95 and( 'id' in col.lower() or "name" in col.lower() or "uuid" in col.lower() or "serial" in col.lower())) :
                #     self.df = self.df.drop(columns = [col])
                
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
                    if strategy == "drop": 
                        column = col
                        strategy = "drop"
                        current_decision = "drop"
                        self.dropped.append(col)
                        self.fill_values[col] = f"Dropped Columns {column}"
                        self.df = self.df.drop(columns=[col])
                        print(f"🗑️ Dropped column '{col}'.")
                        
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

                                self.df[col] = self.df.fillna(self.df[col].mean())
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
                                self.df[col] = self.df.fillna(self.df[col].median())
                            print(f"✅ Filled '{col}' using {strategy} grouped by '{group_col}'.")
                    elif strategy == "drop":
                        column = col
                        strategy = "drop"
                        current_decision = "drop"
                        self.dropped.append(col)
                        self.fill_values[col] = f"Dropped Columns {column}"
                        self.df = self.df.drop(columns=[col])
                        print(f"🗑️ Dropped column '{col}'.")
                        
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

        
        for col in self.cat_cols:
            if col not in self.df.columns:
                continue
            if col in self.categorical_insights:
                missing_pct_c = self.categorical_insights[col]['Missing_Pct']

                cat_strategy = None
                if missing_pct_c > 0.0:
                    config = self.cat_impute_choice[col]
                    strategy = config["strategy"]

                    cat_strategy = strategy
                    if strategy == "most_frequent": 
                        self.cat_imputed.append(col)
                        most_frequent = self.df[col].mode()[0]
                        self.df[col] = self.df[col].fillna(most_frequent)

                        self.cat_fill_values[col] = {
                            "strategy" : "most_frequent",
                            "value" : most_frequent
                        }
                    else:
                        self.cat_dropped.append(col)
                        self.df = self.df.drop(columns = [col])
                        continue

                
                encode = self.categorical_insights[col]["Encoding_Suggestion"]

                if encode == "ordinal_encoding":
                    oe = OrdinalEncoder(handle_unknown = "use_encoded_value",unknown_value = -1)
                    self.df[[col]] = oe.fit_transform(self.df[[col]])

                    self.encoders[col] = {
                        "type" : "ordinal_encoder",
                        "encoder" : oe
                    }


                elif encode == "one_hot_encoding":
                    ohe = OneHotEncoder(drop = "first" , handle_unknown = "ignore",sparse_output = False)
                    encoded =  ohe.fit_transform(self.df[[col]])
                    encoded_df = pd.DataFrame(encoded, 
                                columns = ohe.get_feature_names_out([col]),
                                index = self.df.index)
                    

                    self.df = pd.concat([self.df, encoded_df],axis = 1)
                    self.df = self.df.drop(columns = [col])

                    self.encoders[col] = {
                        "type" : "one_hot_encoder",
                        "encoder" : ohe,
                        "columns" : ohe.get_feature_names_out([col]).tolist()
                    }

                elif encode == "frequency_encoding" :
                    freq_map = self.df[col].value_counts(normalize = True)
                    self.df[col] = self.df[col].map(freq_map)
                    self.encoders[col] = {
                        "type" : "frequency_encoder",
                        "encoder" : freq_map.to_dict()
                    }
                elif encode == "drop":
                    self.cat_dropped.append(col)
                    self.df = self.df.drop(columns = [col])

                    self.encoders[col] = {
                        "type" : "drop"
                    }

                self.preprocessor_insights[col] = {
                    "missing_pct" : missing_pct_c,
                    "encoding": encode,
                    "imputation" : cat_strategy,

                }


#       Dangerous Columns Analysis
        for col in self.df.columns:
            if col not in self.danger:
                continue

            danger_col = self.danger[col]["Danger"]

            if danger_col == "Highly_Cardinal":
                if self.danger_c == "drop":
                    action = "drop"
                    self.df = self.df.drop(columns = [col])
                else:
                    action = "keep"
                    continue

                self.preprocessor_insights[col] = {
                    "Column_Name" : col,
                    "Danger" : "Highly_Cardinal",
                    "Action" : action
                }


        self.final_columns = self.df.columns.tolist()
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

        
        # Categorical Transform
        for col , info in self.cat_fill_values.items():
            if col not in X_test.columns : X_test[col] = np.nan
            if info["strategy"] == "most_frequent":
                X_test[col] = X_test[col].fillna(info["value"])
        # Encoders
        for col, encoder_info in self.encoders.items():
            if col not in X_test.columns : continue
            encoder_type = encoder_info["type"]
            if encoder_type == "ordinal_encoder":
                oe = encoder_info["encoder"]
                X_test[[col]] = oe.transform(X_test[[col]])
            elif encoder_type == "one_hot_encoder":
                ohe = encoder_info["encoder"]
                encoded = ohe.transform(X_test[[col]])
                encoded_df = pd.DataFrame(encoded,columns = encoder_info["columns"],index = X_test.index)
                X_test = pd.concat([X_test,encoded_df],axis = 1)
                X_test = X_test.drop(columns = [col])
            elif encoder_type == "frequency_encoder" : 
                freq_map = encoder_info["encoder"]
                X_test[col] = X_test[col].map(freq_map)
                X_test[col] =  X_test[col].fillna(0)
            elif encoder_type == "drop" :
                X_test = X_test.drop(columns = [col], errors = "ignore") 

        # Dangerous Columns Dropping
        for col, info in self.danger.items():
            if col not in X_test.columns : continue
            if self.danger_c == "drop":
                X_test = X_test.drop(columns = [col])
            else:
                continue


        X_test = X_test.reindex(columns = self.final_columns, fill_value = 0)

        return X_test


