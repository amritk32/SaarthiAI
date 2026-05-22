from Analyzer import DataAnalyzer, ModelRecommender
import pandas as pd
from Models import Regressor, classifiers


analyzer = DataAnalyzer()


class RunModels:
    def __init__(self, dataframe, target, task, num_features, data_insights, choice,num_classes):
        self.X = dataframe.drop(columns=[target])
        self.y = dataframe[target]
        self.task_type = task.lower()
        self.user_choice = choice.upper()
        self.num_classes = num_classes
        
        # Ekdam sahi initialize kiya ba
        self.model_rec = ModelRecommender(
            task_type=self.task_type,
            total_features=len(dataframe.columns),
            num_features=num_features,
            data_insights=data_insights
        )

    def run_models(self):
        # Yahan hum jo bhi models call honge, unko is list mein save karenge
        models_to_train = []
        
        if self.task_type == "regression":
            distortion_level = self.model_rec._assess_data_distortion()
            
            if distortion_level == "High":
                if self.user_choice == "P":
                    # 2. task pass kiya aur list mein append kiya taaki objects save rahein
                    models_to_train.append(Regressor.get_xgb_regressor(self.task_type))
                    models_to_train.append(Regressor.get_light_gbm_regressor(self.task_type))
                    models_to_train.append(Regressor.get_catboost_regressor_model(self.task_type)) 
                    models_to_train.append(Regressor.get_random_forest_regressor(self.task_type))
                elif self.user_choice == "S":
                    models_to_train.append(Regressor.get_elastic_net(self.task_type))
                    models_to_train.append(Regressor.get_ridge(self.task_type))
            
            elif distortion_level == "Medium":
                if self.user_choice == "P":
                    models_to_train.append(Regressor.get_linear_regression(self.task_type))
                    models_to_train.append(Regressor.get_xgb_regressor(self.task_type))
                    models_to_train.append(Regressor.get_elastic_net(self.task_type))
                    models_to_train.append(Regressor.get_sgd_regressor_model(self.task_type))
                elif self.user_choice == "S":
                    models_to_train.append(Regressor.get_catboost_regressor_model(self.task_type))
                    models_to_train.append(Regressor.get_light_gbm_regressor(self.task_type))
                    models_to_train.append(Regressor.get_ridge(self.task_type))
            
            elif distortion_level == "Low":
                if self.user_choice == "P":
                    models_to_train.append(Regressor.get_linear_regression(self.task_type))
                    models_to_train.append(Regressor.get_ridge(self.task_type))
                    models_to_train.append(Regressor.get_lasso(self.task_type)) 
                    models_to_train.append(Regressor.get_sgd_regressor_model(self.task_type))
                elif self.user_choice == "S":
                    models_to_train.append(Regressor.get_elastic_net(self.task_type))
                    models_to_train.append(Regressor.get_light_gbm_regressor(self.task_type))
                    models_to_train.append(Regressor.get_xgb_regressor(self.task_type))
        
        elif self.task_type == "classification":
            distortion_level = self.model_rec._assess_data_distortion()
            
            if distortion_level == "High":
                if self.user_choice == "P":
                    # 2. task pass kiya aur list mein append kiya taaki objects save rahein
                    models_to_train.append(classifiers.get_xgb_model(self.num_classes))
                    models_to_train.append(classifiers.get_lgbm_model(self.num_classes))
                    models_to_train.append(classifiers.get_catboost_classifier_model()) 
                    models_to_train.append(classifiers.get_rf_model())
                elif self.user_choice == "S":
                    models_to_train.append(classifiers.get_logistic_model())
                    models_to_train.append(classifiers.get_ridge_classifier(self.num_classes))
            
            elif distortion_level == "Medium":
                if self.user_choice == "P":
                    models_to_train.append(classifiers.get_logistic_model())
                    models_to_train.append(classifiers.get_sgd_classifier_model())
                    models_to_train.append(classifiers.get_ridge_classifier(self.num_classes))
                    models_to_train.append(classifiers.get_catboost_classifier_model())
                elif self.user_choice == "S":
                    models_to_train.append(classifiers.get_lgbm_model(self.num_classes))
                    models_to_train.append(classifiers.get_xgb_model(self.num_classes))
            
            elif distortion_level == "Low":
                if self.user_choice == "P":
                    models_to_train.append(classifiers.get_logistic_model())
                    models_to_train.append(classifiers.get_sgd_classifier_model())
                    models_to_train.append(classifiers.get_ridge_classifier(self.num_classes)) 
                    models_to_train.append(classifiers.get_lasso_classifier(self.num_classes))
                elif self.user_choice == "S":
                    models_to_train.append(classifiers.get_lgbm_model(self.num_classes))
                    models_to_train.append(classifiers.get_xgb_model(self.num_classes))
                    models_to_train.append(classifiers.get_catboost_classifier_model())
        # Return zaroori ba taaki models ko run_models ke bahar actually GridSearchCV pe bhej sako
        return models_to_train