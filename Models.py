from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet,SGDClassifier,SGDRegressor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from Basemodel import BaseModel
from catboost import CatBoostClassifier, CatBoostRegressor

# =========================
# Classification Models
# =========================
class classifiers:
    def get_logistic_model():
        pipeline = Pipeline([
            ('scaler',StandardScaler()),
            ('model',LogisticRegression(max_iter=2000,random_state=42))
        ])

        param_grid = {
            'model__C' : [0.01, 0.1, 1],
            'model__penalty' : ['l1', 'l2'],
            'model__solver' : ['saga']
        }

        return BaseModel("Logistic Regression", pipeline,param_grid,'classification')
    
    def get_sgd_classifier_model():
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', SGDClassifier(max_iter=2000, random_state=42))
        ])

        # Updated param_grid for SGD specific hyperparameters
        param_grid = {
            'model__loss': ['log_loss', 'hinge'], # log_loss = Logistic Regression, hinge = Linear SVM
            'model__alpha': [0.0001, 0.001, 0.01], # Regularization strength
            'model__penalty': ['l1', 'l2', 'elasticnet']
        }

        return BaseModel("Stochastic Gradient Descent Classifier", pipeline, param_grid, 'classification')
    
    def get_catboost_classifier_model():
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', CatBoostClassifier(silent=True, random_seed=42))
        ])

        param_grid = {
            'depth': [4, 6, 10],
            'learning_rate': [0.01, 0.05, 0.1],
            'iterations': [500, 1000]
        }

        return BaseModel("CatBoost Classifier", pipeline, param_grid, 'classification')
    
    def get_rf_model():
        model = RandomForestClassifier(random_state=42)

        param_grid = {
            'n_estimators': [100, 200,300],
            'max_depth': [None, 10,15],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }

        return BaseModel("Random Forest", model, param_grid, 'classification')

    def get_xgb_model(num_classes):
        if num_classes == 2:
         model = XGBClassifier(
                objective = 'binary:logistic',
                eval_metric = 'logloss',
                random_state = 42
         )
        else:
            model = XGBClassifier(
                objective = 'multi:softmax',
                num_class = num_classes,
                eval_metric = 'logloss',
                random_state = 42
            )

        param_grid = {
            'n_estimators': [100, 200,300],
            'max_depth': [3, 6, 15],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 1.0]
        }

        return BaseModel("XGBoost", model, param_grid, 'classification',num_classes)


    def get_lgbm_model(num_classes):
        if num_classes == 2:
         model = LGBMClassifier(
                objective = 'binary',
                eval_metric = 'logloss',
                random_state = 42
            )
        else:
            model = LGBMClassifier(
                objective = 'multiclass',
                num_class = num_classes,
                eval_metric = 'logloss',
                random_state = 42
            )

        param_grid = {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'num_leaves': [31, 50],
            'max_depth': [-1, 10, 20]
        }

        return BaseModel("LightGBM", model, param_grid, 'classification',num_classes)
    
    def get_ridge_classifier(num_classes):
        """Ridge Classifier (L2 Penalty)"""
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', RidgeClassifier(random_state=42))
        ])

        param_grid = {
            'model__alpha': [0.01, 0.1, 1.0, 10.0, 100.0]
        }

        return BaseModel("Ridge Classifier", pipeline, param_grid, 'classification', num_classes)

    def get_lasso_classifier(num_classes):
        """
        Lasso Classifier (L1 Penalty)
        Note: Scikit-Learn mein LassoClassifier nahi hota. Hum LogisticRegression 
        ko L1 penalty aur 'saga' solver ke saath use karte hain.
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(penalty='l1', solver='saga', max_iter=2000, random_state=42))
        ])

        param_grid = {
            # Note: LogisticRegression mein Alpha nahi, 'C' hota ba. (C = 1/alpha)
            'model__C': [0.01, 0.1, 1, 10] 
        }

        return BaseModel("Lasso Classifier", pipeline, param_grid, 'classification', num_classes)

    def get_elastic_net_classifier(num_classes):
        """
        Elastic Net Classifier (L1 + L2 Penalty)
        Isme l1_ratio define karna zaroori hola.
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(penalty='elasticnet', solver='saga', max_iter=2000, random_state=42))
        ])

        param_grid = {
            'model__C': [0.01, 0.1, 1, 10],
            'model__l1_ratio': [0.2, 0.5, 0.8] # Ee control karega ki kitna Lasso ba aur kitna Ridge
        }

        return BaseModel("Elastic Net Classifier", pipeline, param_grid, 'classification', num_classes)





# ==========================
# Regression Models
# ==========================
class Regressor:
    
    def get_linear_regression(task):
        pipeline = Pipeline([
         ('scaler',StandardScaler()),
         ('poly',PolynomialFeatures(include_bias= False)),
         ('model',LinearRegression())
        ])
    
        param_grid = {
            "poly__degree" : [1, 2, 3],
        
        }

        return BaseModel("Linear Regression",pipeline,param_grid,task)

    def get_ridge(task):
    
        pipeline = Pipeline([
            ('scaler',StandardScaler()),
            ('poly',PolynomialFeatures(include_bias= False)),
            ('model',Ridge())
        ])
    
        param_grid = {
         "poly__degree" : [1, 2, 3],
         "model__alpha" : [0.0001, 0.001, 0.01, 0.1, 1, 10]
        }

        return BaseModel("Ridge Regression",pipeline,param_grid,task)

    def get_lasso(task):
    
        pipeline = Pipeline([
            ('scaler',StandardScaler()),
            ('poly',PolynomialFeatures(include_bias= False)),
            ('model',Lasso())
        ])
    
        param_grid = {
            "poly__degree" : [1, 2, 3],
            "model__alpha" : [0.0001, 0.001, 0.01, 0.1, 1, 10]
        }

        return BaseModel("Lasso Regression",pipeline,param_grid,task)

    def get_elastic_net(task):
    
        pipeline = Pipeline([
            ('scaler',StandardScaler()),
            ('poly',PolynomialFeatures(include_bias= False)),
            ('model',ElasticNet())
        ])
    
        param_grid = {
            "poly__degree" : [1, 2],
            "model__alpha" : [0.01, 0.1, 1, 10],
            "model__l1_ratio" : [0.2, 0.5, 0.8]
        }

        return BaseModel("Elastic Net",pipeline,param_grid,task)
    
    def get_sgd_regressor_model(task):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', SGDRegressor(max_iter=2000, random_state=42))
        ])

        param_grid = {
            'model__loss': ['squared_error', 'huber', 'epsilon_insensitive'],
            'model__alpha': [0.0001, 0.001, 0.01],
            'model__penalty': ['l1', 'l2', 'elasticnet']
        }

        return BaseModel("Stochastic Gradient Descent Regressor", pipeline, param_grid, 'regression')
    
    def get_catboost_regressor_model(task):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', CatBoostRegressor(silent=True, random_seed=42))
        ])

        param_grid = {
            'model__depth': [4, 6, 10],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__iterations': [500, 1000]
        }

        return BaseModel("CatBoost Regressor", pipeline, param_grid, 'regression')

    def get_xgb_regressor(task):
    
        model = XGBRegressor(random_state = 42)

        param_grid = {
            'n_estimators': [100,200],
            'max_depth': [3,6],
            'learning_rate' : [0.01, 0.1]
        }

        return BaseModel("XGBoost Regressor",model,param_grid,task)

    def get_light_gbm_regressor(task):

        model = LGBMRegressor(random_state=42)

        param_grid = {
            'n_estimators' : [100, 200],
            'learning_rate' : [0.01, 0.1],
            'num_leaves' : [31, 50]
        }

        return BaseModel("LightGBM Regressor",model,param_grid,task)

    def get_random_forest_regressor(task):
        model = RandomForestRegressor(random_state= 42)

        param_grid = {
            'n_estimators': [100, 200],
            'max_depth' : [10, 20],
            'min_samples_split' : [2,5],
            'min_samples_leaf' : [1,2],
            'max_features' : ['sqrt','log2']
        }

        return BaseModel("Random Forest Regressor",model,param_grid,task)


# ==========================
# Outlier detection function
# ==========================

def detect_outliers_iqr(col):
    Q1 = col.quantile(0.25)
    Q3 = col.quantile(0.75)
    
    IQR = Q3 - Q1

    lower = Q1 - 1.5*IQR
    upper = Q3 + 1.5*IQR

    outliers = col[(col < lower) | (col > upper)]

    return len(outliers)/len(col.dropna())
