from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, f1_score, accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

class Train:
    def __init__(self, name, model, param_grid,task,num_classes=None):
        self.name = name
        self.num_classes = num_classes
        self.task = task
        self.model_performance = {}

        self.model = model
        self.param_grid = param_grid

    def train(self, X_train, y_train):
        if self.task == 'classification':
            scoring = 'f1_weighted'
        else:
            scoring = 'neg_mean_squared_error'
        self.grid = GridSearchCV(
            self.model,
            self.param_grid,
            # n_iter = 10,
            cv=4,
            scoring=scoring,
            n_jobs=-1,
            verbose=2
        )
        

        self.grid.fit(X_train, y_train)
        self.best_model = self.grid.best_estimator_

    def evaluate(self, X_test, y_test):
        self.y_pred = self.best_model.predict(X_test)
        print(f"\n====={self.name}=====\n")

        if self.task == 'classification':

            if self.num_classes == 2:
                self.avg = 'binary'
                self.accuracy = accuracy_score(y_test,self.y_pred)
                self.f1 = f1_score(y_test,self.y_pred,average=self.avg)

            else:
                self.avg = 'weighted'
                self.accuracy = accuracy_score(y_test,self.y_pred)
                self.f1 = f1_score(y_test,self.y_pred,average=self.avg)
            print("\n📊Evaluation Metrics\n")
            print("\nAccuracy: \n",accuracy_score(y_test,self.y_pred))
            print("\nF1 Score: \n",f1_score(y_test,self.y_pred, average=self.avg))
            print("\nConfusion Matrix: \n",confusion_matrix(y_test,self.y_pred))
            print("\nClassification Report: \n",classification_report(y_test,self.y_pred))

            self.model_performance = {
                "task" : "classification",
                "model" : self.name,
                "F1_Score" : self.f1
            }

            return self.model_performance
        
        else:
            self.mse = mean_squared_error(y_test,self.y_pred)
            self.mae = mean_absolute_error(y_test,self.y_pred)
            self.r2 = r2_score(y_test,self.y_pred)

            print("\n📊Evaluation Metrics\n")
            print("\nMean Squared Error: \n",self.mse)
            print("\nMean Absolute Error: \n",self.mae)
            print("\nR2 Score: \n",self.r2)

            self.model_performance = {
                "task" : "regression",
                "model" : self.name,
                "R2_Score" : self.r2
            }

            return self.model_performance
        
    def fit(self,X_train,y_train):
        self.train(X_train,y_train)

        return self
    
    def predict(self,X_test):
        return self.best_model.predict(X_test)

    def plot(self, y_test):
        plt.figure(figsize=(10, 4))
        plt.plot(y_test[:100], label='Actual', marker='o')
        plt.plot(self.y_pred[:100], label='Predicted', marker='x')
        plt.title(f"{self.name} - Actual vs Predicted")
        plt.legend()
        plt.show()

