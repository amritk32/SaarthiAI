
def run_pipeline(uploaded_file, target, task, imputation_choice):
    import pandas as pd
    from logs import ExperimentLogs
    from Analyzer import DataAnalyzer, ModelRecommender
    from Preprocessor import Preprocessor
    
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file)

    brain = DataAnalyzer(
        df,
        target,
        task_type=task
    )

    analyzer_insights = brain.analyze_numeric_columns()

    preprocessor = Preprocessor(
        brain.X_train,
        brain.y_train,
        analyzer_insights,
        target,
        impute=imputation_choice
    )

    X_train_processed = preprocessor.fit_transform(analyzer_insights)

    X_test_processed = preprocessor.transform(
        brain.X_test
    )

    preprocessor_insights = preprocessor.preprocessor_Insights()

    model_rec = ModelRecommender(
        task_type=task,
        total_features=len(df.columns),
        num_features=len(brain.num_cols),
        data_insights=analyzer_insights
    )

    model_recommendations = model_rec.recommend_models()

    logger = ExperimentLogs()

    logger.log_dataset_insights(
        analyzer_insights,
        preprocessor_insights,
        model_recommendations
    )



    logger.save_logs()

    from AI_Pipeline import response

    return {
        "analyzer": analyzer_insights,
        "preprocessor": preprocessor_insights,
        "models": model_recommendations,
        "ai_response": response,
        "X_train_processed" : X_train_processed,
        "X_test_processed" : X_test_processed,

        "y_train" : brain.y_train,
        "y_test" : brain.y_test,

        "num_features" : len(brain.num_cols)
    }
