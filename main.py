
def run_pipeline(uploaded_file, target, task, imputation_choice,catx_impute,danger_choicex):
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
    catx_insights = brain.analyze_categorical_columns()
    danger_insigtsx = brain.analyze_dangerous_columns()
    # model_performances = 

    preprocessor = Preprocessor(
        brain.X_train,
        brain.y_train,
        analyzer_insights,
        target,
        impute=imputation_choice,
        cat_impute = catx_impute,
        cat_insights = catx_insights,
        danger_insights = danger_insigtsx,
        danger_choice = danger_choicex
    )

    X_train_processed = preprocessor.fit_transform(analyzer_insights)

    X_test_processed = preprocessor.transform(
        brain.X_test
    )

    preprocessor_insights = preprocessor.preprocessor_Insights()
    

    model_rec = ModelRecommender(
        task_type=task,
        total_features=len(df.columns),
        num_features=len(brain.X_train.select_dtypes(include = 'number').columns),
        data_insights=analyzer_insights
    )

    model_recommendations = model_rec.recommend_models()

    logger = ExperimentLogs()

    logger.log_dataset_insights(
        analyzer_insights,
        preprocessor_insights,
        model_recommendations,
        # model_performances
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

        "num_features" : len(brain.X_train.select_dtypes(include = 'number').columns)
    }
