import streamlit as st
import pandas as pd
import numpy as np
from main import run_pipeline
from Analyzer import DataAnalyzer
from ModelRunner import RunModels
from sklearn.metrics import mean_squared_error,accuracy_score,f1_score,r2_score

# =========================================================
# 
# PAGE CONFIG
# 
# =========================================================

st.set_page_config(
page_title="NexusAI",
page_icon="🧠",
layout="wide"
)

# =========================================================
# 
# HEADER
# 
# =========================================================

st.title("🧠 NexusAI")
st.subheader("AI Assisted Intelligent Machine Learning Pipeline")

st.markdown("---")

# =========================================================
# 
# FILE UPLOAD
# 
# =========================================================

uploaded_file = st.file_uploader(
"Upload Your Dataset (CSV)",
type=["csv"]
)

# =========================================================
# 
# MAIN APP
# 
# =========================================================

if uploaded_file is not None:

# -------------------------------
# READ DATASET
# -------------------------------

    df = pd.read_csv(uploaded_file)
    
    st.success("✅ Dataset Uploaded Successfully!")
    
    # -------------------------------
    # DATA PREVIEW
    # -------------------------------
    
    st.markdown("## 📊 Dataset Preview")
    
    st.dataframe(df.head())
    
    st.markdown("---")
    
    # -------------------------------
    # TARGET COLUMN
    # -------------------------------
    
    target = st.selectbox(
        "🎯 Select Target Column",
        df.columns
    )
    
    # -------------------------------
    # TASK TYPE
    # -------------------------------
    
    task = st.selectbox(
        "🧠 Select Machine Learning Task",
        ["regression", "classification"]
    )
    
    st.markdown("---")

    # =====================================================

# PREPROCESSING CONFIGURATION

# =====================================================

    st.markdown("## 🛠️ Preprocessor Engine")
    
    analyzer = DataAnalyzer(df,target_column=target,task_type=task)
    
    missing_info = analyzer.analyze_numeric_columns()
    cat_info = analyzer.analyze_categorical_columns()
    
    imputation_config = {}
    cat_impute_config = {}
    
    numeric_cols = analyzer.num_cols
    categorical_cols = analyzer.cat_cols

    for col in numeric_cols:

        if col not in missing_info:
            continue
    
        missing_pct = missing_info[col]["Missing_Values_Pct"]

        if missing_pct == 0:
            continue

        if missing_pct > 0:
        
            st.markdown(f"### 📌 Column: {col}")
            st.write(f"Missing Values: {round(missing_pct,2)}%")

            if missing_pct > 80:
                strategy = st.selectbox(
                    f"Select Strategy for {col}",[
                    'drop'
                ])
            

            strategy = st.selectbox(
                f"Select Strategy for {col}",
                [
                    "mean",
                    "median",
                    "constant",
                    "groupby_mean",
                    "groupby_median",
                    "drop"
                ],
                key=f"{col}_strategy"
            )

            config = {
                "strategy": strategy
            }

            # ===========================
            # CONSTANT VALUE
            # ===========================

            if strategy == "constant":
            
                constant_value = st.number_input(
                    f"Enter Constant Value for {col}",
                    key=f"{col}_constant"
                )

                config["value"] = constant_value

            # ===========================
            # GROUPBY COLUMN
            # ===========================

            elif strategy in ["groupby_mean", "groupby_median"]:
            
                group_col = st.selectbox(
                    f"Select Group Column for {col}",
                    [c for c in df.columns if c != col and c != target],
                    key=f"{col}_groupby"
                )

                config["group_col"] = group_col

            imputation_config[col] = config
    
    for col in categorical_cols:
        if col not in cat_info:
            continue

        missing_vals = cat_info[col]["Missing_Pct"]
        if missing_vals == 0:
            continue

        if missing_vals > 0:
            st.markdown(f"### 📌 Column: {col}")
            st.write(f"Missing Values: {round(missing_vals,2)}%")

            strategy = st.selectbox(
                f"Select Strategy for {col}",
                [
                    "most_frequent",
                    "drop"
                ],
                key=f"{col}_cat_strategy"
            )

            config = {
                "strategy": strategy
            }
            cat_impute_config[col] = config

    
    # =====================================================
    # RUN PIPELINE BUTTON
    # =====================================================

    
    
    run_pipeline_btn = st.button("🚀 Run NexusAI Pipeline")
    
    if run_pipeline_btn:
    
        with st.spinner("Running Intelligent Pipeline..."):
        
            # IMPORTANT
            # Reset file pointer before reading again
            uploaded_file.seek(0)

            for col,cfg in imputation_config.items():
                if cfg["strategy"] == "":
                    st.error(
                        f"Please select preprocessing strategy for column: {col}"
                    )

                    st.stop()
    
            results = run_pipeline(
                uploaded_file=uploaded_file,
                target=target,
                task=task,
                imputation_choice = imputation_config,
                catx_impute = cat_impute_config
            )
    
            # STORE RESULTS IN SESSION STATE
            st.session_state["results"] = results
            st.session_state["X_train_processed"] = results["X_train_processed"]
            st.session_state["X_test_processed"] = results["X_test_processed"]
            st.session_state["y_train"] = results["y_train"]
            st.session_state["y_test"] = results["y_test"]
            st.session_state["num_features"] = results["num_features"]
            st.session_state["pipeline_ran"] = True
    
    # =====================================================
    # SHOW RESULTS AFTER PIPELINE RUNS
    # =====================================================
    
    if st.session_state.get("pipeline_ran", False):
    
        results = st.session_state["results"]
    
        st.success("✅ Pipeline Executed Successfully!")
    
        st.markdown("---")
    
        # =================================================
        # ANALYZER INSIGHTS
        # =================================================
    
        st.markdown("## 📈 Analyzer Insights")
    
        st.json(results["analyzer"])
    
        st.markdown("---")
    
        # =================================================
        # PREPROCESSOR INSIGHTS
        # =================================================
    
        st.markdown("## 🛠️ Preprocessor Insights")
    
        st.json(results["preprocessor"])
    
        st.markdown("---")
    
        # =================================================
        # MODEL RECOMMENDATIONS
        # =================================================
    
        st.markdown("## 🤖 Model Recommendations")
    
        st.json(results["models"])
    
        st.markdown("---")
    

    
        # =================================================
        # TRAIN MODELS BUTTON
        # =================================================

        
        st.markdown("## 🚀 Train Recommended Models")

        model_choice = st.selectbox(
        "Choose Model Group",
        ["P", "S"]
        )

        if st.button("🔥 Start Model Training"):
        
            X_train_processed = st.session_state["X_train_processed"]
            X_test_processed = st.session_state["X_test_processed"]

            y_train = st.session_state["y_train"]
            y_test = st.session_state["y_test"]

            num_features = st.session_state["num_features"]

            # =========================================
            # MODEL RUNNER
            # =========================================
            st.write(X_train_processed.dtypes)

            runner = RunModels(
                dataframe=df,
                target=target,
                task=task,
                num_features=num_features,
                data_insights=results["analyzer"],
                choice=model_choice,
                num_classes=len(df[target].unique())
                if task == "classification"
                else None
            )

            models_to_train = runner.run_models()

            # =========================================
            # TRAINING LOOP
            # =========================================

            from sklearn.metrics import (
                mean_squared_error,
                accuracy_score
            )

            leaderboard = []

            with st.spinner("Training Models..."):

                trained_models = {}
            
                for model in models_to_train:
                
                    model_name = model.name
                    trained_models[model_name] = model
                    st.write(f"Training {model_name}...")

                    # TRAIN
                    model.fit(
                        X_train_processed,
                        y_train
                    )

                    # PREDICT
                    preds = model.predict(
                        X_test_processed
                    )

                    # REGRESSION
                    if task == "regression":
                    
                        score = r2_score(
                            y_test,
                            preds
                        ) 

                        metric_name = "R2_Score"

                    # CLASSIFICATION
                    else:
                    
                        score = f1_score(
                            y_test,
                            preds,
                            average = "binary" if runner.num_classes == 2 else "weighted"
                        )

                        metric_name = "F1_Score"

                    leaderboard.append({
                        "Model": model_name,
                        metric_name: round(score, 4)
                    })

            # =========================================
            # FINAL REPORT
            # =========================================

            leaderboard_df = pd.DataFrame(
                leaderboard
            )

            if task == "regression":
            
                leaderboard_df = leaderboard_df.sort_values(
                    by="R2_Score",
                    ascending=False
                )

            else:
            
                leaderboard_df = leaderboard_df.sort_values(
                    by="F1_Score",
                    ascending=False,
                    
                )

            st.success("✅ Training Completed!")

            st.markdown("## 🏆 Final Leaderboard")

            st.dataframe(
                leaderboard_df,
                use_container_width=True
            )
    
        st.markdown("---")
    
        # =================================================
        # AI REASONING ENGINE
        # =================================================
    
        st.markdown("## 🧠 NexusAI Reasoning Engine")
    
        st.write(results["ai_response"])