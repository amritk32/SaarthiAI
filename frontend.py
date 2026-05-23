import streamlit as st
import pandas as pd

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
    # RUN PIPELINE BUTTON
    # =====================================================
    
    run_pipeline_btn = st.button("🚀 Run NexusAI Pipeline")
    
    if run_pipeline_btn:
    
        with st.spinner("Running Intelligent Pipeline..."):
        
            # IMPORTANT
            # Reset file pointer before reading again
            uploaded_file.seek(0)
    
            results = run_pipeline(
                uploaded_file=uploaded_file,
                target=target,
                task=task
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
        # MODEL GROUP SELECTION
        # =================================================
    
        model_choice = st.selectbox(
            "Choose Model Group",
            ["Primary", "Secondary"]
        )
    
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
                            average = "weighted"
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
                    ascending=True
                )

            else:
            
                leaderboard_df = leaderboard_df.sort_values(
                    by="F1_Score",
                    ascending=False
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