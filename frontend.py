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
page_title="SaarthiAI",
page_icon="🦚",
layout="wide"
)

# =========================================================
# CUSTOM CSS - NEXUS AI MODERN UI
# =========================================================

st.markdown("""
<style>

/* ================================
MAIN APP
================================ */

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a 0%,
        #111827 50%,
        #020617 100%
    );
    color: white;
}

/* ================================
GLOBAL TEXT
================================ */

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ================================
HEADINGS
================================ */

h1 {
    font-size: 3rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #e2e8f0 !important;
}

/* ================================
CARDS
================================ */

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

[data-testid="stVerticalBlock"] > div {
    border-radius: 20px;
}

/* ================================
SECTION CONTAINERS
================================ */

.nexus-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(18px);
    padding: 24px;
    border-radius: 24px;
    margin-bottom: 25px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}

/* ================================
BUTTONS
================================ */

.stButton > button {
    width: 100%;
    border-radius: 14px;
    height: 3.2rem;
    border: none;
    background: linear-gradient(
        90deg,
        #06b6d4,
        #3b82f6
    );
    color: white;
    font-weight: 700;
    font-size: 16px;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0px 10px 25px rgba(59,130,246,0.45);
}

/* ================================
INPUTS
================================ */

.stSelectbox div[data-baseweb="select"] {
    background-color: rgba(255,255,255,0.06);
    border-radius: 12px;
}

.stMultiSelect div[data-baseweb="select"] {
    background-color: rgba(255,255,255,0.06);
    border-radius: 12px;
}

.stNumberInput input {
    background-color: rgba(255,255,255,0.06);
    border-radius: 10px;
    color: white;
}

/* ================================
FILE UPLOADER
================================ */

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04);
    border-radius: 20px;
    padding: 20px;
    border: 1px dashed rgba(255,255,255,0.15);
}

/* ================================
DATAFRAME
================================ */

[data-testid="stDataFrame"] {
    border-radius: 18px;
    overflow: hidden;
}

/* ================================
SUCCESS / ALERTS
================================ */

.stSuccess {
    border-radius: 12px;
}

.stAlert {
    border-radius: 12px;
}

/* ================================
SIDEBAR
================================ */

section[data-testid="stSidebar"] {
    background: #020617;
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* ================================
SCROLLBAR
================================ */

::-webkit-scrollbar {
    width: 10px;
}

::-webkit-scrollbar-track {
    background: #111827;
}

::-webkit-scrollbar-thumb {
    background: #334155;
    border-radius: 20px;
}

/* ================================
METRIC STYLE
================================ */

.metric-card {
    background: rgba(255,255,255,0.05);
    border-radius: 20px;
    padding: 18px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.08);
}

.metric-title {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 
# HEADER
# 
# =========================================================

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="nexus-card">

<h1>🦚 Saarthi AI</h1>

<h3>
AI Assisted Intelligent Machine Learning Pipeline
</h3>

<p style="
color:#94a3b8;
font-size:18px;
margin-top:10px;
">
Automated preprocessing • Intelligent model recommendation • AI reasoning engine
</p>

</div>
""", unsafe_allow_html=True)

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

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Rows</div>
            <div class="metric-value">{df.shape[0]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Columns</div>
            <div class="metric-value">{df.shape[1]}</div>
        </div>
        """, unsafe_allow_html=True)

    
    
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

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Task Type</div>
            <div class="metric-value">{task.upper()}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")

# ============================================
# STAGE 1 — ANALYZE BUTTON
# ============================================
    analyze_btn = st.button("🔍 Run Analyzer")

    if analyze_btn:
        analyzer = DataAnalyzer(df, target_column=target, task_type=task)
        missing_info = analyzer.analyze_numeric_columns()
        cat_info = analyzer.analyze_categorical_columns()
        dangerous_cols = analyzer.analyze_dangerous_columns()

        # Store EVERYTHING needed later in session_state
        st.session_state["analyzer_ran"] = True
        st.session_state["missing_info"] = missing_info
        st.session_state["cat_info"] = cat_info
        st.session_state["dangerous_cols"] = dangerous_cols
        st.session_state["numeric_cols"] = analyzer.num_cols
        st.session_state["categorical_cols"] = analyzer.cat_cols


    if st.session_state.get("analyzer_ran", False):

        st.markdown("## 📈 Analyzer Insights")
        st.write(st.session_state["missing_info"])  # or st.json(...)

    



    # =====================================================

    # PREPROCESSING CONFIGURATION

    # =====================================================

        st.markdown('<div class = nexus-card',unsafe_allow_html=True)
        st.markdown("## 🛠️ Machine Learning Engine")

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


        st.markdown('</div>',unsafe_allow_html=True)


        # =====================================================
        # RUN PIPELINE BUTTON
        # =====================================================



        dangerous_cols = analyzer.analyze_dangerous_columns()
        drop_cols = st.multiselect("Select Columns to Drop (Highly_Cardinal) ", list(dangerous_cols))
        danger_config = "keep"
        # df = df.drop(columns = drop_cols)



        run_pipeline_btn = st.button("🚀 Run Saarthi AI Pipeline")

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


                if len(drop_cols) > 0:
                    danger_config = "drop"

                results = run_pipeline(
                    uploaded_file=uploaded_file,
                    target=target,
                    task=task,
                    imputation_choice = imputation_config,
                    catx_impute = cat_impute_config,
                    danger_choicex = danger_config,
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
        st.markdown('<div class = nexus-card',unsafe_allow_html=True)
        if st.session_state.get("pipeline_ran", False):
        
            results = st.session_state["results"]

            st.success("✅ Pipeline Executed Successfully!")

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
            st.markdown('</div>',unsafe_allow_html=True)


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
                # st.write(X_train_processed.dtypes)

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
                        # progress_bar = st.progress(0)
                        status = st.empty()

                        total_models = len(models_to_train)


                        status.info(f"Training {model.name}...")
                        # progress_bar.progress((1)/total_models)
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

                    st.session_state["model_performance"] = leaderboard
                    from logs import ExperimentLogs

                    logger = ExperimentLogs()
                    logger.log_model_insights(leaderboard)
                    logger.save_logs()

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

                # st.markdown('<div class = nexus-card',unsafe_allow_html=True)
                st.markdown("## 🏆 Final Leaderboard")

                st.dataframe(
                    leaderboard_df,
                    use_container_width=True
                )

            st.markdown("---")
            # st.markdown('</div>',unsafe_allow_html=True)


            # =================================================
            # AI REASONING ENGINE
            # =================================================
            st.markdown('<div class = nexus-card',unsafe_allow_html=True)
            st.markdown("## 🧠 Gen AI Reasoning Engine")

            st.write(results["ai_response"])
            st.markdown('</div>',unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

    with st.sidebar:

        st.markdown("""
        # 🦚 Saarthi AI

        ### RAG Assisted Intelligent Machine Learning Pipeline    

        ---

        ## ⚡ Features

        ✅ Smart preprocessing  
        ✅ Missing value handling  
        ✅ Intelligent encoding  
        ✅ Model recommendation layer  
        ✅ Automated training  
        ✅ Leaderboard generation  
        ✅ AI reasoning engine

        ---

        ## 🚀 Workflow

        1. Upload Dataset  
        2. Select Target  
        3. Configure Preprocessing  
        4. Run Pipeline  
        5. Train Models  
        6. Analyze Results

        ---

        ### Built with ❤️ using
        Streamlit + Scikit-Learn
        """)
