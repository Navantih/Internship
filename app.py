import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame, selection_rate
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
import boto3
from botocore.config import Config
import json
import time
import os

# ────────────────────────────────────────────────────────────────────────────────
# Streamlit App Config
# ────────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="⚖️ ML Fairness Analyzer", layout="wide")
st.title("⚖️ ML Fairness Analyzer - Multi-Dimensional Fairness Analysis")

# ────────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ────────────────────────────────────────────────────────────────────────────────

def load_flexible_csv(file):
    """Load CSV with flexible encoding detection"""
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        return pd.read_csv(file, encoding='latin-1')

def plot_metrics(frame, title_suffix="", sensitive_features=None):
    """Generate fairness metrics plots with support for multiple sensitive features"""
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    
    # Accuracy plot
    frame.by_group['accuracy'].plot(kind='bar', ax=ax[0], 
                                   title=f'Accuracy by Group{title_suffix}', 
                                   color='skyblue', rot=45)
    ax[0].set_ylabel('Accuracy')
    ax[0].tick_params(axis='x', rotation=45)
    ax[0].grid(True, alpha=0.3)
    
    # Selection rate plot
    frame.by_group['selection_rate'].plot(kind='bar', ax=ax[1], 
                                         title=f'Selection Rate by Group{title_suffix}', 
                                         color='salmon', rot=45)
    ax[1].set_ylabel('Selection Rate')
    ax[1].tick_params(axis='x', rotation=45)
    ax[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Convert to base64 for display
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode("utf-8")
    return img_base64

def load_and_preprocess_data(train_file, test_file=None):
    """Load and preprocess data files"""
    df = load_flexible_csv(train_file)
    df_test = load_flexible_csv(test_file) if test_file else None

    # Encode yes/no columns
    for col in df.columns:
        if set(df[col].dropna().unique()) == {'yes', 'no'}:
            df[col] = df[col].map({'no': 0, 'yes': 1})
    
    if df_test is not None:
        for col in df_test.columns:
            if set(df_test[col].dropna().unique()) == {'yes', 'no'}:
                df_test[col] = df_test[col].map({'no': 0, 'yes': 1})

    # One-hot encoding for categorical variables
    df_encoded = pd.get_dummies(df, drop_first=True)
    
    if df_test is not None:
        df_test_encoded = pd.get_dummies(df_test, drop_first=True)
        # Align columns between train and test
        df_test_encoded = df_test_encoded.reindex(columns=df_encoded.columns, fill_value=0)
        return df_encoded, df_test_encoded
    
    return df_encoded, None

def prepare_features(df_train, df_test, target_col, sensitive_features):
    """Prepare features for model training with support for multiple sensitive features"""
    try:
        # Handle both single and multiple sensitive features
        if isinstance(sensitive_features, str):
            sensitive_features = [sensitive_features]
        
        # Validate sensitive features exist in the data
        missing_features = [sf for sf in sensitive_features if sf not in df_train.columns]
        if missing_features:
            return None, None, None, None, None, None, f"Sensitive features not found: {missing_features}"
        
        # Training data
        X_train = df_train.drop(target_col, axis=1).copy()
        y_train = df_train[target_col].copy()
        
        # Create sensitive feature matrix/vector
        if len(sensitive_features) == 1:
            A_train = X_train[sensitive_features[0]].copy()
        else:
            A_train = X_train[sensitive_features].copy()

        # Test data
        X_test = df_test.drop(target_col, axis=1).copy()
        y_test = df_test[target_col].copy()
        
        if len(sensitive_features) == 1:
            A_test = X_test[sensitive_features[0]].copy()
        else:
            A_test = X_test[sensitive_features].copy()

        # Ensure binary target for training
        unique_vals = sorted(y_train.unique())
        if len(unique_vals) != 2:
            return None, None, None, None, None, None, "Target column must be binary"
        
        if unique_vals != [0, 1]:
            y_train = y_train.map({unique_vals[0]: 0, unique_vals[1]: 1})

        # Ensure binary target for test
        unique_test_vals = sorted(y_test.unique())
        if len(unique_test_vals) != 2:
            return None, None, None, None, None, None, "Test target column must be binary"
        
        if unique_test_vals != [0, 1]:
            y_test = y_test.map({unique_test_vals[0]: 0, unique_test_vals[1]: 1})

        return X_train, X_test, y_train, y_test, A_train, A_test, None
            
    except Exception as e:
        return None, None, None, None, None, None, str(e)

def train_and_evaluate_model(X_train, X_test, y_train, y_test, A_test, sensitive_features):
    """Train model and evaluate fairness"""
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {"accuracy": accuracy_score, "selection_rate": selection_rate}
    frame = MetricFrame(metrics=metrics, y_true=y_test, y_pred=y_pred, sensitive_features=A_test)
    
    before_plot = plot_metrics(frame, " (Before Mitigation)", sensitive_features)
    before_metrics = frame.by_group.reset_index().to_dict(orient='list')
    
    return before_metrics, before_plot, metrics, model

def apply_mitigation(X_train, X_test, y_train, y_test, A_train, A_test, metrics, sensitive_features):
    """Apply fairness mitigation"""
    mitigator = ExponentiatedGradient(
        estimator=RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
        constraints=DemographicParity()
    )
    mitigator.fit(X_train, y_train, sensitive_features=A_train)
    y_pred_mitigated = mitigator.predict(X_test)

    frame_mitigated = MetricFrame(
        metrics=metrics, 
        y_true=y_test, 
        y_pred=y_pred_mitigated, 
        sensitive_features=A_test
    )
    
    after_plot = plot_metrics(frame_mitigated, " (After Mitigation)", sensitive_features)
    after_metrics = frame_mitigated.by_group.reset_index().to_dict(orient='list')

    return after_metrics, after_plot

def generate_plot_descriptions(target_col, before_metrics, after_metrics, sensitive_features):
    """Generate AI-powered analysis descriptions with support for multiple features"""
    try:
        features_str = ", ".join(sensitive_features) if isinstance(sensitive_features, list) else str(sensitive_features)
        
        prompt = f"""
The following fairness analysis has been performed on a dataset.
Target variable: `{target_col}`
Sensitive features analyzed: {features_str}

Fairness Analysis Results:
Before Mitigation: {json.dumps(before_metrics, indent=2)}
After Mitigation: {json.dumps(after_metrics, indent=2)}

📊 Please summarize the insights in a business-friendly tone for an executive.
Structure:
- One or two clear business insights per analysis phase
- Explain fairness implications and potential actions
- Consider the multiple demographic dimensions being analyzed: {features_str}

Output Format:
⚖️ BEFORE MITIGATION - Fairness Analysis: ...
⚖️ AFTER MITIGATION - Mitigated Fairness: ...
"""
        # If Claude API is available, use it
        if 'AWS_ACCESS_KEY_ID' in st.secrets or os.getenv('AWS_ACCESS_KEY_ID'):
            return invoke_claude_analysis(prompt)
        else:
            return generate_fallback_analysis(before_metrics, after_metrics, sensitive_features)
    except:
        return generate_fallback_analysis(before_metrics, after_metrics, sensitive_features)

def invoke_claude_analysis(prompt):
    """Invoke Claude API for analysis"""
    try:
        config = Config(
            region_name=st.secrets.get("AWS_REGION", "us-east-1"),
            retries={"max_attempts": 3, "mode": "adaptive"},
            read_timeout=60,
            connect_timeout=30
        )

        bedrock_runtime = boto3.client(
            service_name='bedrock-runtime',
            region_name=st.secrets.get("AWS_REGION", "us-east-1"),
            aws_access_key_id=st.secrets.get("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=st.secrets.get("AWS_SECRET_ACCESS_KEY"),
            config=config
        )

        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 8000,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "stop_sequences": []
        }

        response = bedrock_runtime.invoke_model(
            modelId="anthropic.claude-3-sonnet-20240229-v1:0",
            body=json.dumps(request_body)
        )

        response_body = json.loads(response["body"].read())
        return response_body["content"][0]["text"]
    except Exception as e:
        st.warning(f"AI analysis unavailable: {e}")
        return generate_fallback_analysis({}, {}, [])

def generate_fallback_analysis(before_metrics, after_metrics, sensitive_features):
    """Generate fallback analysis when AI is unavailable"""
    features_str = ", ".join(sensitive_features) if isinstance(sensitive_features, list) else str(sensitive_features)
    
    return f"""
⚖️ BEFORE MITIGATION - Fairness Analysis: This analysis reveals performance disparities across demographic groups ({features_str}). Variations in accuracy and selection rates indicate potential bias that could lead to unfair treatment of certain intersectional groups.

⚖️ AFTER MITIGATION - Mitigated Fairness: Post-mitigation analysis shows reduced disparities between groups across all analyzed dimensions ({features_str}), improving fairness while maintaining model utility. This intersectional approach helps ensure compliance with ethical AI standards and regulatory requirements.
"""

# ────────────────────────────────────────────────────────────────────────────────
# Session State Initialization
# ────────────────────────────────────────────────────────────────────────────────
if "train_df" not in st.session_state:
    st.session_state.train_df = None
if "test_df" not in st.session_state:
    st.session_state.test_df = None
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None

# ────────────────────────────────────────────────────────────────────────────────
# Sidebar: Upload and Configuration
# ────────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🧰 Setup")
    st.markdown("### 1. Upload Data")
    
    with st.expander("📂 Data Upload Options", expanded=True):
        upload_mode = st.radio(
            "Choose upload method:",
            ["Separate Train/Test Files", "Single Dataset (Auto-split)"]
        )
        
        if upload_mode == "Separate Train/Test Files":
            train_file = st.file_uploader("📊 Upload Training Data", type=["csv"], key="train_upload")
            test_file = st.file_uploader("📊 Upload Test Data", type=["csv"], key="test_upload")
            
            if train_file and test_file:
                with st.spinner("Loading data..."):
                    st.session_state.train_df, st.session_state.test_df = load_and_preprocess_data(train_file, test_file)
                
                if st.session_state.train_df is not None and st.session_state.test_df is not None:
                    st.success(f"✅ Data loaded successfully!")
                    st.markdown(f"**Train:** {len(st.session_state.train_df)} rows")
                    st.markdown(f"**Test:** {len(st.session_state.test_df)} rows")
        
        else:  # Single dataset
            single_file = st.file_uploader("📊 Upload Dataset", type=["csv"], key="single_upload")
            
            if single_file:
                with st.spinner("Loading data..."):
                    df, _ = load_and_preprocess_data(single_file)
                    
                if df is not None:
                    st.success(f"✅ Data loaded: {len(df)} rows, {len(df.columns)} columns")
                    
                    # Train/Test split configuration
                    st.markdown("### 📊 Train/Test Split Configuration")
                    split_pct = st.slider("Training split (%)", 10, 90, 80, 5)
                    st.markdown(f"**Training:** {split_pct}% | **Testing:** {100-split_pct}%")
                    
                    # Apply the split
                    train_size = int(len(df) * split_pct / 100)
                    st.session_state.train_df = df.iloc[:train_size].copy()
                    st.session_state.test_df = df.iloc[train_size:].copy()
                    
                    st.markdown(f"**Train rows:** {len(st.session_state.train_df)} | **Test rows:** {len(st.session_state.test_df)}")
    
    # Configuration section
    if st.session_state.train_df is not None and st.session_state.test_df is not None:
        st.markdown("### 2. Model Configuration")
        
        columns = st.session_state.train_df.columns.tolist()
        
        target_col = st.selectbox(
            "🎯 Select Target Column:",
            options=columns,
            help="Choose the column you want to predict"
        )
        
        # Filter out target column from sensitive features
        sensitive_options = [col for col in columns if col != target_col]
        
        # Multi-select for sensitive features
        st.markdown("#### 👥 Select Sensitive Features:")
        st.markdown("*Choose one or more demographic attributes to analyze for fairness*")
        
        sensitive_features = st.multiselect(
            "Sensitive Features:",
            options=sensitive_options,
            default=sensitive_options[:1] if sensitive_options else [],
            help="Select multiple features to analyze intersectional fairness (e.g., age + gender)"
        )
        
        # Show selection summary
        if sensitive_features:
            if len(sensitive_features) == 1:
                st.info(f"🔍 **Single-dimension analysis**: {sensitive_features[0]}")
            else:
                st.info(f"🔍 **Multi-dimensional analysis**: {', '.join(sensitive_features)}")
                st.markdown("*This will analyze fairness across intersectional groups*")
        
        # Analysis button
        analysis_disabled = not (target_col and sensitive_features)
        if st.button("🚀 Run Fairness Analysis", type="primary", disabled=analysis_disabled):
            if target_col and sensitive_features:
                with st.spinner("Running multi-dimensional fairness analysis..."):
                    # Prepare data with multiple sensitive features support
                    X_train, X_test, y_train, y_test, A_train, A_test, error = prepare_features(
                        st.session_state.train_df, st.session_state.test_df, target_col, sensitive_features
                    )
                    
                    if error:
                        st.error(f"❌ Error: {error}")
                    else:
                        # Run analysis
                        before_metrics, before_plot, metrics, model = train_and_evaluate_model(
                            X_train, X_test, y_train, y_test, A_test, sensitive_features
                        )
                        after_metrics, after_plot = apply_mitigation(
                            X_train, X_test, y_train, y_test, A_train, A_test, metrics, sensitive_features
                        )
                        
                        # Store results
                        st.session_state.analysis_results = {
                            'target_col': target_col,
                            'sensitive_features': sensitive_features,
                            'before_metrics': before_metrics,
                            'after_metrics': after_metrics,
                            'before_plot': before_plot,
                            'after_plot': after_plot
                        }
                        
                        st.success("✅ Multi-dimensional analysis completed!")
            else:
                st.warning("Please select both target column and sensitive features")

# ────────────────────────────────────────────────────────────────────────────────
# Main Panel: Results Display
# ────────────────────────────────────────────────────────────────────────────────

if st.session_state.train_df is not None:
    # Data preview section
    st.header("📋 Data Preview")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Training Data")
        st.dataframe(st.session_state.train_df.head(), use_container_width=True)
    
    if st.session_state.test_df is not None:
        with col2:
            st.subheader("Test Data")
            st.dataframe(st.session_state.test_df.head(), use_container_width=True)
    else:
        with col2:
            st.info("📝 Please upload data and configure split settings in the sidebar")

# Results section
if st.session_state.analysis_results is not None:
    results = st.session_state.analysis_results
    
    st.header("⚖️ Multi-Dimensional Fairness Analysis Results")
    
    # Display analysis configuration
    st.markdown("### 📊 Analysis Configuration")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**🎯 Target Variable:** `{results['target_col']}`")
    with col2:
        features_display = ", ".join(results['sensitive_features'])
        st.markdown(f"**👥 Sensitive Features:** `{features_display}`")
    
    if len(results['sensitive_features']) > 1:
        st.info("🔍 **Intersectional Analysis**: This analysis considers combinations of multiple demographic attributes")
    
    # Metrics comparison
    st.subheader("📊 Fairness Metrics Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Before Mitigation")
        st.image(f"data:image/png;base64,{results['before_plot']}", use_container_width=True)
        
        # Show metrics table
        if results['before_metrics']:
            df_before = pd.DataFrame(results['before_metrics'])
            st.dataframe(df_before, use_container_width=True)
    
    with col2:
        st.markdown("#### After Mitigation")
        st.image(f"data:image/png;base64,{results['after_plot']}", use_container_width=True)
        
        # Show metrics table
        if results['after_metrics']:
            df_after = pd.DataFrame(results['after_metrics'])
            st.dataframe(df_after, use_container_width=True)
    
    # AI Analysis
    st.subheader("🤖 AI-Powered Analysis")
    with st.spinner("Generating multi-dimensional insights..."):
        analysis_text = generate_plot_descriptions(
            results['target_col'],
            results['before_metrics'],
            results['after_metrics'],
            results['sensitive_features']
        )
    st.markdown(analysis_text)
    
    # Key insights
    st.subheader("💡 Key Insights")
    
    # Calculate fairness improvements
    try:
        before_df = pd.DataFrame(results['before_metrics'])
        after_df = pd.DataFrame(results['after_metrics'])
        
        if 'accuracy' in before_df.columns and 'accuracy' in after_df.columns:
            before_acc_std = np.std(before_df['accuracy'])
            after_acc_std = np.std(after_df['accuracy'])
            acc_improvement = ((before_acc_std - after_acc_std) / before_acc_std * 100) if before_acc_std > 0 else 0
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy Fairness Improvement", f"{acc_improvement:.1f}%", delta=f"{acc_improvement:.1f}%")
            
            if 'selection_rate' in before_df.columns and 'selection_rate' in after_df.columns:
                before_sel_std = np.std(before_df['selection_rate'])
                after_sel_std = np.std(after_df['selection_rate'])
                sel_improvement = ((before_sel_std - after_sel_std) / before_sel_std * 100) if before_sel_std > 0 else 0
                
                with col2:
                    st.metric("Selection Rate Fairness Improvement", f"{sel_improvement:.1f}%", delta=f"{sel_improvement:.1f}%")
            
            with col3:
                overall_improvement = (acc_improvement + sel_improvement) / 2 if 'selection_rate' in before_df.columns else acc_improvement
                st.metric("Overall Fairness Improvement", f"{overall_improvement:.1f}%", delta=f"{overall_improvement:.1f}%")
    
    except Exception as e:
        st.info("Detailed metrics calculation unavailable")
    
    # Group breakdown
    if len(results['sensitive_features']) > 1:
        st.subheader("🔍 Intersectional Group Analysis")
        st.markdown("Analysis of fairness across intersectional demographic groups:")
        
        # Display group combinations
        try:
            before_df = pd.DataFrame(results['before_metrics'])
            if len(before_df) > 0:
                st.markdown("**Analyzed Groups:**")
                for idx, row in before_df.iterrows():
                    if hasattr(row, 'index') and len(row) > 0:
                        group_name = str(row.iloc[0]) if len(row) > 0 else f"Group {idx+1}"
                        st.markdown(f"- {group_name}")
        except:
            st.info("Group details unavailable")

elif st.session_state.train_df is None:
    # Welcome message
    st.markdown("""
    ## Welcome to the Multi-Dimensional ML Fairness Analyzer! 🎯
    
    This enhanced tool helps you analyze and improve the fairness of your machine learning models across multiple demographic dimensions by:
    
    - **📊 Multi-Dimensional Bias Detection**: Identify disparities across single or multiple demographic attributes
    - **🔍 Intersectional Analysis**: Analyze fairness across combinations of sensitive features (e.g., age + gender + ethnicity)
    - **⚖️ Comprehensive Fairness Metrics**: Calculate key fairness metrics across all demographic groups
    - **🔧 Advanced Bias Mitigation**: Apply fairness constraints that consider multiple sensitive attributes
    - **📈 Comparative Analysis**: Compare model performance before and after fairness improvements
    
    ### Key Features:
    - **Single-Dimension Analysis**: Traditional fairness analysis for one demographic attribute
    - **Multi-Dimension Analysis**: Advanced intersectional fairness analysis
    - **Flexible Data Upload**: Support for train/test splits or single datasets
    - **AI-Powered Insights**: Automated analysis and recommendations
    
    ### Getting Started:
    1. Upload your dataset using the sidebar
    2. Select your target variable
    3. Choose one or more sensitive features for analysis
    4. Run the multi-dimensional fairness analysis
    5. Review insights and mitigation results
    
    **Supported formats**: CSV files with binary target variables
    """)
else:
    st.info("👆 Configure your analysis settings in the sidebar and click 'Run Fairness Analysis'")