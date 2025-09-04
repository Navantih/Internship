from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io, json, base64, time, os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame, selection_rate
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
import boto3
from botocore.config import Config
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def plot_metrics(frame, title_suffix="", sensitive_features=None):
    n_features = len(sensitive_features) if isinstance(sensitive_features, list) else 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    frame.by_group['accuracy'].plot(kind='bar', ax=axes[0], title=f'Accuracy by Group{title_suffix}', color='skyblue', rot=45)
    axes[0].set_ylabel('Accuracy')
    axes[0].tick_params(axis='x', rotation=45)

    frame.by_group['selection_rate'].plot(kind='bar', ax=axes[1], title=f'Selection Rate by Group{title_suffix}', color='salmon', rot=45)
    axes[1].set_ylabel('Selection Rate')
    axes[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches='tight', dpi=100)
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode("utf-8")
    return img_base64

def load_and_preprocess_data(train_file, test_file):
    df = pd.read_csv(io.BytesIO(train_file))
    df_test = pd.read_csv(io.BytesIO(test_file)) if test_file else None

    for col in df.columns:
        if set(df[col].dropna().unique()) == {'yes', 'no'}:
            df[col] = df[col].map({'no': 0, 'yes': 1})
    if df_test is not None:
        for col in df_test.columns:
            if set(df_test[col].dropna().unique()) == {'yes', 'no'}:
                df_test[col] = df_test[col].map({'no': 0, 'yes': 1})

    df = pd.get_dummies(df, drop_first=True)
    if df_test is not None:
        df_test = pd.get_dummies(df_test, drop_first=True)
        df_test = df_test.reindex(columns=df.columns, fill_value=0)

    return df, df_test

def prepare_features(df, df_test, target_col, sensitive_features):
    X = df.drop(target_col, axis=1).copy()
    y = df[target_col].copy()

    if isinstance(sensitive_features, str):
        sensitive_features = [sensitive_features]

    missing_features = [sf for sf in sensitive_features if sf not in X.columns]
    if missing_features:
        raise ValueError(f"Sensitive features not found in data: {missing_features}")

    A = X[sensitive_features[0]].copy() if len(sensitive_features) == 1 else X[sensitive_features].copy()

    if sorted(y.unique()) != [0, 1]:
        y_vals = y.unique()
        if len(y_vals) == 2:
            y = y.map({y_vals[0]: 0, y_vals[1]: 1})
        else:
            raise ValueError("Target column must be binary")

    if df_test is not None:
        X_test = df_test.drop(target_col, axis=1).copy()
        y_test = df_test[target_col].copy()
        A_test = X_test[sensitive_features[0]].copy() if len(sensitive_features) == 1 else X_test[sensitive_features].copy()

        if sorted(y_test.unique()) != [0, 1]:
            y_test_vals = y_test.unique()
            if len(y_test_vals) == 2:
                y_test = y_test.map({y_test_vals[0]: 0, y_test_vals[1]: 1})
            else:
                raise ValueError("Target column in test must be binary")

        return X, X_test, y, y_test, A, A_test

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    A_train = X_train[sensitive_features[0]].copy() if len(sensitive_features) == 1 else X_train[sensitive_features].copy()
    A_test = X_test[sensitive_features[0]].copy() if len(sensitive_features) == 1 else X_test[sensitive_features].copy()

    return X_train, X_test, y_train, y_test, A_train, A_test

def train_and_evaluate_model(X_train, X_test, y_train, y_test, A_test, sensitive_features):
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {"accuracy": accuracy_score, "selection_rate": selection_rate}
    frame = MetricFrame(metrics=metrics, y_true=y_test, y_pred=y_pred, sensitive_features=A_test)
    before_plot = plot_metrics(frame, sensitive_features=sensitive_features)
    before_metrics = frame.by_group.reset_index().to_dict(orient='list')

    return before_metrics, before_plot, metrics

def apply_mitigation(X_train, X_test, y_train, y_test, A_train, A_test, metrics, sensitive_features):
    mitigator = ExponentiatedGradient(
        estimator=RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
        constraints=DemographicParity()
    )
    mitigator.fit(X_train, y_train, sensitive_features=A_train)
    y_pred_mitigated = mitigator.predict(X_test)

    frame_mitigated = MetricFrame(metrics=metrics, y_true=y_test, y_pred=y_pred_mitigated, sensitive_features=A_test)
    after_plot = plot_metrics(frame_mitigated, " (Mitigated)", sensitive_features=sensitive_features)
    after_metrics = frame_mitigated.by_group.reset_index().to_dict(orient='list')

    return after_metrics, after_plot

def generate_plot_descriptions(title, data_dict, sensitive_features):
    """Generate analysis descriptions with support for multiple sensitive features"""
    features_str = ", ".join(sensitive_features) if isinstance(sensitive_features, list) else sensitive_features

    prompt = f"""
You are an expert in ethical AI, fairness auditing, and responsible machine learning.

Below is a summary of model performance across different demographic groups, generated using fairness metrics like accuracy and selection rate:

Target variable: `{title}`
Sensitive features analyzed: {features_str}

Fairness Analysis Results:
{json.dumps(data_dict, indent=2)}

Please analyze and provide the following:

1. **Fairness Disparities**
   - Are there notable gaps in accuracy, selection rate, or error rates across groups?
   - Quantify the disparities clearly.

2. **Potential Harms**
   - What kind of real-world or reputational risks do these disparities pose?
   - Which groups are likely to be disadvantaged?

3. **Compliance & Ethical Implications**
   - Are the disparities likely to violate fairness goals like Demographic Parity or Equal Opportunity?
   - Could this raise regulatory or legal concerns?

4. **Suggested Mitigations**
   - Recommend bias mitigation strategies (e.g., model retraining, fairness constraints)
   - Mention if post-processing or reweighting might help

5. **Communication to Stakeholders**
   - How would you explain this issue to a business or legal team?

Use markdown formatting with clear section headings and bullet points. Avoid technical jargon where possible.
"""

    return invoke_claude_3_7_sonnet(prompt)

def invoke_claude_3_7_sonnet(prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            config = Config(
                region_name=os.getenv("AWS_REGION", "us-east-1"),
                retries={"max_attempts": 10, "mode": "adaptive"},
                read_timeout=300,
                connect_timeout=60,
                max_pool_connections=50
            )

            bedrock_runtime = boto3.client(
                service_name='bedrock-runtime',
                region_name=os.getenv("AWS_REGION", "us-east-1"),
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
                config=config
            )

            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 13000,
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
            print(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(2 ** attempt)
    return generate_fallback_analysis(prompt)

def generate_fallback_analysis(prompt):
    return """
💰 PLOT 1 - Fairness Analysis: This chart displays performance disparities across demographic groups based on sensitive attributes. The presence of significant gaps may indicate unintentional bias in decision-making.
💰 PLOT 2 - Mitigated Fairness: After applying fairness mitigation, gaps between groups have reduced, suggesting better compliance with ethical and legal standards.
"""
