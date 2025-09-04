# filename: main.py

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import io
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame, selection_rate
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
import base64
import matplotlib.pyplot as plt
from functions import (
    load_and_preprocess_data, 
    prepare_features, 
    train_and_evaluate_model, 
    apply_mitigation,
    generate_plot_descriptions,
    calculate_fairness_differences,
    plot_metrics_with_differences
)
from typing import List

app = FastAPI()

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/analyze")
async def analyze(
    train_file: UploadFile = File(...),
    test_file: UploadFile = File(None),
    target_col: str = Form(...),
    sensitive_features: str = Form(...)  # Will receive comma-separated string
):
    try:
        # Parse sensitive features from comma-separated string
        sensitive_features_list = [sf.strip() for sf in sensitive_features.split(',')]
        
        # Load and preprocess data
        train_data = await train_file.read()
        test_data = await test_file.read() if test_file else None
        df, df_test = load_and_preprocess_data(train_data, test_data)
        
        # Validate that target column exists
        if target_col not in df.columns:
            return JSONResponse(
                status_code=400, 
                content={"error": f"Target column '{target_col}' not found in data"}
            )
        
        # Prepare features with multiple sensitive features support
        try:
            X_train, X_test, y_train, y_test, A_train, A_test = prepare_features(
                df, df_test, target_col, sensitive_features_list
            )
        except ValueError as e:
            return JSONResponse(status_code=400, content={"error": str(e)})
        
        # Train and evaluate initial model
        before_metrics, before_plot, metrics, before_frame = train_and_evaluate_model(
            X_train, X_test, y_train, y_test, A_test, sensitive_features_list
        )
        
        # Apply mitigation with comprehensive analysis
        after_metrics, after_plot, comparison_plot, after_frame = apply_mitigation(
            X_train, X_test, y_train, y_test, A_train, A_test, metrics, sensitive_features_list, before_frame
        )
        
        # Calculate detailed fairness differences
        fairness_differences = calculate_fairness_differences(before_metrics, after_metrics)
        
        # Generate comprehensive plot descriptions
        plot_descriptions = generate_plot_descriptions(
            title=target_col, 
            data_dict={
                "Fairness (Before Mitigation)": before_metrics,
                "Fairness (After Mitigation)": after_metrics
            },
            sensitive_features=sensitive_features_list
        )
        
        print(f"Analysis completed for sensitive features: {sensitive_features_list}")
        print(f"Fairness differences calculated: {fairness_differences}")
        print(plot_descriptions)
        
        return {
            "metrics_before": before_metrics,
            "metrics_after": after_metrics,
            "plot_before": before_plot,
            "plot_after": after_plot,
            "comparison_plot": comparison_plot,  # New comprehensive comparison plot
            "fairness_differences": fairness_differences,  # Detailed difference calculations
            "plot_descriptions": plot_descriptions,
            "sensitive_features_analyzed": sensitive_features_list
        }
        
    except Exception as e:
        print(f"Error in analysis: {str(e)}")
        return JSONResponse(
            status_code=500, 
            content={"error": f"Analysis failed: {str(e)}"}
        )

@app.get("/")
async def root():
    return {"message": "Enhanced Fairness Analysis API - Comprehensive Multi-Dimensional Analysis with Detailed Metrics"}

@app.get("/health")
async def health():
    return {"status": "healthy", "features": ["multi_dimensional_analysis", "comprehensive_comparison", "detailed_differences"]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)