"""
Dual-Head Machine Learning Architectures:
  Head 1: Power Forecasting Regressor (XGBoost & Comparative Benchmarks)
  Head 2: Deep Reconstruction Autoencoder for Baseline Multi-Sensor Representation
"""
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    VotingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from src.config import (
    FORECASTER_PATH,
    AUTOENCODER_PATH,
    BENCHMARK_PATH,
    BASELINE_STATS_PATH,
    ANOMALY_PERCENTILE_THRESHOLD,
)


class SolarForecastingPipeline:
    """
    Forecasting model pipeline wrapping feature preprocessing and XGBoost / Ensemble regression.
    """
    def __init__(self, model_type: str = "xgboost"):
        self.model_type = model_type
        self.feature_names: List[str] = []
        self.scaler = RobustScaler()
        
        if model_type == "xgboost":
            self.model = XGBRegressor(
                n_estimators=650,
                learning_rate=0.03,
                max_depth=7,
                subsample=0.88,
                colsample_bytree=0.88,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == "random_forest":
            self.model = RandomForestRegressor(
                n_estimators=300,
                max_depth=18,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == "gradient_boosting":
            self.model = GradientBoostingRegressor(
                n_estimators=350,
                learning_rate=0.04,
                max_depth=6,
                random_state=42
            )
        elif model_type == "ridge":
            self.model = Ridge(alpha=10.0)
        elif model_type == "ensemble":
            xgb = XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=7, random_state=42, n_jobs=-1)
            et = ExtraTreesRegressor(n_estimators=250, max_depth=18, random_state=42, n_jobs=-1)
            gb = GradientBoostingRegressor(n_estimators=250, learning_rate=0.04, max_depth=6, random_state=42)
            self.model = VotingRegressor([('xgb', xgb), ('et', et), ('gb', gb)], weights=[0.5, 0.25, 0.25])
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.feature_names = list(X.columns)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # Align columns
        X_aligned = X[self.feature_names].copy()
        X_scaled = self.scaler.transform(X_aligned)
        preds = self.model.predict(X_scaled)
        # Apply physical zero bound
        preds = np.maximum(0.0, preds)
        
        # Physical clamp: if zenith >= 88 deg or POA <= 0.5, power output must be 0
        if 'cos_zenith' in X.columns:
            preds[X['cos_zenith'] <= 0.03] = 0.0
        elif 'zenith' in X.columns:
            preds[X['zenith'] >= 88.0] = 0.0
            
        return preds

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        preds = self.predict(X)
        y_arr = np.array(y)
        r2 = float(r2_score(y_arr, preds))
        mae = float(mean_absolute_error(y_arr, preds))
        rmse = float(np.sqrt(mean_squared_error(y_arr, preds)))
        # Mean Absolute Percentage Error (for daytime power > 50 kW)
        day_mask = y_arr > 50.0
        if np.sum(day_mask) > 0:
            mape = float(np.mean(np.abs((y_arr[day_mask] - preds[day_mask]) / y_arr[day_mask])) * 100.0)
        else:
            mape = 0.0
        return {"r2": round(r2, 4), "mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2)}


class AutoencoderAnomalyDetector:
    """
    Reconstruction-based multi-sensor Autoencoder.
    Learns normal correlation manifold across meteorological and electrical telemetry.
    Deviations from normal manifold trigger reconstruction error spikes.
    """
    def __init__(self, latent_dim: int = 8):
        self.latent_dim = latent_dim
        self.feature_names: List[str] = []
        self.scaler = StandardScaler()
        # Bottleneck deep autoencoder architecture (input -> 32 -> 16 -> 8 -> 16 -> 32 -> input)
        self.autoencoder = MLPRegressor(
            hidden_layer_sizes=(32, 16, self.latent_dim, 16, 32),
            activation='relu',
            solver='adam',
            max_iter=250,
            learning_rate_init=0.005,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
        self.baseline_threshold: float = 0.5
        self.loss_mean: float = 0.0
        self.loss_std: float = 0.0

    def fit(self, X: pd.DataFrame, power_series: pd.Series = None):
        X_df = X.copy()
        if power_series is not None and 'generated_power_kw' not in X_df.columns:
            X_df['generated_power_kw'] = power_series.values
            
        self.feature_names = list(X_df.columns)
        X_scaled = self.scaler.fit_transform(X_df)
        # Train autoencoder: X -> X reconstruction
        self.autoencoder.fit(X_scaled, X_scaled)
        
        # Calculate training reconstruction errors to establish adaptive baseline threshold
        train_recon = self.autoencoder.predict(X_scaled)
        train_losses = np.mean(np.square(X_scaled - train_recon), axis=1)
        
        self.loss_mean = float(np.mean(train_losses))
        self.loss_std = float(np.std(train_losses))
        self.baseline_threshold = float(np.percentile(train_losses, ANOMALY_PERCENTILE_THRESHOLD))
        return self

    def compute_reconstruction_loss(self, X: pd.DataFrame, power_series: pd.Series = None) -> Tuple[np.ndarray, np.ndarray]:
        X_df = X.copy()
        if 'generated_power_kw' in self.feature_names and 'generated_power_kw' not in X_df.columns:
            if power_series is not None:
                X_df['generated_power_kw'] = power_series.values if hasattr(power_series, 'values') else power_series
            elif 'P_theoretical' in X_df.columns:
                X_df['generated_power_kw'] = X_df['P_theoretical'].values
            else:
                X_df['generated_power_kw'] = 0.0

        # Fill any missing feature with 0.0
        for col in self.feature_names:
            if col not in X_df.columns:
                X_df[col] = 0.0

        X_aligned = X_df[self.feature_names].copy()
        X_scaled = self.scaler.transform(X_aligned)
        recon_scaled = self.autoencoder.predict(X_scaled)
        
        # Mean squared reconstruction error per sample
        sample_losses = np.mean(np.square(X_scaled - recon_scaled), axis=1)
        # Feature-wise squared error matrix for root-cause diagnosis
        feature_errors = np.square(X_scaled - recon_scaled)
        return sample_losses, feature_errors

    def predict_anomalies(self, X: pd.DataFrame, custom_threshold: float = None) -> np.ndarray:
        threshold = custom_threshold if custom_threshold is not None else self.baseline_threshold
        losses, _ = self.compute_reconstruction_loss(X)
        return (losses > threshold).astype(int)


def train_and_benchmark_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_artifacts: bool = True
) -> Dict[str, Any]:
    """
    Trains multiple benchmark models and the reconstruction Autoencoder,
    evaluates performance metrics, and saves model checkpoints.
    """
    models_to_benchmark = {
        "XGBoost Forecaster": SolarForecastingPipeline(model_type="xgboost"),
        "Ensemble (XGB+ET+GB)": SolarForecastingPipeline(model_type="ensemble"),
        "Random Forest": SolarForecastingPipeline(model_type="random_forest"),
        "Gradient Boosting": SolarForecastingPipeline(model_type="gradient_boosting"),
        "Ridge Regression": SolarForecastingPipeline(model_type="ridge"),
    }

    results = {}
    best_model_name = "XGBoost Forecaster"
    best_r2 = -float("inf")

    print("[*] Training benchmark regression forecasters...")
    for name, pipe in models_to_benchmark.items():
        pipe.fit(X_train, y_train)
        metrics = pipe.evaluate(X_test, y_test)
        results[name] = metrics
        print(f"  -> {name:22s} | R2: {metrics['r2']:.4f} | MAE: {metrics['mae']} kW | RMSE: {metrics['rmse']} kW")
        if metrics['r2'] > best_r2:
            best_r2 = metrics['r2']
            best_model_name = name

    # Train Unsupervised Autoencoder on healthy training data
    print("[*] Training Deep Reconstruction Autoencoder...")
    # Filter normal daylight records for autoencoder manifold baseline
    day_mask = (X_train['effective_irradiance_poa'] > 10.0) if 'effective_irradiance_poa' in X_train.columns else (y_train > 50.0)
    X_train_normal = X_train[day_mask].copy()

    autoencoder = AutoencoderAnomalyDetector(latent_dim=8)
    autoencoder.fit(X_train_normal, power_series=y_train[day_mask])
    print(f"  -> Autoencoder Trained | Baseline 95th Threshold: {autoencoder.baseline_threshold:.4f}")

    if save_artifacts:
        print("[*] Saving pipelines and benchmark metrics...")
        # Save best forecaster pipeline
        best_pipeline = models_to_benchmark[best_model_name]
        joblib.dump(best_pipeline, FORECASTER_PATH)
        joblib.dump(autoencoder, AUTOENCODER_PATH)

        # Save benchmark evaluation results
        with open(BENCHMARK_PATH, "w") as f:
            json.dump(results, f, indent=4)

        # Save baseline statistics
        baseline_stats = {
            "best_forecaster": best_model_name,
            "best_r2": best_r2,
            "autoencoder_threshold": autoencoder.baseline_threshold,
            "autoencoder_loss_mean": autoencoder.loss_mean,
            "autoencoder_loss_std": autoencoder.loss_std,
            "feature_names": best_pipeline.feature_names
        }
        with open(BASELINE_STATS_PATH, "w") as f:
            json.dump(baseline_stats, f, indent=4)

        print("[+] Artifacts saved successfully.")

    return {
        "benchmarks": results,
        "best_model": best_model_name,
        "best_pipeline": models_to_benchmark[best_model_name],
        "autoencoder": autoencoder
    }
