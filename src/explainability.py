"""
Model Explainability (XAI) using SHAP (SHapley Additive exPlanations).
Computes global feature attributions and local instance waterfalls to interpret
power predictions and isolate root causes behind anomaly triggers.
"""
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import shap
from src.models import SolarForecastingPipeline


class ModelExplainer:
    """
    Wraps SHAP TreeExplainer for the primary XGBoost forecaster.
    """
    def __init__(self, pipeline: SolarForecastingPipeline, background_data: pd.DataFrame):
        self.pipeline = pipeline
        self.feature_names = pipeline.feature_names
        
        # Get underlying XGBoost or base estimator
        if hasattr(pipeline.model, "estimators_"):
            # If ensemble, pick XGBoost estimator for fast TreeExplainer
            self.base_estimator = pipeline.model.estimators_[0]
        else:
            self.base_estimator = pipeline.model

        # Subsample background data for speed and stability
        bg_sample = background_data[self.feature_names].sample(min(200, len(background_data)), random_state=42)
        self.bg_scaled = pipeline.scaler.transform(bg_sample)
        self.explainer = shap.TreeExplainer(self.base_estimator, data=self.bg_scaled)

    def explain_instance(self, sample_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Computes SHAP attribution values for a single sample or row.
        Returns base value, final prediction, and a ranked list of feature contributions.
        """
        sample_aligned = sample_df[self.feature_names].iloc[[0]].copy()
        sample_scaled = self.pipeline.scaler.transform(sample_aligned)
        
        shap_res = self.explainer(sample_scaled)
        values = shap_res.values[0]
        base_val = float(shap_res.base_values[0]) if hasattr(shap_res.base_values, '__len__') else float(shap_res.base_values)
        
        # Build contribution DataFrame
        contrib_df = pd.DataFrame({
            "feature": self.feature_names,
            "actual_value": sample_aligned.iloc[0].values,
            "shap_value": values
        })
        
        # Human-friendly feature labels
        feature_labels = {
            "shortwave_radiation_backwards_sfc": "Solar Irradiance (G)",
            "effective_irradiance_poa": "POA Irradiance (G_eff)",
            "clear_sky_index_Kt": "Clear-Sky Index (Kt)",
            "P_theoretical": "Theoretical Power Potential",
            "cell_temp_noct": "PV Cell Temp (NOCT)",
            "cloud_weighted_index": "Weighted Cloud Cover",
            "total_cloud_cover_sfc": "Total Cloud Cover",
            "angle_of_incidence": "Angle of Incidence (AOI)",
            "zenith": "Solar Zenith Angle",
            "solar_elevation": "Solar Elevation",
            "temperature_2_m_above_gnd": "Ambient Temperature",
            "wind_speed_10_m_above_gnd": "Wind Speed (10m)",
            "relative_humidity_2_m_above_gnd": "Relative Humidity",
            "power_lag1": "Yield Lag t-1",
            "power_lag2": "Yield Lag t-2",
            "irr_trend": "Irradiance Trend (Delta G)"
        }
        contrib_df["display_name"] = contrib_df["feature"].map(lambda x: feature_labels.get(x, x.replace("_", " ").title()))
        contrib_df["abs_impact"] = contrib_df["shap_value"].abs()
        contrib_df = contrib_df.sort_values(by="abs_impact", ascending=False).reset_index(drop=True)

        return {
            "base_value": base_val,
            "predicted_power": float(base_val + np.sum(values)),
            "contributions": contrib_df
        }

    def compute_global_importance(self, test_df: pd.DataFrame, n_samples: int = 300) -> pd.DataFrame:
        """
        Computes mean absolute SHAP feature importance across a sample cohort.
        """
        sample = test_df[self.feature_names].sample(min(n_samples, len(test_df)), random_state=42)
        sample_scaled = self.pipeline.scaler.transform(sample)
        shap_vals = self.explainer(sample_scaled).values

        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        
        importance_df = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": mean_abs_shap
        }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

        return importance_df
