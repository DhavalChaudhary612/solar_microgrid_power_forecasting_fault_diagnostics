"""
Virtual Fault Diagnostic Engine and Decision Decoupling Pipeline.
Isolates routine weather-induced power fluctuations from physical hardware faults
using dual-head residuals and adaptive meteorological thresholding.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from src.config import (
    STATE_NORMAL,
    STATE_WEATHER_DROP,
    STATE_HARDWARE_FAULT,
    FAULT_SOILING,
    FAULT_INVERTER,
    FAULT_SENSOR_DRIFT,
    FAULT_THERMAL,
    YIELD_RESIDUAL_THRESHOLD_KW,
)


class VirtualDiagnosticEngine:
    """
    Decouples weather events from equipment failures using:
      1. Supervised yield residual: e = P_pred - P_actual
      2. Autoencoder reconstruction loss: L_recon
      3. Physics-informed clear sky and theoretical baseline: Kt, P_theoretical
      4. Adaptive dynamic thresholds that scale with atmospheric cloudiness
    """
    def __init__(
        self,
        base_yield_threshold: float = YIELD_RESIDUAL_THRESHOLD_KW,
        autoencoder_threshold: float = 0.5,
        recon_mean: float = 0.2,
        recon_std: float = 0.1
    ):
        self.base_yield_threshold = base_yield_threshold
        self.autoencoder_threshold = autoencoder_threshold
        self.recon_mean = recon_mean
        self.recon_std = recon_std

    def compute_adaptive_threshold(
        self,
        cloud_total: float,
        clear_sky_index: float,
        irradiance: float
    ) -> float:
        """
        Dynamically adjusts the allowable yield residual threshold.
        On overcast/turbulent days (low Kt, high clouds), threshold expands to avoid false alarms.
        On clear sky days, threshold tightens for sensitive anomaly detection.
        """
        cloud_factor = np.clip(cloud_total / 100.0, 0.0, 1.0)
        kt_factor = np.clip(1.2 - clear_sky_index, 0.2, 1.2)
        
        # Scale factor based on atmospheric volatility
        volatility_multiplier = 1.0 + (0.8 * cloud_factor) + (0.4 * (1.0 - np.clip(clear_sky_index, 0.0, 1.0)))
        
        # Scale down at low irradiance (twilight)
        irr_scaling = np.clip(irradiance / 500.0, 0.2, 1.0)
        
        return self.base_yield_threshold * volatility_multiplier * irr_scaling

    def diagnose_instant(
        self,
        p_actual: float,
        p_predicted: float,
        p_theoretical: float,
        recon_loss: float,
        irradiance: float,
        cloud_total: float,
        clear_sky_index: float,
        cell_temp: float,
        wind_speed: float,
        feature_errors: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Executes real-time diagnostic evaluation for a single microgrid observation.
        """
        # 1. Check for Nighttime / Inactive Solar Period
        if irradiance < 10.0 and p_theoretical < 15.0:
            return {
                "state": STATE_NORMAL,
                "sub_fault": "Nighttime Standby",
                "severity": "INFO",
                "p_actual": round(p_actual, 2),
                "p_predicted": round(p_predicted, 2),
                "p_theoretical": round(p_theoretical, 2),
                "residual": 0.0,
                "adaptive_threshold": 0.0,
                "recon_loss": round(recon_loss, 4),
                "explanation": "Solar irradiance below operational threshold. Plant is in nocturnal standby."
            }

        # 2. Compute residuals and dynamic thresholds
        residual = p_predicted - p_actual
        adaptive_thresh = self.compute_adaptive_threshold(cloud_total, clear_sky_index, irradiance)
        is_recon_anomaly = recon_loss > self.autoencoder_threshold

        # 3. Decision Decoupling Tree
        # Priority 1: Hardware Fault / Multi-sensor breakdown
        if (residual > adaptive_thresh) or is_recon_anomaly:
            state = STATE_HARDWARE_FAULT
            
            # Root-cause fault identification
            if p_actual < 0.15 * p_predicted and irradiance > 250.0:
                sub_fault = FAULT_INVERTER
                severity = "CRITICAL"
                explanation = (
                    "Catastrophic generation deficit (>85% loss) despite strong solar irradiance. "
                    "Indicates inverter shutdown, breaker trip, or central string disconnection."
                )
            elif is_recon_anomaly and (residual < adaptive_thresh or p_actual > 0.8 * p_predicted):
                sub_fault = FAULT_SENSOR_DRIFT
                severity = "WARNING"
                explanation = (
                    "Autoencoder reconstruction error spiked without matching power deficit. "
                    "Indicates pyranometer calibration drift, dirty optical lens, or faulty ambient sensor."
                )
            elif cell_temp > 62.0 and wind_speed < 2.0:
                sub_fault = FAULT_THERMAL
                severity = "WARNING"
                explanation = (
                    f"Elevated module temperature ({cell_temp:.1f}°C) with low convective cooling "
                    f"({wind_speed:.1f} m/s) causing extreme thermal derating loss."
                )
            elif (clear_sky_index > 0.6 and cloud_total < 30.0) and (p_actual < 0.80 * p_predicted):
                sub_fault = FAULT_SOILING
                severity = "WARNING"
                explanation = (
                    "Clear sky conditions detected (low clouds, high irradiance) but power yield exhibits "
                    "a chronic 20-40% deficit. Characteristics match heavy dust/soiling accumulation."
                )
            else:
                sub_fault = "Unspecified Equipment Anomaly"
                severity = "WARNING"
                explanation = (
                    f"Observed yield ({p_actual:.1f} kW) deviates from predicted yield ({p_predicted:.1f} kW) "
                    f"by {residual:.1f} kW, exceeding adaptive threshold ({adaptive_thresh:.1f} kW)."
                )

        # Priority 2: Weather-Induced Power Drop (Clouds/Fog/Rain naturally reducing yield)
        elif (
            (cloud_total >= 40.0) or
            (clear_sky_index < 0.55) or
            (p_predicted < 0.65 * p_theoretical and p_theoretical > 200.0)
        ):
            state = STATE_WEATHER_DROP
            sub_fault = "Atmospheric Cloud / Fog Occlusion"
            severity = "NOTICE"
            explanation = (
                f"Power yield is suppressed by meteorological conditions ({cloud_total:.1f}% clouds, "
                f"Kt={clear_sky_index:.2f}). Multi-sensor telemetry confirms equipment is functioning properly."
            )

        # Priority 3: Normal Operation (Clear/Unimpeded high generation)
        else:
            state = STATE_NORMAL
            sub_fault = "Normal Operation"
            severity = "HEALTHY"
            explanation = "Micro-grid electrical yield aligns with physics baselines and neural forecast."

        return {
            "state": state,
            "sub_fault": sub_fault,
            "severity": severity,
            "p_actual": round(p_actual, 2),
            "p_predicted": round(p_predicted, 2),
            "p_theoretical": round(p_theoretical, 2),
            "residual": round(residual, 2),
            "adaptive_threshold": round(adaptive_thresh, 2),
            "recon_loss": round(recon_loss, 4),
            "recon_threshold": round(self.autoencoder_threshold, 4),
            "explanation": explanation
        }

    def diagnose_batch(
        self,
        df_features: pd.DataFrame,
        p_actual: np.ndarray,
        p_predicted: np.ndarray,
        recon_losses: np.ndarray
    ) -> pd.DataFrame:
        """
        Applies diagnostic engine over an entire time series batch.
        """
        results = []
        n_samples = len(df_features)

        irradiances = df_features['shortwave_radiation_backwards_sfc'].values
        cloud_totals = df_features['cloud_total'].values if 'cloud_total' in df_features.columns else df_features['total_cloud_cover_sfc'].values
        kts = df_features['clear_sky_index_Kt'].values if 'clear_sky_index_Kt' in df_features.columns else np.zeros(n_samples)
        p_theos = df_features['P_theoretical'].values if 'P_theoretical' in df_features.columns else p_predicted
        cell_temps = df_features['cell_temp_noct'].values if 'cell_temp_noct' in df_features.columns else df_features['temperature_2_m_above_gnd'].values
        winds = df_features['wind_speed_10_m_above_gnd'].values

        for i in range(n_samples):
            diag = self.diagnose_instant(
                p_actual=float(p_actual[i]),
                p_predicted=float(p_predicted[i]),
                p_theoretical=float(p_theos[i]),
                recon_loss=float(recon_losses[i]),
                irradiance=float(irradiances[i]),
                cloud_total=float(cloud_totals[i]),
                clear_sky_index=float(kts[i]),
                cell_temp=float(cell_temps[i]),
                wind_speed=float(winds[i])
            )
            results.append(diag)

        return pd.DataFrame(results)
