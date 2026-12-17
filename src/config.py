"""
Configuration and constants for Micro-Grid Solar Power Yield Prediction
and Virtual Fault Diagnostics System (M.Tech Project).
"""
import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RAW_DATA_PATH = DATA_DIR / "spg.csv"

# Model paths
FORECASTER_PATH = MODELS_DIR / "forecaster_pipeline.pkl"
AUTOENCODER_PATH = MODELS_DIR / "autoencoder_pipeline.pkl"
BENCHMARK_PATH = MODELS_DIR / "benchmark_results.json"
BASELINE_STATS_PATH = MODELS_DIR / "baseline_stats.json"

# Physics Constants
G_SC = 1367.0         # Solar constant (W/m^2)
G_STC = 1000.0        # STC Irradiance (W/m^2)
T_STC = 25.0          # STC Cell Temperature (deg C)
NOCT = 45.0           # Nominal Operating Cell Temperature (deg C)
GAMMA_TEMP = 0.004    # Temperature derating coefficient for crystalline Si (1/K)
P_RATED_KW = 3100.0   # Rated Micro-grid DC Capacity (kW)
INVERTER_EFF = 0.96   # Nominal inverter/system efficiency

# Diagnostic & Threshold Configuration
ANOMALY_PERCENTILE_THRESHOLD = 95.0   # Adaptive baseline threshold (95th percentile)
YIELD_RESIDUAL_THRESHOLD_KW = 250.0  # Residual gap threshold (kW)
CLOUD_CLEAR_THRESHOLD = 0.35          # Cloud cover below 35% considered clear sky

# Diagnostic States
STATE_NORMAL = "Normal Operation"
STATE_WEATHER_DROP = "Weather-Induced Power Drop"
STATE_HARDWARE_FAULT = "Hardware Fault / Anomaly"

# Sub-fault Classifications
FAULT_SOILING = "Panel Soiling / Dust Degradation"
FAULT_INVERTER = "Inverter Trip / String Disconnect"
FAULT_SENSOR_DRIFT = "Pyranometer / Sensor Drift"
FAULT_THERMAL = "Severe Thermal Overheating Derate"
