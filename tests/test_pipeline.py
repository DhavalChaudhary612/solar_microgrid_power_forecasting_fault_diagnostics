"""
Comprehensive Unit and Integration Test Suite for Solar Forecasting & Virtual Diagnostics.
Verifies data loading, physics feature engineering, model inference, autoencoder losses,
and diagnostic decoupling decision rules.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (
    RAW_DATA_PATH,
    FORECASTER_PATH,
    AUTOENCODER_PATH,
    STATE_NORMAL,
    STATE_WEATHER_DROP,
    STATE_HARDWARE_FAULT,
    FAULT_INVERTER,
    FAULT_SOILING,
)
from src.data_loader import load_raw_data, split_train_test
from src.feature_engineering import add_physics_features
from src.diagnostic_engine import VirtualDiagnosticEngine
from src.weather_api import generate_synthetic_weather_profile


def test_data_loader():
    df = load_raw_data(RAW_DATA_PATH)
    assert not df.empty, "Dataset should not be empty."
    assert df.shape[0] > 1000, f"Expected >1000 rows, got {df.shape[0]}"
    assert "generated_power_kw" in df.columns, "generated_power_kw must exist"
    assert "shortwave_radiation_backwards_sfc" in df.columns, "irradiance column must exist"
    assert not df.isnull().values.any(), "Missing values should be imputed."

    train, test = split_train_test(df, test_ratio=0.2)
    assert len(train) + len(test) == len(df), "Train/test partitions must sum to total."


def test_feature_engineering():
    df = load_raw_data(RAW_DATA_PATH).head(50)
    df_feat = add_physics_features(df, include_lags=True)

    required_physics = [
        "cos_zenith",
        "cos_aoi",
        "effective_irradiance_poa",
        "clear_sky_index_Kt",
        "cell_temp_noct",
        "P_theoretical",
        "cloud_weighted_index",
        "power_lag1"
    ]
    for col in required_physics:
        assert col in df_feat.columns, f"Engineered column {col} is missing."

    # Validate physical bounds
    assert (df_feat["clear_sky_index_Kt"] >= 0.0).all(), "Kt must be non-negative"
    assert (df_feat["clear_sky_index_Kt"] <= 1.3).all(), "Kt should not exceed realistic limits"
    assert (df_feat["P_theoretical"] >= 0.0).all(), "P_theoretical must be non-negative"


def test_model_loading_and_prediction():
    assert FORECASTER_PATH.exists(), "Trained forecaster pipeline file must exist."
    assert AUTOENCODER_PATH.exists(), "Trained autoencoder pipeline file must exist."

    forecaster = joblib.load(FORECASTER_PATH)
    autoencoder = joblib.load(AUTOENCODER_PATH)

    df = load_raw_data(RAW_DATA_PATH).head(20)
    df_feat = add_physics_features(df, include_lags=True)

    preds = forecaster.predict(df_feat)
    assert len(preds) == len(df_feat), "Prediction output length must match input."
    assert (preds >= 0.0).all(), "Predicted solar power must be non-negative."

    recon_losses, feat_errs = autoencoder.compute_reconstruction_loss(df_feat, power_series=df["generated_power_kw"])
    assert len(recon_losses) == len(df_feat), "Reconstruction loss length must match input."
    assert (recon_losses >= 0.0).all(), "Reconstruction MSE must be non-negative."


def test_diagnostic_engine_decoupling():
    engine = VirtualDiagnosticEngine(
        base_yield_threshold=200.0,
        autoencoder_threshold=0.3,
        recon_mean=0.15,
        recon_std=0.08
    )

    # 1. Normal state test
    diag_normal = engine.diagnose_instant(
        p_actual=2000.0,
        p_predicted=2050.0,
        p_theoretical=2100.0,
        recon_loss=0.08,
        irradiance=750.0,
        cloud_total=10.0,
        clear_sky_index=0.9,
        cell_temp=35.0,
        wind_speed=4.0
    )
    assert diag_normal["state"] == STATE_NORMAL, f"Expected Normal, got {diag_normal['state']}"

    # 2. Weather drop test: cloud cover causes low actual AND low predicted power
    diag_weather = engine.diagnose_instant(
        p_actual=350.0,
        p_predicted=380.0,
        p_theoretical=400.0,
        recon_loss=0.12,
        irradiance=120.0,
        cloud_total=85.0,
        clear_sky_index=0.25,
        cell_temp=20.0,
        wind_speed=5.0
    )
    assert diag_weather["state"] == STATE_WEATHER_DROP, f"Expected Weather Drop, got {diag_weather['state']}"

    # 3. Hardware fault test: catastrophic inverter drop
    diag_fault = engine.diagnose_instant(
        p_actual=50.0,
        p_predicted=2200.0,
        p_theoretical=2300.0,
        recon_loss=0.10,
        irradiance=800.0,
        cloud_total=5.0,
        clear_sky_index=0.95,
        cell_temp=38.0,
        wind_speed=3.0
    )
    assert diag_fault["state"] == STATE_HARDWARE_FAULT, f"Expected Hardware Fault, got {diag_fault['state']}"
    assert diag_fault["sub_fault"] == FAULT_INVERTER, f"Expected Inverter trip, got {diag_fault['sub_fault']}"

    # 4. Hardware fault test: panel soiling with clear sky
    diag_soiling = engine.diagnose_instant(
        p_actual=1300.0,
        p_predicted=2100.0,
        p_theoretical=2200.0,
        recon_loss=0.15,
        irradiance=800.0,
        cloud_total=10.0,
        clear_sky_index=0.92,
        cell_temp=36.0,
        wind_speed=3.5
    )
    assert diag_soiling["state"] == STATE_HARDWARE_FAULT, f"Expected Hardware Fault, got {diag_soiling['state']}"
    assert diag_soiling["sub_fault"] == FAULT_SOILING, f"Expected Soiling, got {diag_soiling['sub_fault']}"


def test_synthetic_weather_profile():
    synth_df = generate_synthetic_weather_profile(n_hours=24, cloud_profile="sunny")
    assert len(synth_df) == 24, "Should generate exactly 24 hourly periods."
    assert "shortwave_radiation_backwards_sfc" in synth_df.columns
    assert (synth_df["shortwave_radiation_backwards_sfc"] >= 0.0).all()


if __name__ == "__main__":
    print("[*] Running pipeline unit tests...")
    test_data_loader()
    print("  -> test_data_loader PASSED")
    test_feature_engineering()
    print("  -> test_feature_engineering PASSED")
    test_model_loading_and_prediction()
    print("  -> test_model_loading_and_prediction PASSED")
    test_diagnostic_engine_decoupling()
    print("  -> test_diagnostic_engine_decoupling PASSED")
    test_synthetic_weather_profile()
    print("  -> test_synthetic_weather_profile PASSED")
    print("\n[+] ALL TESTS PASSED SUCCESSFULLY!")
