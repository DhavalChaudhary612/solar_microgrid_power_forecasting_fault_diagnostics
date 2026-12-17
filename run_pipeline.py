"""
End-to-End Pipeline Runner for Model Training, Benchmarking & Artifact Generation.
Executes data ingestion, physics feature derivation, model fitting, autoencoder training,
and serialized model storage.
"""
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data_loader import load_raw_data, split_train_test
from src.feature_engineering import add_physics_features
from src.models import train_and_benchmark_models
from src.diagnostic_engine import VirtualDiagnosticEngine


def main():
    print("=" * 75)
    print(" MICRO-GRID SOLAR POWER FORECASTING & VIRTUAL FAULT DIAGNOSTICS")
    print(" Machine Learning Pipeline Training & Benchmarking Runner")
    print("=" * 75)
    start_time = time.time()

    # 1. Ingestion
    print("\n[Step 1/5] Ingesting multi-sensor solar dataset...")
    df_raw = load_raw_data()
    print(f"  -> Ingested {len(df_raw)} records across {df_raw.shape[1]} physical channels.")

    # 2. Physics Feature Derivation
    print("\n[Step 2/5] Engineering physics-informed metrics...")
    df_engineered = add_physics_features(df_raw, include_lags=True)
    print(f"  -> Total features expanded to {df_engineered.shape[1]} dimensions.")
    print("     * Derived Clear-Sky Clearness Index (Kt)")
    print("     * Derived Plane of Array (POA) Irradiance")
    print("     * Calculated NOCT Cell Temperature with convective wind cooling")
    print("     * Synthesized Theoretical Maximum Power (P_theoretical)")
    print("     * Computed multi-layer cloud attenuation & diurnal harmonic indices")

    # 3. Train-Test Splitting
    print("\n[Step 3/5] Performing temporal train/test partitioning (80/20)...")
    train_df, test_df = split_train_test(df_engineered, test_ratio=0.20, time_ordered=True)
    print(f"  -> Training cohort: {len(train_df)} samples | Testing cohort: {len(test_df)} samples")

    feature_cols = [c for c in train_df.columns if c not in ['generated_power_kw', 'time']]
    X_train, y_train = train_df[feature_cols], train_df['generated_power_kw']
    X_test, y_test = test_df[feature_cols], test_df['generated_power_kw']

    # 4. Model Training & Benchmarking
    print("\n[Step 4/5] Training dual-head ML architectures & running benchmarks...")
    training_output = train_and_benchmark_models(
        X_train, y_train, X_test, y_test, save_artifacts=True
    )

    # 5. Diagnostic Validation on Test Data
    print("\n[Step 5/5] Evaluating Virtual Diagnostic Decoupling Engine...")
    best_pipe = training_output["best_pipeline"]
    autoencoder = training_output["autoencoder"]

    p_test_pred = best_pipe.predict(X_test)
    recon_losses, _ = autoencoder.compute_reconstruction_loss(X_test, power_series=y_test)

    diag_engine = VirtualDiagnosticEngine(
        base_yield_threshold=220.0,
        autoencoder_threshold=autoencoder.baseline_threshold,
        recon_mean=autoencoder.loss_mean,
        recon_std=autoencoder.loss_std
    )
    diag_batch = diag_engine.diagnose_batch(
        df_features=X_test,
        p_actual=y_test.values,
        p_predicted=p_test_pred,
        recon_losses=recon_losses
    )

    state_counts = diag_batch['state'].value_counts()
    print("\n  -> Diagnostic Classification Summary on Test Period:")
    for state, cnt in state_counts.items():
        pct = (cnt / len(diag_batch)) * 100.0
        print(f"     * {state:30s}: {cnt:4d} periods ({pct:5.1f}%)")

    elapsed = time.time() - start_time
    print(f"\n[+] Pipeline execution completed successfully in {elapsed:.2f} seconds!")
    print("=" * 75)


if __name__ == "__main__":
    main()
