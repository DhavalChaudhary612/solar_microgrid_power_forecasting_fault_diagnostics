<<<<<<< HEAD
# Micro-Grid Solar Power Yield Prediction and Virtual Fault Diagnostics
### Machine Learning-Based Power Forecasting and Anomaly Decoupling System (M.Tech Project)

---

## 📌 Executive Summary
Micro-grids relying on solar photovoltaic (PV) generation face operational instability due to volatile meteorological conditions (rapid cloud passage, temperature fluctuations) and physical hardware faults (panel soiling, inverter failure, pyranometer sensor drift). Traditional operators struggle to decouple weather-induced power drops from genuine hardware failures without installing cost-prohibitive physical sensors.

This project implements an end-to-end, physics-guided **dual-head machine learning platform** that:
1. **Forecasts short-term solar power yield** using supervised learning (XGBoost, Voting Ensemble, Random Forest, Gradient Boosting, Ridge).
2. **Learns the multi-sensor physical correlation manifold** using an unsupervised **Deep Bottleneck Reconstruction Autoencoder**.
3. **Decouples weather fluctuations from physical equipment anomalies** using an **Adaptive Meteorological Thresholding Decision Engine**.
4. **Interprets anomaly triggers and power drivers** using **SHAP (SHapley Additive exPlanations)**.
5. **Streams live meteorological data** via Open-Meteo REST API for global solar micro-grid locations.
6. **Deploys an interactive, responsive Streamlit Web UI** equipped with live telemetry, benchmark analytics, scenario simulators, and CSV audit reporting.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    A[Raw Multi-Sensor Telemetry & Weather API Feed] --> B[Data Ingestion & Cleaning]
    B --> C[Physics-Informed Feature Engineering]
    
    subgraph Domain Physics Engine
        C1["Clear-Sky Clearness Index (Kt)"]
        C2["Plane of Array (POA) Irradiance"]
        C3["NOCT PV Cell Temperature Model"]
        C4["Theoretical Maximum Power Limit (P_theoretical)"]
    end
    C --> C1 & C2 & C3 & C4
    C1 & C2 & C3 & C4 --> D[Processed Feature Vector]

    subgraph Dual-Head ML Architecture
        D -->|Supervised Learning| E[Head 1: XGBoost Forecaster]
        D -->|Unsupervised Manifold| F[Head 2: Deep Reconstruction Autoencoder]
    end

    E --> G[Predicted Power Yield P_pred]
    F --> H[Reconstruction Loss L_recon]

    G & H & C1 & C4 --> I[Virtual Diagnostic Decision Engine]

    subgraph Adaptive Decoupling Engine
        I --> J{Adaptive Threshold Evaluation}
        J -->|Low Residual + Low L_recon| K[Normal Operation]
        J -->|Clouds/Fog Occlusion + Consistent Manifold| L[Weather-Induced Power Drop]
        J -->|High Residual OR L_recon Spike| M[Hardware Fault / Anomaly]
        M --> M1[Inverter Trip / String Disconnect]
        M --> M2[Panel Soiling / Dust Degradation]
        M --> M3[Pyranometer / Sensor Drift]
        M --> M4[Severe Thermal Derate]
    end

    K & L & M --> N[Interactive Streamlit Dashboard & SHAP XAI]
```

---

## 📐 Mathematical Formulation & Physics Integration

### 1. Extraterrestrial Radiation & Clear-Sky Index ($K_t$)
$$G_0 = G_{sc} \cdot \max(0, \cos \theta_z)$$
$$K_t = \frac{G}{G_0 + \epsilon}$$
where $G_{sc} = 1367.0 \, \text{W/m}^2$ is the solar constant, $\theta_z$ is the solar zenith angle, and $G$ is the surface global horizontal irradiance.

### 2. Plane of Array (POA) Irradiance
$$G_{\text{eff}} = G \cdot \max(0, \cos \theta_{\text{AOI}})$$
where $\theta_{\text{AOI}}$ is the angle of incidence between the solar rays and the tilted panel normal.

### 3. PV Cell Temperature (NOCT Model with Convective Cooling)
$$T_{\text{cell}} = T_{\text{amb}} + \left(\frac{\text{NOCT} - 20}{800}\right) \cdot \left(\frac{G}{1 + \alpha_w \cdot v_{\text{wind}}}\right)$$
where $\text{NOCT} = 45^\circ\text{C}$, $\alpha_w = 0.05 \, \text{s/m}$, and $v_{\text{wind}}$ is wind velocity at 10 meters.

### 4. Theoretical Maximum Power Potential
$$P_{\text{theoretical}} = P_{\text{rated}} \cdot \left(\frac{G_{\text{eff}}}{G_{\text{STC}}}\right) \cdot [1 - \gamma (T_{\text{cell}} - T_{\text{STC}})] \cdot \eta_{\text{inv}}$$
where $P_{\text{rated}} = 3100 \, \text{kW}$, $G_{\text{STC}} = 1000 \, \text{W/m}^2$, $\gamma = 0.004 \, \text{K}^{-1}$, and $\eta_{\text{inv}} = 0.96$.

### 5. Autoencoder Reconstruction Loss
$$\mathcal{L}_{\text{recon}}(x) = \frac{1}{d} \sum_{j=1}^d (x_j - \hat{x}_j)^2$$

### 6. Adaptive Meteorological Thresholding
$$\tau_{\text{yield}}(t) = \tau_{\text{base}} \cdot \left[1.0 + \beta \cdot (1 - K_t) + \delta \cdot C_{\text{total}}\right] \cdot \min\left(1.0, \frac{G}{500}\right)$$
This formula automatically loosens error tolerances during overcast or volatile sky conditions to suppress false alarms, while tightening tolerances under clear skies for sensitive fault detection.

---

## 📊 Empirical Benchmarking Results

Evaluated across the 20% holdout test dataset (843 operating hours):

| Algorithm | $R^2$ Score | MAE (kW) | RMSE (kW) | MAPE (%) | Model Class |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **XGBoost Forecaster** | **0.8260** | **272.11** | **378.87** | **64.96%** | Non-Linear Gradient Boosted Trees |
| **Voting Ensemble (XGB+ET+GB)** | 0.8244 | 275.00 | 380.60 | 66.55% | Multi-Estimator Stacking Ensemble |
| **Random Forest Regressor** | 0.8195 | 275.15 | 385.94 | 66.14% | Bagged Decision Trees |
| **Gradient Boosting Regressor** | 0.8195 | 273.18 | 385.91 | 65.09% | Sequential Boosting |
| **Ridge Regression (Baseline)** | 0.7992 | 297.82 | 407.07 | 71.82% | L2-Regularized Linear Model |

*Unsupervised Reconstruction Autoencoder 95th Percentile Baseline Threshold:* **0.2852**

---

## 🗂️ Project Repository Structure

```
d:\MFCS\
├── data\
│   └── spg.csv                      # Multi-sensor solar generation dataset (4,213 records)
├── models\                          # Serialized trained artifacts
│   ├── forecaster_pipeline.pkl      # Production XGBoost pipeline (3.8 MB)
│   ├── autoencoder_pipeline.pkl     # Deep Autoencoder pipeline (123 KB)
│   ├── benchmark_results.json       # Quantitative performance matrix
│   └── baseline_stats.json          # Calibrated anomaly statistics
├── src\                             # Core modular package
│   ├── __init__.py
│   ├── config.py                    # Constants, ratings, thresholds, states
│   ├── data_loader.py               # Preprocessing, imputation, temporal split
│   ├── feature_engineering.py       # Physics metrics (Kt, POA, NOCT, P_theo)
│   ├── models.py                    # Dual-head architectures & training loops
│   ├── diagnostic_engine.py         # Virtual decoupling & adaptive thresholding
│   ├── explainability.py            # SHAP TreeExplainer & waterfall charts
│   └── weather_api.py               # Open-Meteo REST API & profile simulator
├── tests\
│   ├── __init__.py
│   └── test_pipeline.py             # Complete unit & integration test suite
├── app.py                           # Responsive Streamlit Web Dashboard
├── run_pipeline.py                  # End-to-end model training script
├── README.md                        # Project documentation
└── M_Tech_Project_Report.md         # Comprehensive academic research report
```

---

## 🚀 How to Run the Project

### 1. Requirements
Ensure Python 3.10+ is installed with required packages:
```bash
pip install pandas numpy scipy scikit-learn xgboost shap streamlit plotly requests
```

### 2. Train Models and Generate Artifacts
Run the end-to-end pipeline to preprocess data, derive physics features, train benchmark models, and calibrate the autoencoder:
```bash
python run_pipeline.py
```

### 3. Run Verification Test Suite
Verify that all modules, physics calculations, and diagnostic rules pass tests:
```bash
python tests/test_pipeline.py
```

### 4. Launch the Interactive Web Dashboard
Start the Streamlit dashboard on your local machine:
```bash
streamlit run app.py
```
Open your web browser at `http://localhost:8501` to interact with:
- **Executive Telemetry:** Live actual vs forecast power yield curves and telemetry subplots.
- **Model Benchmarking:** Interactive comparative charts, parity plots, and residual distributions.
- **Virtual Diagnostics:** Adaptive tolerance thresholds, reconstruction error tracking, and automated fault logs.
- **Explainable AI (SHAP):** Local waterfall breakdowns and global feature importance.
- **What-If Scenario Simulator:** Real-time sliders for irradiance, ambient temperature, cloud cover, and fault injection (dust soiling, inverter trip, sensor drift).
- **Live Weather API Feed:** Real-time streaming forecasts for Bhadla, Pavagada, and worldwide solar hubs.
- **Batch CSV Diagnostics:** Upload custom plant logs and export audit reports.
=======
# solar_microgrid_power_forecasting_fault_diagnostics
>>>>>>> 27c3bde317ac3711c707a52db4ee6a5cea6e8f85
