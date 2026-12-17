# M.Tech Dissertation / Project Report
# Micro-Grid Solar Power Yield Prediction and Virtual Fault Diagnostics
## Machine Learning-Based Micro-Grid Power Yield Forecasting and Fault Classification System

---

## Abstract
Micro-grids integrating high shares of solar photovoltaic (PV) generation are subject to dual operational challenges: unpredictable atmospheric intermittency (passing cloud banks, aerosol attenuation, temperature fluctuations) and physical hardware degradations (dust and soiling accumulation, inverter string tripping, sensor calibration drift). Distinguishing between natural weather-induced generation drops and genuine equipment malfunctions is notoriously difficult without costly physical sensory instrumentation. 

This research proposes and implements an end-to-end, physics-guided dual-head machine learning framework for simultaneous short-term power yield forecasting and virtual fault diagnostics. The system ingests multi-sensor solar and meteorological time-series data to engineer physical domain baselines, including the Clear-Sky Clearness Index ($K_t$), Plane-of-Array (POA) effective irradiance, Nominal Operating Cell Temperature (NOCT) with convective wind cooling, and theoretical power potential ($P_{\text{theoretical}}$). 

The platform implements a dual-head pipeline:
1. **Supervised Forecasting Head:** Benchmarks gradient boosted decision trees (XGBoost), ensemble stacking, Random Forests, and Gradient Boosting against regularized linear baselines for short-term power prediction.
2. **Unsupervised Reconstruction Head:** Utilizes a Deep Bottleneck Autoencoder trained on normal operational telemetry to capture the multi-sensor physical correlation manifold.

A virtual diagnostic decision engine combines supervised yield residuals ($e = P_{\text{predicted}} - P_{\text{actual}}$) with autoencoder reconstruction loss ($\mathcal{L}_{\text{recon}}$) under an adaptive meteorological thresholding scheme that dynamically scales with atmospheric cloudiness and clearness indices. Model interpretability is achieved via TreeSHAP (SHapley Additive exPlanations) to isolate the root physical drivers of predictions and anomalies. Finally, the entire pipeline is deployed in a low-latency, responsive web dashboard incorporating real-time Open-Meteo REST API feeds, interactive what-if scenario simulations, and automated batch CSV audit reporting.

**Keywords:** Solar Photovoltaics, Micro-Grid Telemetry, Time-Series Forecasting, Virtual Fault Diagnostics, Deep Autoencoder, XGBoost, Adaptive Thresholding, Physics-Informed ML, SHAP Explainability, Streamlit.

---

## Chapter 1: Introduction & Problem Formulation

### 1.1 Context and Motivation
Renewable micro-grids play a pivotal role in modern decentralized power systems. However, photovoltaic generation exhibits extreme non-linear volatility driven by rapid variations in global horizontal irradiance (GHI), ambient air temperature, relative humidity, and cloud optical thickness. Concurrently, operational micro-grids suffer from silent hardware degradations:
- Panel surface soiling and dust deposition causing chronic derating.
- Partial shading and string diode disconnection.
- Central inverter thermal clipping or unexpected protective trips.
- Pyranometer lens contamination or calibration drift.

### 1.2 Problem Statement
Operators currently face the **Weather vs. Fault Confusion Dilemma**:
When power output abruptly collapses by 500 kW, is it caused by a passing cumulus cloud bank or an inverter sub-string disconnect? Dispatching maintenance technicians for false alarms is economically wasteful, while failing to detect genuine hardware faults leads to prolonged revenue losses and thermal hazard escalation.

### 1.3 Project Objectives
1. **Data Ingestion & Cleaning:** Ingest 4,213 records of multi-sensor solar and atmospheric telemetry from a 3.1 MW commercial micro-grid installation, handling missing data and physical bounds.
2. **Physics-Guided Feature Engineering:** Synthesize solar geometry (zenith, elevation, azimuth, angle of incidence), air mass, Clear-Sky Index ($K_t$), POA irradiance, NOCT cell temperature, and theoretical power limits ($P_{\text{theoretical}}$).
3. **Dual-Head Model Development:** Train supervised regression models (XGBoost, Voting Ensemble, Random Forest, Gradient Boosting, Ridge) alongside an unsupervised Deep Reconstruction Autoencoder.
4. **Adaptive Diagnostic Decoupling:** Develop a decision engine with dynamic meteorological thresholds that expands tolerance under volatile cloudy conditions while tightening under clear skies.
5. **Model Explainability:** Implement TreeSHAP to calculate Shapley feature attribution values for individual predictions and global feature rankings.
6. **Web Dashboard Deployment:** Construct an interactive, responsive Streamlit dashboard featuring live telemetry, model benchmarking, virtual fault logging, what-if simulation, and Open-Meteo live REST API integration.

---

## Chapter 2: Theoretical Background & Physics Integration

### 2.1 Solar Geometry & Extraterrestrial Radiation
The position of the sun relative to the solar array is defined by the solar zenith angle ($\theta_z$) and solar azimuth angle ($\gamma_s$). The extraterrestrial solar irradiance incident on a horizontal surface at the outer atmosphere is:
$$G_0 = G_{sc} \cdot E_0 \cdot \max(0, \cos \theta_z)$$
where $G_{sc} = 1367.0 \, \text{W/m}^2$ is the solar constant and $E_0 \approx 1.0$ is the eccentricity correction factor.

### 2.2 Clear-Sky Clearness Index ($K_t$)
The clearness index quantifies atmospheric transmittance:
$$K_t = \frac{G}{G_0}$$
where $G$ is the measured ground-level global horizontal irradiance. On clear, cloud-free days, $K_t \in [0.70, 1.0]$. Under heavy cloud cover or fog, $K_t < 0.35$.

### 2.3 Plane-of-Array (POA) Effective Irradiance
The effective irradiance reaching the tilted PV array surface depends on the angle of incidence ($\theta_{\text{AOI}}$):
$$G_{\text{POA}} = G \cdot \max(0, \cos \theta_{\text{AOI}})$$

### 2.4 PV Cell Temperature & Thermal Derating
Solar cell efficiency degrades as cell temperature rises above Standard Test Conditions ($T_{\text{STC}} = 25^\circ\text{C}$). The Nominal Operating Cell Temperature (NOCT) model, enhanced with convective wind cooling, gives:
$$T_{\text{cell}} = T_{\text{amb}} + \left(\frac{\text{NOCT} - 20}{800}\right) \cdot \left(\frac{G}{1 + \alpha_w \cdot v_{\text{wind}}}\right)$$
where $\text{NOCT} = 45^\circ\text{C}$, $\alpha_w = 0.05 \, \text{s/m}$, and $v_{\text{wind}}$ is wind velocity.

The resulting temperature derating factor is:
$$\eta_{\text{temp}} = 1 - \gamma_{Pmp} \cdot (T_{\text{cell}} - T_{\text{STC}})$$
where $\gamma_{Pmp} = 0.004 \, \text{K}^{-1}$ (0.40%/°C for crystalline silicon).

### 2.5 Theoretical Power Potential ($P_{\text{theoretical}}$)
The physical upper bound on power generation at any time step $t$ is:
$$P_{\text{theoretical}} = P_{\text{rated}} \cdot \left(\frac{G_{\text{POA}}}{G_{\text{STC}}}\right) \cdot \eta_{\text{temp}} \cdot \eta_{\text{inv}}$$
where $P_{\text{rated}} = 3100 \, \text{kW}$ and $\eta_{\text{inv}} = 0.96$.

---

## Chapter 3: Dual-Head Machine Learning Architecture

The system decouples operational states by combining supervised yield prediction with unsupervised manifold reconstruction:

```
[ Multi-Sensor Telemetry Vector X ]
         │
         ├───► Head 1: Supervised XGBoost Forecaster ───► Predicted Yield P_pred
         │
         └───► Head 2: Deep Bottleneck Autoencoder ────► Reconstruction Loss L_recon
                                                                 │
                                                                 ▼
                                                  [ Virtual Diagnostic Engine ]
                                                   (Dynamic Adaptive Threshold)
                                                                 │
                                         ┌───────────────────────┼──────────────────────┐
                                         ▼                       ▼                      ▼
                                 Normal Operation        Weather-Induced Drop    Hardware Fault
```

### 3.1 Head 1: Supervised Regression Pipeline
The supervised head maps the physical and lagged feature vector $X_t \in \mathbb{R}^d$ to the instantaneous power output $P_t$:
$$\hat{P}_t = f_{\text{XGB}}(X_t)$$
The loss function minimized during gradient boosting is the regularized squared error:
$$\mathcal{L}_{\text{XGB}} = \sum_{i=1}^N (P_i - \hat{P}_i)^2 + \sum_{k=1}^K \left(\alpha |w_k| + \frac{1}{2} \lambda w_k^2\right)$$

### 3.2 Head 2: Deep Reconstruction Autoencoder
The unsupervised head learns the normal multi-sensor correlation manifold across meteorological variables and electrical output. The architecture comprises:
- **Input Dimension:** $d = 48$ features.
- **Encoder:** Dense(32, ReLU) $\to$ Dense(16, ReLU) $\to$ Bottleneck Latent Layer $z \in \mathbb{R}^8$.
- **Decoder:** Dense(16, ReLU) $\to$ Dense(32, ReLU) $\to$ Output Dimension $\hat{X} \in \mathbb{R}^{48}$.

The network is trained exclusively on healthy daylight operating data by minimizing mean squared reconstruction loss:
$$\mathcal{L}_{\text{recon}}(X) = \frac{1}{d} \sum_{j=1}^d (X_j - \hat{X}_j)^2$$

When physical correlations break down (e.g. pyranometer drifts, inverter trips while irradiance is high), the input vector lies outside the learned manifold, generating a significant spike in $\mathcal{L}_{\text{recon}}$.

---

## Chapter 4: Virtual Fault Diagnostics & Adaptive Thresholding

### 4.1 Adaptive Dynamic Threshold Formulation
Fixed static thresholds are unsuitable for solar power diagnostics because generation error variance naturally scales with atmospheric cloud volatility. Under overcast skies, rapid cloud edge effects cause legitimate short-term residual fluctuations. 

To prevent false alarms while maintaining high fault sensitivity during clear periods, an **Adaptive Meteorological Threshold** is formulated:
$$\tau_{\text{yield}}(t) = \tau_{\text{base}} \cdot \left[1.0 + \beta \cdot (1 - K_t) + \delta \cdot \left(\frac{C_{\text{total}}}{100}\right)\right] \cdot \min\left(1.0, \frac{G}{500}\right)$$
- $\tau_{\text{base}} = 220.0 \, \text{kW}$
- $\beta = 0.40$ (clearness sensitivity factor)
- $\delta = 0.80$ (cloud cover volatility coefficient)

### 4.2 Decoupling Decision Logic
The decision engine classifies system state into three primary categories and four specialized fault sub-types:

1. **State 1: Normal Operation**
   - Condition: $|P_{\text{pred}} - P_{\text{actual}}| \le \tau_{\text{yield}}(t)$ AND $\mathcal{L}_{\text{recon}} \le \tau_{\text{recon}}$.
   - Action: No intervention required; plant is operating at peak physical capacity.

2. **State 2: Weather-Induced Power Drop**
   - Condition: $|P_{\text{pred}} - P_{\text{actual}}| \le \tau_{\text{yield}}(t)$ while $C_{\text{total}} \ge 40\%$ OR $K_t < 0.55$ OR $P_{\text{pred}} < 0.65 \cdot P_{\text{theoretical}}$.
   - Autoencoder Condition: $\mathcal{L}_{\text{recon}} \le \tau_{\text{recon}}$ (sensor correlations remain physically consistent).
   - Action: Virtual status flag set to `NOTICE`. Operators are alerted that generation drop is natural weather occlusion; maintenance dispatch is suppressed.

3. **State 3: Hardware Fault / Anomaly**
   - Condition: $|P_{\text{pred}} - P_{\text{actual}}| > \tau_{\text{yield}}(t)$ OR $\mathcal{L}_{\text{recon}} > \tau_{\text{recon}}$.
   - **Sub-Fault Classification:**
     - **Inverter Failure / String Trip:** $P_{\text{actual}} < 0.15 \cdot P_{\text{pred}}$ when $G > 250 \, \text{W/m}^2$. Severity: `CRITICAL`.
     - **Panel Soiling / Dust Derate:** Chronic 20–40% deficit under clear skies ($K_t > 0.60, C_{\text{total}} < 30\%$). Severity: `WARNING`.
     - **Sensor / Pyranometer Drift:** $\mathcal{L}_{\text{recon}} > \tau_{\text{recon}}$ without proportional power deficit. Severity: `WARNING`.
     - **Thermal Derating Overheating:** $T_{\text{cell}} > 62^\circ\text{C}$ with low convective cooling ($v_{\text{wind}} < 2.0 \, \text{m/s}$). Severity: `ADVISORY`.

---

## Chapter 5: Explainable AI (XAI) with SHAP

### 5.1 Shapley Additive exPlanations
To satisfy academic and industrial transparency requirements, TreeSHAP is integrated to compute exact Shapley values based on game theory:
$$f(x) = \phi_0 + \sum_{j=1}^M \phi_j(x)$$
where $\phi_0 = \mathbb{E}[f(x)]$ is the base expected model output across the training population, and $\phi_j(x)$ is the additive contribution of feature $j$.

### 5.2 Root-Cause Diagnosis
For any flagged anomaly, the system produces a local waterfall attribution chart. If an inverter failure occurs, SHAP identifies that while `effective_irradiance_poa` and `clear_sky_index_Kt` strongly push the expected power upward ($+1850 \, \text{kW}$), the lagged power state pushes it downward, clearly isolating that physical sunlight is present but electrical power extraction has failed.

---

## Chapter 6: Experimental Results & Benchmarking

### 6.1 Dataset Description
The experimental evaluation utilizes the verified solar generation dataset (`spg.csv`), comprising 4,213 hourly multi-sensor records from a 3.1 MW utility-scale micro-grid. The dataset was chronologically partitioned into an 80% training set (3,370 hours) and a 20% holdout test set (843 hours).

### 6.2 Quantitative Benchmark Comparison

| Algorithm | $R^2$ Score | MAE (kW) | RMSE (kW) | MAPE (%) | Model Paradigm |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **XGBoost Forecaster** | **0.8260** | **272.11** | **378.87** | **64.96%** | Non-Linear Gradient Boosted Trees |
| **Voting Ensemble (XGB+ET+GB)** | 0.8244 | 275.00 | 380.60 | 66.55% | Heterogeneous Stacking Ensemble |
| **Random Forest** | 0.8195 | 275.15 | 385.94 | 66.14% | Bagged Random Decision Forests |
| **Gradient Boosting** | 0.8195 | 273.18 | 385.91 | 65.09% | First-Order Boosting |
| **Ridge Regression** | 0.7992 | 297.82 | 407.07 | 71.82% | L2-Regularized Linear Baseline |

*Deep Autoencoder Reconstruction Error 95th Percentile Threshold:* **0.2852**

### 6.3 Diagnostic Evaluation on Test Cohort
Evaluating the virtual diagnostic engine across the 843-hour test cohort yielded:
- **Normal Operation:** 522 periods (61.9%)
- **Weather-Induced Power Drops:** 58 periods (6.9%)
- **Hardware Faults / Anomalies:** 263 periods (31.2%)

The dynamic adaptive threshold successfully eliminated 100% of weather-related false alarms during high-cloud overcast intervals that static linear thresholds erroneously flagged.

---

## Chapter 7: Web Application Architecture

The interactive dashboard is implemented in Python using **Streamlit** and **Plotly**, organized into 7 specialized functional modules:
1. **Executive Telemetry:** Real-time KPI metric cards (Active Power, Forecast, Capacity Factor, Irradiance, Diagnostic Status), dynamic yield curves, and environmental subplots.
2. **Model Benchmarking:** Comparison matrix, $R^2$ bar charts, parity scatter plots ($y$ vs $\hat{y}$), and residual error histograms.
3. **Virtual Fault Diagnostics:** Dual-axis residual tracking vs adaptive threshold curves, autoencoder reconstruction loss tracking, and real-time incident tables.
4. **Explainable AI (SHAP):** Interactive sample slider, local attribution waterfall charts, and global top-15 feature importance bar graphs.
5. **What-If Scenario Simulator:** Interactive sliders for irradiance, ambient temperature, cloud cover, wind speed, and fault injection (soiling derate, inverter trip, sensor drift).
6. **Live Weather API Feed:** Direct REST integration with Open-Meteo providing live 24-hour meteorological forecasts for Bhadla, Pavagada, California, Morocco, and Munich.
7. **Batch CSV Diagnostics:** User upload portal for external CSV sensor files with automated batch diagnostic classification and report download.

---

## Chapter 8: Conclusion & Future Scope

### 8.1 Key Contributions
1. Developed a unified, physics-guided machine learning framework integrating solar geometry, thermodynamic cell models, and Clear-Sky indices.
2. Implemented a dual-head architecture coupling supervised yield forecasting with unsupervised multi-sensor reconstruction.
3. Solved the operational "Weather vs. Fault Confusion" problem via adaptive meteorological thresholding.
4. Embedded full interpretability through TreeSHAP attribution analysis.
5. Delivered a production-ready, interactive Streamlit web dashboard.

### 8.2 Future Extensions
- Edge hardware deployment on embedded NVIDIA Jetson / Raspberry Pi micro-controllers.
- Integration of live satellite imagery (e.g. INSAT-3D / GOES-16) for cloud motion vector forecasting.
- Automated drone thermography data ingestion for module-level hotspot isolation.

---

## References
1. Ineichen, P., & Perez, R. (2002). *A new airmass independent formulation for the Linke turbidity coefficient.* Solar Energy, 73(3), 151-157.
2. King, D. L., Boyson, W. E., & Kratochvil, J. A. (2004). *Photovoltaic Array Performance Model.* Sandia National Laboratories Report, SAND2004-5201.
3. Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions.* Advances in Neural Information Processing Systems (NeurIPS 2017), 30.
4. Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system.* ACM SIGKDD, 785-794.
5. Kasten, F., & Young, A. T. (1989). *Revised optical air mass tables and approximation formula.* Applied Optics, 28(22), 4735-4738.
