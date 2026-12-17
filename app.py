"""
Solar Microgrid Power Forecasting & Virtual Fault Diagnostics
Interactive Web Application for M.Tech Engineering Project.
"""
import sys
import os
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components
import joblib

# Setup path resolution to support running from any directory
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (
    RAW_DATA_PATH,
    FORECASTER_PATH,
    AUTOENCODER_PATH,
    BENCHMARK_PATH,
    BASELINE_STATS_PATH,
    STATE_NORMAL,
    STATE_WEATHER_DROP,
    STATE_HARDWARE_FAULT,
    FAULT_INVERTER,
    FAULT_SOILING,
    FAULT_SENSOR_DRIFT,
    FAULT_THERMAL,
    P_RATED_KW,
)
from src.data_loader import load_raw_data, split_train_test
from src.feature_engineering import add_physics_features
from src.diagnostic_engine import VirtualDiagnosticEngine
from src.explainability import ModelExplainer
from src.weather_api import get_realtime_location_weather
from src.history_manager import (
    save_diagnostic_run,
    load_history_index,
    load_diagnostic_run,
    delete_diagnostic_run,
    clear_all_history
)

# Streamlit Page Configuration
st.set_page_config(
    page_title="Solar Microgrid Diagnostics",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State Variables to persist data across tab switches
if "diagnosed_data" not in st.session_state:
    st.session_state["diagnosed_data"] = None
if "data_source_name" not in st.session_state:
    st.session_state["data_source_name"] = None
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0

# Beautiful Modern UI Styling (Completely hides deploy button, clean glassmorphic cards, clear readability)
st.markdown("""
<style>
    /* 1. HIDE ALL STREAMLIT DEPLOY & TOOLBAR CLUTTER */
    .stDeployButton, [data-testid="stToolbarActions"], [data-testid="stHeader"] .stButton {
        display: none !important;
        visibility: hidden !important;
    }
    #MainMenu {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    header {background: transparent !important;}

    /* 2. BASE THEME */
    .main {
        background-color: #0b0f19;
        color: #f1f5f9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* 3. TOP HEADER & WEATHER CORNER BAR */
    .header-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: linear-gradient(135deg, #131c31 0%, #0f172a 100%);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 16px 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    .header-title-box h1 {
        font-size: 22px;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-title-box p {
        font-size: 13px;
        color: #94a3b8;
        margin: 3px 0 0 0;
    }

    /* Real-Time Weather Corner Widget */
    .weather-corner-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 10px;
        padding: 10px 16px;
        display: flex;
        align-items: center;
        gap: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    .weather-temp {
        font-size: 20px;
        font-weight: 700;
        color: #38bdf8;
    }
    .weather-info {
        font-size: 11px;
        color: #cbd5e1;
        line-height: 1.3;
    }

    /* 4. CLEAN METRIC CARDS */
    .stat-card {
        background: #131d33;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }
    .stat-label {
        font-size: 12px;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stat-value {
        font-size: 26px;
        font-weight: 700;
        margin-top: 4px;
    }
    .stat-sub {
        font-size: 12px;
        color: #64748b;
        margin-top: 2px;
    }

    /* 5. ACTIONABLE CHECKLIST BOXES */
    .action-box {
        background: #111a2e;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-left: 4px solid #3b82f6;
        font-size: 13px;
    }
    .action-box-red {
        border-left-color: #ef4444;
        background: rgba(239, 68, 68, 0.08);
    }
    .action-box-yellow {
        border-left-color: #f59e0b;
        background: rgba(245, 158, 11, 0.08);
    }
    .action-box-green {
        border-left-color: #10b981;
        background: rgba(16, 185, 129, 0.08);
    }

    /* 6. PILLS & STATUS BADGES */
    .pill-green {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid #059669;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 12px;
    }
    .pill-yellow {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid #d97706;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 12px;
    }
    .pill-red {
        background: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid #dc2626;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 12px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_system_models():
    """Loads pre-trained pipelines, data baselines, and models."""
    df_raw = load_raw_data()
    df_eng = add_physics_features(df_raw, include_lags=True)
    _, test_df = split_train_test(df_eng, test_ratio=0.20, time_ordered=True)
    
    forecaster = joblib.load(FORECASTER_PATH)
    autoencoder = joblib.load(AUTOENCODER_PATH)

    with open(BENCHMARK_PATH, "r") as f:
        benchmarks = json.load(f)

    with open(BASELINE_STATS_PATH, "r") as f:
        baseline_stats = json.load(f)

    diag_engine = VirtualDiagnosticEngine(
        base_yield_threshold=220.0,
        autoencoder_threshold=autoencoder.baseline_threshold,
        recon_mean=autoencoder.loss_mean,
        recon_std=autoencoder.loss_std
    )

    feature_cols = [c for c in test_df.columns if c not in ['generated_power_kw', 'time']]
    explainer = ModelExplainer(forecaster, test_df[feature_cols])

    return {
        "df_raw": df_raw,
        "df_eng": df_eng,
        "test_df": test_df,
        "feature_cols": feature_cols,
        "forecaster": forecaster,
        "autoencoder": autoencoder,
        "benchmarks": benchmarks,
        "baseline_stats": baseline_stats,
        "diag_engine": diag_engine,
        "explainer": explainer
    }


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_local_weather():
    """Caches auto-detected location & real-time weather for 5 minutes."""
    return get_realtime_location_weather()


def run_diagnosis_pipeline(
    raw_input_df: pd.DataFrame,
    source_name: str,
    forecaster,
    autoencoder,
    diag_engine
) -> pd.DataFrame:
    """Runs physics feature engineering, forecasting, autoencoder loss, and diagnostic decoupling."""
    df_proc = add_physics_features(raw_input_df, include_lags=True)
    p_pred = forecaster.predict(df_proc)
    p_actual = df_proc['generated_power_kw'].values if 'generated_power_kw' in df_proc.columns else p_pred
    recon_losses, _ = autoencoder.compute_reconstruction_loss(df_proc, power_series=pd.Series(p_actual))
    diag_results = diag_engine.diagnose_batch(df_proc, p_actual, p_pred, recon_losses)

    df_proc['predicted_power_kw'] = np.round(p_pred, 2)
    df_proc['actual_power_kw'] = np.round(p_actual, 2)
    df_proc['diagnostic_state'] = diag_results['state']
    df_proc['fault_type'] = diag_results['sub_fault']
    df_proc['severity'] = diag_results['severity']
    df_proc['residual_kw'] = diag_results['residual']
    df_proc['adaptive_threshold_kw'] = diag_results['adaptive_threshold']
    df_proc['recon_loss'] = diag_results['recon_loss']
    df_proc['explanation'] = diag_results['explanation']

    st.session_state["data_source_name"] = source_name
    st.session_state["diagnosed_data"] = df_proc
    save_diagnostic_run(source_name, df_proc)
    return df_proc


def render_realtime_header(weather_data: dict):
    """
    Renders the top header bar with a live real-time ticking clock and
    auto-detected current location weather widget in the top-right corner.
    """
    initial_json = json.dumps(weather_data)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: transparent;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #f1f5f9;
            overflow: hidden;
        }}
        .header-container {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            background: linear-gradient(135deg, #131c31 0%, #0f172a 100%);
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 14px 22px;
            height: 98px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
        }}
        .title-box h1 {{
            font-size: 21px;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: -0.4px;
            line-height: 1.25;
        }}
        .title-box p {{
            font-size: 13px;
            color: #94a3b8;
            margin-top: 4px;
        }}
        .rt-widget {{
            display: flex;
            align-items: center;
            gap: 14px;
            background: rgba(15, 23, 42, 0.78);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 10px;
            padding: 10px 15px;
            min-width: 390px;
            max-width: 500px;
        }}
        .clock-block {{
            display: flex;
            flex-direction: column;
            align-items: flex-end;
            padding-right: 14px;
            border-right: 1px solid rgba(148, 163, 184, 0.2);
            white-space: nowrap;
        }}
        .clock-time {{
            font-size: 18px;
            font-weight: 700;
            color: #f8fafc;
            font-variant-numeric: tabular-nums;
            letter-spacing: 0.3px;
        }}
        .clock-date {{
            font-size: 11px;
            color: #94a3b8;
            margin-top: 2px;
        }}
        .weather-block {{
            display: flex;
            align-items: center;
            gap: 10px;
            flex: 1;
        }}
        .w-icon {{
            font-size: 26px;
            line-height: 1;
        }}
        .w-details {{
            display: flex;
            flex-direction: column;
            flex: 1;
            min-width: 0;
        }}
        .w-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }}
        .w-temp-cond {{
            display: flex;
            align-items: baseline;
            gap: 6px;
        }}
        .w-temp {{
            font-size: 18px;
            font-weight: 700;
            color: #38bdf8;
        }}
        .w-cond {{
            font-size: 12px;
            color: #e2e8f0;
            font-weight: 500;
            white-space: nowrap;
        }}
        .w-actions {{
            display: flex;
            align-items: center;
            gap: 4px;
        }}
        .icon-btn {{
            background: rgba(30, 41, 59, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.25);
            color: #cbd5e1;
            border-radius: 6px;
            padding: 2px 6px;
            font-size: 11px;
            cursor: pointer;
            transition: all 0.15s ease;
        }}
        .icon-btn:hover {{
            border-color: #38bdf8;
            color: #38bdf8;
        }}
        .w-loc {{
            font-size: 11px;
            color: #cbd5e1;
            margin-top: 2px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .w-metrics {{
            font-size: 10.5px;
            color: #94a3b8;
            margin-top: 2px;
            white-space: nowrap;
        }}
        .live-dot {{
            display: inline-block;
            width: 6px;
            height: 6px;
            background: #10b981;
            border-radius: 50%;
            margin-right: 4px;
            box-shadow: 0 0 6px #10b981;
            vertical-align: middle;
        }}
        .search-mode {{
            display: none;
            align-items: center;
            gap: 6px;
            width: 100%;
        }}
        .search-input {{
            flex: 1;
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 6px;
            color: #f8fafc;
            padding: 6px 10px;
            font-size: 12px;
            outline: none;
        }}
        .search-input:focus {{
            border-color: #38bdf8;
        }}
        .search-go {{
            background: #2563eb;
            color: #fff;
            border: none;
            border-radius: 6px;
            padding: 6px 10px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
        }}
        .search-go:hover {{ background: #1d4ed8; }}
    </style>
    </head>
    <body>
    <div class="header-container">
        <div class="title-box">
            <h1>☀️ Solar Microgrid Power & Fault Diagnostics</h1>
            <p>Short-Term Power Yield Forecasting & Virtual Fault Detection</p>
        </div>

        <div class="rt-widget">
            <div class="clock-block">
                <div class="clock-time" id="clockTime">--:--:--</div>
                <div class="clock-date" id="clockDate">---, -- --- ----</div>
            </div>

            <div class="weather-block" id="weatherDisplay">
                <div class="w-icon" id="wIcon">{weather_data['icon']}</div>
                <div class="w-details">
                    <div class="w-top">
                        <div class="w-temp-cond">
                            <span class="w-temp" id="wTemp">{weather_data['temp']}°C</span>
                            <span class="w-cond" id="wCond">{weather_data['condition']}</span>
                        </div>
                        <div class="w-actions">
                            <button class="icon-btn" id="gpsBtn" title="Use Live GPS Location">📍</button>
                            <button class="icon-btn" id="searchToggleBtn" title="Change City">🔍</button>
                        </div>
                    </div>
                    <div class="w-loc" id="wLoc">
                        <span class="live-dot" id="liveDot"></span><span id="locText">{weather_data['location']}</span>
                    </div>
                    <div class="w-metrics" id="wMetrics">
                        ☀️ <span id="wIrr">{weather_data['irradiance']:.0f}</span> W/m² • ☁️ <span id="wCloud">{weather_data['cloud']:.0f}</span>% • 💨 <span id="wWind">{weather_data['wind']:.1f}</span> km/h
                    </div>
                </div>
            </div>

            <div class="search-mode" id="searchPanel">
                <input type="text" class="search-input" id="cityInput" placeholder="Enter city (e.g. Pune, Delhi)..." />
                <button class="search-go" id="cityGoBtn">Set</button>
                <button class="icon-btn" id="cityCancelBtn" title="Cancel">✕</button>
            </div>
        </div>
    </div>

    <script>
        const initialData = {initial_json};

        // 1. Live Real-Time Clock & Date
        function updateClock() {{
            const now = new Date();
            const timeStr = now.toLocaleTimeString([], {{ hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true }});
            const dateStr = now.toLocaleDateString([], {{ weekday: 'short', day: '2-digit', month: 'short', year: 'numeric' }});
            document.getElementById('clockTime').textContent = timeStr;
            document.getElementById('clockDate').textContent = dateStr;
        }}
        updateClock();
        setInterval(updateClock, 1000);

        // 2. WMO Code mapper
        function mapWmo(code, isDay) {{
            if (code === 0) return ["Clear Sky", isDay ? "☀️" : "🌙"];
            if (code === 1 || code === 2) return ["Partly Cloudy", isDay ? "⛅" : "☁️"];
            if (code === 3) return ["Overcast", "☁️"];
            if (code === 45 || code === 48) return ["Foggy", "🌫️"];
            if (code >= 51 && code <= 57) return ["Drizzle", "🌦️"];
            if ((code >= 61 && code <= 67) || (code >= 80 && code <= 82)) return ["Rain", "🌧️"];
            if ((code >= 71 && code <= 77) || code === 85 || code === 86) return ["Snow", "❄️"];
            if (code >= 95) return ["Thunderstorm", "⛈️"];
            return [isDay ? "Clear Sky" : "Clear Night", isDay ? "☀️" : "🌙"];
        }}

        function applyWeatherUI(w) {{
            document.getElementById('wIcon').textContent = w.icon;
            document.getElementById('wTemp').textContent = w.temp.toFixed(1) + "°C";
            document.getElementById('wCond').textContent = w.condition;
            document.getElementById('locText').textContent = w.location;
            document.getElementById('wIrr').textContent = Math.round(w.irradiance);
            document.getElementById('wCloud').textContent = Math.round(w.cloud);
            document.getElementById('wWind').textContent = w.wind.toFixed(1);
            document.getElementById('liveDot').style.background = w.is_live ? "#10b981" : "#f59e0b";
        }}

        async function fetchWeatherCoords(lat, lon, label) {{
            try {{
                const url = `https://api.open-meteo.com/v1/forecast?latitude=${{lat}}&longitude=${{lon}}&current=temperature_2m,relative_humidity_2m,is_day,weather_code,cloud_cover,wind_speed_10m,shortwave_radiation&timezone=auto`;
                const res = await fetch(url);
                if (!res.ok) return;
                const json = await res.json();
                const cur = json.current;
                if (!cur) return;
                const [cond, icon] = mapWmo(cur.weather_code, cur.is_day);
                const wObj = {{
                    location: label,
                    lat: lat,
                    lon: lon,
                    temp: cur.temperature_2m,
                    condition: cond,
                    icon: icon,
                    irradiance: cur.shortwave_radiation || 0,
                    cloud: cur.cloud_cover || 0,
                    wind: cur.wind_speed_10m || 0,
                    is_live: true
                }};
                applyWeatherUI(wObj);
                localStorage.setItem('mfcs_weather_loc', JSON.stringify({{ lat, lon, label }}));
            }} catch (e) {{
                // Keep server-provided fallback silently
            }}
        }}

        // 3. Toggle Search Mode
        const weatherDisplay = document.getElementById('weatherDisplay');
        const searchPanel = document.getElementById('searchPanel');
        const cityInput = document.getElementById('cityInput');

        document.getElementById('searchToggleBtn').addEventListener('click', () => {{
            weatherDisplay.style.display = 'none';
            searchPanel.style.display = 'flex';
            cityInput.focus();
        }});

        document.getElementById('cityCancelBtn').addEventListener('click', () => {{
            searchPanel.style.display = 'none';
            weatherDisplay.style.display = 'flex';
        }});

        async function searchCity() {{
            const q = cityInput.value.trim();
            if (!q) return;
            try {{
                const res = await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${{encodeURIComponent(q)}}&count=1&language=en&format=json`);
                const data = await res.json();
                if (data.results && data.results.length > 0) {{
                    const place = data.results[0];
                    const label = place.country ? `${{place.name}}, ${{place.country}}` : place.name;
                    await fetchWeatherCoords(place.latitude, place.longitude, label);
                }}
            }} catch (e) {{}}
            searchPanel.style.display = 'none';
            weatherDisplay.style.display = 'flex';
        }}

        document.getElementById('cityGoBtn').addEventListener('click', searchCity);
        cityInput.addEventListener('keydown', (e) => {{
            if (e.key === 'Enter') searchCity();
            if (e.key === 'Escape') {{
                searchPanel.style.display = 'none';
                weatherDisplay.style.display = 'flex';
            }}
        }});

        // 4. Live GPS Geolocation button
        document.getElementById('gpsBtn').addEventListener('click', () => {{
            if (!navigator.geolocation) return;
            document.getElementById('locText').textContent = "Locating...";
            navigator.geolocation.getCurrentPosition(async (pos) => {{
                const lat = pos.coords.latitude;
                const lon = pos.coords.longitude;
                let label = "Current Location";
                try {{
                    const geoRes = await fetch(`https://api.bigdatacloud.net/data/reverse-geocode-client?latitude=${{lat}}&longitude=${{lon}}&localityLanguage=en`);
                    const geoJson = await geoRes.json();
                    const city = geoJson.city || geoJson.locality || geoJson.principalSubdivision;
                    const country = geoJson.countryName;
                    if (city && country) label = `${{city}}, ${{country}}`;
                    else if (city) label = city;
                }} catch (e) {{}}
                await fetchWeatherCoords(lat, lon, label);
            }}, () => {{
                document.getElementById('locText').textContent = initialData.location;
            }});
        }});

        // 5. Auto-refresh saved or detected location every 5 minutes
        const savedLoc = localStorage.getItem('mfcs_weather_loc');
        if (savedLoc) {{
            try {{
                const parsed = JSON.parse(savedLoc);
                fetchWeatherCoords(parsed.lat, parsed.lon, parsed.label);
            }} catch (e) {{}}
        }} else if (initialData.lat && initialData.lon) {{
            fetchWeatherCoords(initialData.lat, initialData.lon, initialData.location);
        }}

        setInterval(() => {{
            const locStr = localStorage.getItem('mfcs_weather_loc');
            if (locStr) {{
                const p = JSON.parse(locStr);
                fetchWeatherCoords(p.lat, p.lon, p.label);
            }} else if (initialData.lat && initialData.lon) {{
                fetchWeatherCoords(initialData.lat, initialData.lon, initialData.location);
            }}
        }}, 300000);
    </script>
    </body>
    </html>
    """
    components.html(html_code, height=112)


def main():
    # Load models
    try:
        models = load_system_models()
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return

    forecaster = models["forecaster"]
    autoencoder = models["autoencoder"]
    diag_engine = models["diag_engine"]
    test_df = models["test_df"]
    feature_cols = models["feature_cols"]

    # 1. Fetch auto-detected real-time location & weather for top corner widget
    weather_data = get_cached_local_weather()

    # 2. Render Top Header with Live Real-Time Clock & Auto-Location Weather Widget
    render_realtime_header(weather_data)

    # 3. Clean, Streamlined Sidebar Navigation (No extra options or clutter)
    st.sidebar.markdown("### 🧭 Menu")
    nav_choice = st.sidebar.radio(
        "Select View:",
        [
            "📁 Diagnose Solar Data",
            "🎛️ Scenario Simulator",
            "📈 AI Model Accuracy & Insights",
            "📜 Diagnosis History"
        ],
        index=0
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("Microgrid Capacity: **3,100 kW (3.1 MW)**")

    # =========================================================================
    # OPTION 1: DIAGNOSE SOLAR DATA (Persistent State Across All Tabs)
    # =========================================================================
    if nav_choice == "📁 Diagnose Solar Data":
        st.subheader("📁 Upload Microgrid Telemetry & View Instant Diagnosis")
        st.caption("Upload your plant's sensor CSV file to isolate real hardware faults from normal weather-induced drops.")

        # Upload or Quick Test Row
        c_up1, c_up2 = st.columns([3, 2])
        with c_up1:
            uploaded_file = st.file_uploader(
                "Upload Plant Telemetry CSV File",
                type=["csv"],
                key=f"uploader_{st.session_state['uploader_key']}",
                help="Accepts solar CSV records with irradiance, temperature, cloud cover, and power."
            )
        with c_up2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                use_test_csv = st.button("🧪 Load 7-Day Test CSV", type="secondary", help="Includes clear skies, clouds, soiling, and inverter trips.")
            with col_b2:
                reset_btn = st.button("🔄 Reset / Clear", type="secondary", help="Clear current session to upload new data.")

        # Handle reset
        if reset_btn:
            st.session_state["diagnosed_data"] = None
            st.session_state["data_source_name"] = None
            st.session_state["uploader_key"] += 1
            st.rerun()

        # Handle dataset loading
        test_csv_path = BASE_DIR / "test_sample_microgrid.csv"

        if uploaded_file is not None and st.session_state["data_source_name"] != uploaded_file.name:
            try:
                raw_input_df = pd.read_csv(uploaded_file)
                with st.spinner("Diagnosing uploaded telemetry..."):
                    run_diagnosis_pipeline(raw_input_df, uploaded_file.name, forecaster, autoencoder, diag_engine)
                st.rerun()
            except Exception as e:
                st.error(f"Error parsing uploaded file: {e}")

        elif use_test_csv and test_csv_path.exists():
            with st.spinner("Diagnosing 7-day test scenario dataset..."):
                raw_input_df = pd.read_csv(test_csv_path)
                run_diagnosis_pipeline(raw_input_df, "7-Day Injected Anomaly Test Dataset", forecaster, autoencoder, diag_engine)
            st.rerun()

        # PERSISTENT DISPLAY: Shows data whenever available in session_state!
        if st.session_state["diagnosed_data"] is not None:
            res_df = st.session_state["diagnosed_data"]
            source_lbl = st.session_state.get("data_source_name", "Active Data")

            st.markdown("---")
            st.markdown(f"### 🔍 Diagnosis Results: **{source_lbl}**")

            total_h = len(res_df)
            norm_cnt = int((res_df['diagnostic_state'] == STATE_NORMAL).sum())
            weather_cnt = int((res_df['diagnostic_state'] == STATE_WEATHER_DROP).sum())
            fault_cnt = int((res_df['diagnostic_state'] == STATE_HARDWARE_FAULT).sum())
            health_pct = round((norm_cnt / max(1, total_h)) * 100, 1)

            # 3 BIG SIMPLE CARDS (Easily Understandable)
            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">Plant Health Score</div>
                    <div class="stat-value" style="color: #38bdf8;">{health_pct}%</div>
                    <div class="stat-sub">{total_h} operating hours analyzed</div>
                </div>
                """, unsafe_allow_html=True)

            with sc2:
                pct = (norm_cnt / total_h) * 100
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">🟢 Healthy Operation</div>
                    <div class="stat-value" style="color: #34d399;">{norm_cnt} hrs</div>
                    <div class="stat-sub">{pct:.1f}% operating at full yield</div>
                </div>
                """, unsafe_allow_html=True)

            with sc3:
                pct = (weather_cnt / total_h) * 100
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">🟡 Weather Cloud Drops</div>
                    <div class="stat-value" style="color: #fbbf24;">{weather_cnt} hrs</div>
                    <div class="stat-sub">{pct:.1f}% natural clouds (NO repair needed)</div>
                </div>
                """, unsafe_allow_html=True)

            with sc4:
                pct = (fault_cnt / total_h) * 100
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">🔴 Hardware Faults</div>
                    <div class="stat-value" style="color: #f87171;">{fault_cnt} hrs</div>
                    <div class="stat-sub">{pct:.1f}% genuine equipment issues</div>
                </div>
                """, unsafe_allow_html=True)

            # ACTIONABLE MAINTENANCE SUMMARY (Plain-English)
            st.markdown("#### 🛠️ Actionable Maintenance Checklist")
            if fault_cnt == 0:
                st.markdown("""
                <div class="action-box action-box-green">
                    ✅ <b>Zero Hardware Faults Detected:</b> All inverters, strings, and pyranometers are functioning within normal operational specifications.
                </div>
                """, unsafe_allow_html=True)
            else:
                # Group by sub-faults
                fault_summary = res_df[res_df['diagnostic_state'] == STATE_HARDWARE_FAULT]['fault_type'].value_counts()
                for f_name, f_occur in fault_summary.items():
                    if "Inverter" in f_name:
                        st.markdown(f"""
                        <div class="action-box action-box-red">
                            🚨 <b>Critical Inverter Trip / Disconnect Detected ({f_occur} hours):</b> Power plummeted by >85% during high solar irradiance. <br>
                            <b>Recommended Action:</b> Inspect central inverter trip log, check string DC fuses, and restart inverter sub-arrays.
                        </div>
                        """, unsafe_allow_html=True)
                    elif "Soiling" in f_name:
                        st.markdown(f"""
                        <div class="action-box action-box-yellow">
                            ⚠️ <b>Panel Surface Soiling / Dust Accumulation ({f_occur} hours):</b> Generation is 20-40% below clear-sky baseline. <br>
                            <b>Recommended Action:</b> Schedule automated robotic water cleaning or manual spray wash across affected arrays.
                        </div>
                        """, unsafe_allow_html=True)
                    elif "Sensor Drift" in f_name:
                        st.markdown(f"""
                        <div class="action-box action-box-yellow">
                            ℹ️ <b>Pyranometer / Telemetry Sensor Drift ({f_occur} hours):</b> Autoencoder detected multi-sensor physical correlation divergence. <br>
                            <b>Recommended Action:</b> Clean optical glass on pyranometer and verify calibration coefficient against local weather station.
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="action-box action-box-yellow">
                            ⚠️ <b>{f_name} ({f_occur} hours):</b> Output deviation exceeded adaptive meteorological threshold. <br>
                            <b>Recommended Action:</b> Perform on-site inspection of DC combiner boxes.
                        </div>
                        """, unsafe_allow_html=True)

            if weather_cnt > 0:
                st.markdown(f"""
                <div class="action-box action-box-yellow">
                    ☁️ <b>Weather-Induced Drops ({weather_cnt} hours):</b> The system decoupled passing clouds and atmospheric attenuation. <b>No maintenance crew dispatch is required for these periods.</b>
                </div>
                """, unsafe_allow_html=True)

            # INTERACTIVE POWER TRACKING CHART
            st.markdown("#### 📈 Interactive Power Yield & Anomaly Timeline")
            t_axis = np.arange(len(res_df))

            fig_p = go.Figure()
            fig_p.add_trace(go.Scatter(
                x=t_axis, y=res_df['actual_power_kw'],
                mode='lines', name='Actual Power Generated (kW)',
                line=dict(color='#38bdf8', width=2.5)
            ))
            fig_p.add_trace(go.Scatter(
                x=t_axis, y=res_df['predicted_power_kw'],
                mode='lines', name='Expected Forecast (kW)',
                line=dict(color='#34d399', width=2, dash='dash')
            ))
            fig_p.add_trace(go.Scatter(
                x=t_axis, y=res_df['P_theoretical'],
                mode='lines', name='Theoretical Max Limit (kW)',
                line=dict(color='#fbbf24', width=1.5, dash='dot')
            ))

            # Hardware fault markers
            f_idx = res_df[res_df['diagnostic_state'] == STATE_HARDWARE_FAULT].index.tolist()
            if f_idx:
                fig_p.add_trace(go.Scatter(
                    x=f_idx, y=res_df['actual_power_kw'].iloc[f_idx],
                    mode='markers', name='Hardware Fault Trigger',
                    marker=dict(color='#f43f5e', size=8, symbol='x')
                ))

            # Weather drop markers
            w_idx = res_df[res_df['diagnostic_state'] == STATE_WEATHER_DROP].index.tolist()
            if w_idx:
                fig_p.add_trace(go.Scatter(
                    x=w_idx, y=res_df['actual_power_kw'].iloc[w_idx],
                    mode='markers', name='Weather Cloud Occlusion',
                    marker=dict(color='#f59e0b', size=6, symbol='circle-open')
                ))

            fig_p.update_layout(
                template="plotly_dark",
                height=420,
                xaxis_title="Time Period (Operating Hours)",
                yaxis_title="Power (kW)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=30, b=20)
            )
            st.plotly_chart(fig_p, use_container_width=True)

            # FILTERABLE DIAGNOSIS LOG TABLE
            st.markdown("#### 📋 Detailed Hour-by-Hour Diagnostic Records")
            f_col1, f_col2 = st.columns([2, 3])
            with f_col1:
                filter_choice = st.selectbox(
                    "Filter Records:",
                    ["Show All Records", "Hardware Faults Only", "Weather Drops Only", "Healthy Operation Only"]
                )

            if filter_choice == "Hardware Faults Only":
                tbl_df = res_df[res_df['diagnostic_state'] == STATE_HARDWARE_FAULT]
            elif filter_choice == "Weather Drops Only":
                tbl_df = res_df[res_df['diagnostic_state'] == STATE_WEATHER_DROP]
            elif filter_choice == "Healthy Operation Only":
                tbl_df = res_df[res_df['diagnostic_state'] == STATE_NORMAL]
            else:
                tbl_df = res_df

            show_cols = ['actual_power_kw', 'predicted_power_kw', 'diagnostic_state', 'fault_type', 'severity', 'residual_kw', 'explanation']
            st.dataframe(tbl_df[show_cols].head(80), use_container_width=True)

            # Download CSV
            csv_data = res_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Full Diagnosed Report (CSV)",
                data=csv_data,
                file_name=f"diagnosed_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv"
            )

        else:
            st.info("👆 Upload your solar CSV file above or click **'🧪 Load 7-Day Test CSV'** to see the instant diagnosis!")

    # =========================================================================
    # OPTION 2: WHAT-IF SCENARIO SIMULATOR
    # =========================================================================
    elif nav_choice == "🎛️ Scenario Simulator":
        st.subheader("🎛️ Interactive What-If Scenario Simulator")
        st.caption("Adjust environmental conditions and inject hardware faults to see how the system isolates causes in real-time.")

        sim_c1, sim_c2 = st.columns(2)
        with sim_c1:
            st.markdown("##### 1. Environmental Controls")
            s_irr = st.slider("Solar Irradiance (W/m²)", 0.0, 1000.0, 750.0, step=25.0)
            s_temp = st.slider("Ambient Temperature (°C)", -5.0, 45.0, 28.0, step=1.0)
            s_cloud = st.slider("Cloud Cover (%)", 0.0, 100.0, 10.0, step=5.0)
            s_wind = st.slider("Wind Speed (m/s)", 0.5, 25.0, 4.0, step=0.5)

        with sim_c2:
            st.markdown("##### 2. Fault Injection")
            fault_mode = st.selectbox(
                "Simulated Condition:",
                [
                    "Clean & Healthy Operation",
                    "Panel Soiling / Dust Accumulation (35% loss)",
                    "Inverter String Trip (90% drop)",
                    "Pyranometer Sensor Drift (+50% reading)"
                ]
            )

        # Physics derivations
        zenith = 35.0
        aoi = 20.0
        cos_zenith = np.cos(np.radians(zenith))
        cos_aoi = np.cos(np.radians(aoi))
        g_extra = 1367.0 * cos_zenith
        reported_irr = s_irr * 1.5 if "Sensor Drift" in fault_mode else s_irr
        kt = np.clip(reported_irr / (g_extra + 1e-4), 0.0, 1.25)
        poa = reported_irr * cos_aoi
        t_cell = s_temp + ((45.0 - 20.0) / 800.0) * (reported_irr / (1.0 + 0.05 * s_wind))
        temp_derate = np.maximum(0.5, 1.0 - 0.004 * (t_cell - 25.0))
        p_theo = np.maximum(0.0, P_RATED_KW * (poa / 1000.0) * temp_derate * 0.96)

        nominal_p = p_theo * 0.94
        if "Inverter" in fault_mode:
            actual_p = nominal_p * 0.10
        elif "Soiling" in fault_mode:
            actual_p = nominal_p * 0.65
        else:
            actual_p = nominal_p

        sim_row = pd.DataFrame([{
            "temperature_2_m_above_gnd": s_temp,
            "relative_humidity_2_m_above_gnd": 50.0,
            "mean_sea_level_pressure_MSL": 1013.25,
            "total_precipitation_sfc": 0.0,
            "snowfall_amount_sfc": 0.0,
            "total_cloud_cover_sfc": s_cloud,
            "high_cloud_cover_high_cld_lay": s_cloud * 0.3,
            "medium_cloud_cover_mid_cld_lay": s_cloud * 0.4,
            "low_cloud_cover_low_cld_lay": s_cloud * 0.3,
            "shortwave_radiation_backwards_sfc": reported_irr,
            "wind_speed_10_m_above_gnd": s_wind,
            "wind_direction_10_m_above_gnd": 180.0,
            "wind_speed_80_m_above_gnd": s_wind * 1.15,
            "wind_direction_80_m_above_gnd": 180.0,
            "wind_speed_900_mb": s_wind * 1.1,
            "wind_direction_900_mb": 180.0,
            "wind_gust_10_m_above_gnd": s_wind * 1.35,
            "angle_of_incidence": aoi,
            "zenith": zenith,
            "azimuth": 180.0,
            "solar_elevation": 90.0 - zenith,
            "cos_zenith": cos_zenith,
            "cos_aoi": cos_aoi,
            "sin_elevation": np.sin(np.radians(90.0 - zenith)),
            "extraterrestrial_irr": g_extra,
            "clear_sky_index_Kt": kt,
            "effective_irradiance_poa": poa,
            "air_mass": 1.2,
            "cell_temp_noct": t_cell,
            "temp_derate_factor": temp_derate,
            "P_theoretical": p_theo,
            "cloud_weighted_index": s_cloud / 100.0,
            "vapor_pressure_deficit": s_temp * 0.5,
            "poa_x_cloud_transmittance": poa * (1.0 - s_cloud / 100.0),
            "poa_x_temp_efficiency": poa * temp_derate,
            "hour_in_day": 5,
            "diurnal_sin": 1.0,
            "diurnal_cos": 0.0,
            "power_lag1": nominal_p,
            "power_lag2": nominal_p,
            "power_roll_mean3": nominal_p,
            "irr_lag1": reported_irr,
            "irr_trend": 0.0,
            "irr_roll_mean3": reported_irr,
            "irr_roll_std3": 0.0
        }])

        pred_p = forecaster.predict(sim_row)[0]
        recon_loss, _ = autoencoder.compute_reconstruction_loss(sim_row, power_series=pd.Series([actual_p]))

        diagnosis = diag_engine.diagnose_instant(
            p_actual=actual_p,
            p_predicted=pred_p,
            p_theoretical=p_theo,
            recon_loss=recon_loss[0],
            irradiance=reported_irr,
            cloud_total=s_cloud,
            clear_sky_index=kt,
            cell_temp=t_cell,
            wind_speed=s_wind
        )

        st.markdown("---")
        st.markdown("#### 🔬 Simulator Diagnostic Output")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Power", f"{pred_p:.1f} kW")
        r2.metric("Observed Yield", f"{actual_p:.1f} kW")
        r3.metric("Yield Residual", f"{diagnosis['residual']:+.1f} kW")
        r4.metric("Dynamic Tolerance", f"{diagnosis['adaptive_threshold']:.1f} kW")

        if diagnosis['state'] == STATE_NORMAL:
            st.success(f"✅ **{diagnosis['state']}** — {diagnosis['sub_fault']}\n\n{diagnosis['explanation']}")
        elif diagnosis['state'] == STATE_WEATHER_DROP:
            st.warning(f"⚠️ **{diagnosis['state']}** — {diagnosis['sub_fault']}\n\n{diagnosis['explanation']}")
        else:
            st.error(f"❌ **{diagnosis['state']}** — {diagnosis['sub_fault']} (Severity: {diagnosis['severity']})\n\n{diagnosis['explanation']}")

    # =========================================================================
    # OPTION 3: AI MODEL ACCURACY & INSIGHTS (Merged Benchmarking + SHAP)
    # =========================================================================
    elif nav_choice == "📈 AI Model Accuracy & Insights":
        st.subheader("📈 Machine Learning Performance & Explainability (SHAP)")
        st.caption("Benchmarking candidate regression algorithms and understanding sensor importance.")

        benchmarks = models["benchmarks"]
        bench_df = pd.DataFrame(benchmarks).T.reset_index()
        bench_df.columns = ["Algorithm", "R² Score", "MAE (kW)", "RMSE (kW)", "MAPE (%)"]
        bench_df = bench_df.sort_values(by="R² Score", ascending=False).reset_index(drop=True)

        m_col1, m_col2 = st.columns([3, 2])
        with m_col1:
            st.markdown("##### Model Accuracy Benchmark")
            st.dataframe(
                bench_df.style.highlight_max(subset=["R² Score"], color="#065f46")
                .highlight_min(subset=["MAE (kW)", "RMSE (kW)"], color="#065f46"),
                use_container_width=True
            )
        with m_col2:
            st.markdown("##### R² Score Comparison")
            fig_r2 = px.bar(
                bench_df, x="Algorithm", y="R² Score", color="R² Score",
                color_continuous_scale="Viridis", text="R² Score", template="plotly_dark"
            )
            fig_r2.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig_r2.update_layout(yaxis_range=[0.75, 0.95], height=240, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_r2, use_container_width=True)

        st.markdown("---")
        st.markdown("##### 💡 What Features Drive the Model's Predictions? (SHAP Analysis)")
        explainer = models["explainer"]
        with st.spinner("Computing global feature importance..."):
            global_imp = explainer.compute_global_importance(test_df[feature_cols], n_samples=150)

        fig_glob = px.bar(
            global_imp.head(10),
            x="mean_abs_shap",
            y="feature",
            orientation='h',
            title="Top 10 Influential Physical Features",
            labels={'mean_abs_shap': 'Mean Impact on Power (kW)', 'feature': 'Physical Metric'},
            template="plotly_dark"
        )
        fig_glob.update_layout(yaxis_autorange="reversed", height=320, margin=dict(l=20, r=20, t=35, b=10))
        st.plotly_chart(fig_glob, use_container_width=True)

    # =========================================================================
    # OPTION 4: DIAGNOSIS HISTORY (Survives Browser / Server Restarts)
    # =========================================================================
    elif nav_choice == "📜 Diagnosis History":
        st.subheader("📜 Saved Diagnostic History")
        st.caption("All previous diagnosis runs are saved to persistent disk and will remain here even if you close the website.")

        history_records = load_history_index()

        col_h1, col_h2 = st.columns([4, 1])
        with col_h1:
            st.markdown(f"Total Saved Sessions: **{len(history_records)}**")
        with col_h2:
            if history_records:
                if st.button("🗑️ Clear All History", type="secondary"):
                    clear_all_history()
                    st.success("All history cleared.")
                    st.rerun()

        if not history_records:
            st.info("No saved history yet! Upload a CSV file or run a test in the **'📁 Diagnose Solar Data'** tab to create your first saved session.")
        else:
            for idx, rec in enumerate(history_records):
                with st.expander(f"📁 Run #{idx+1} — {rec['source_name']} ({rec['timestamp']}) | Health: {rec['health_score']}%", expanded=(idx == 0)):
                    hc1, hc2, hc3, hc4 = st.columns(4)
                    hc1.metric("Health Score", f"{rec['health_score']}%")
                    hc2.metric("Healthy Hours", f"{rec['normal_count']}")
                    hc3.metric("Weather Drops", f"{rec['weather_count']}")
                    hc4.metric("Hardware Faults", f"{rec['fault_count']}")

                    if rec.get("sub_faults"):
                        st.markdown("**Fault Breakdown:** " + ", ".join([f"{k}: {v}" for k, v in rec["sub_faults"].items()]))

                    col_act1, col_act2 = st.columns([2, 2])
                    with col_act1:
                        if st.button(f"📂 Restore this Run to Active View", key=f"restore_{rec['run_id']}"):
                            loaded_df = load_diagnostic_run(rec['run_id'])
                            if loaded_df is not None:
                                st.session_state["diagnosed_data"] = loaded_df
                                st.session_state["data_source_name"] = f"Restored History: {rec['source_name']}"
                                st.success("Run restored! Switch to '📁 Diagnose Solar Data' to view charts and details.")
                    with col_act2:
                        if st.button(f"🗑️ Delete this Record", key=f"del_{rec['run_id']}"):
                            delete_diagnostic_run(rec['run_id'])
                            st.rerun()


if __name__ == "__main__":
    main()
