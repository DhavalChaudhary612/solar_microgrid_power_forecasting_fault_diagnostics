"""
Live Weather REST API Integration Module.
Fetches real-time and forecasted atmospheric telemetry from the Open-Meteo REST API
(or generates realistic solar diurnal profiles in offline sandbox environments).
"""
from typing import Dict, Any, List, Optional
import math
import numpy as np
import pandas as pd
import requests

PRESET_LOCATIONS = {
    "Bhadla Solar Park, India": {"lat": 27.5387, "lon": 71.9189, "tilt": 28.0},
    "Pavagada Solar Park, India": {"lat": 14.2810, "lon": 77.4244, "tilt": 14.0},
    "California Desert Sunlight, USA": {"lat": 33.8283, "lon": -115.3917, "tilt": 25.0},
    "Noor Complex, Morocco": {"lat": 30.9986, "lon": -6.8617, "tilt": 30.0},
    "Munich Solar Microgrid, Germany": {"lat": 48.1351, "lon": 11.5820, "tilt": 35.0},
}


def fetch_live_weather(
    latitude: float = 27.5387,
    longitude: float = 71.9189,
    timeout: float = 3.0
) -> Optional[pd.DataFrame]:
    """
    Queries Open-Meteo REST API for live hourly weather parameters.
    Returns cleaned DataFrame formatted for feature engineering and model inference.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "surface_pressure",
            "precipitation",
            "cloud_cover",
            "cloud_cover_low",
            "cloud_cover_mid",
            "cloud_cover_high",
            "shortwave_radiation",
            "wind_speed_10m",
            "wind_direction_10m"
        ],
        "forecast_days": 2,
        "timezone": "auto"
    }

    try:
        response = requests.get(url, params=params, timeout=timeout)
        if response.status_code == 200:
            data = response.json()
            hourly = data.get("hourly", {})
            times = hourly.get("time", [])
            n = len(times)

            df = pd.DataFrame({
                "time": times,
                "temperature_2_m_above_gnd": hourly.get("temperature_2m", [20.0]*n),
                "relative_humidity_2_m_above_gnd": hourly.get("relative_humidity_2m", [50]*n),
                "mean_sea_level_pressure_MSL": hourly.get("surface_pressure", [1013.25]*n),
                "total_precipitation_sfc": hourly.get("precipitation", [0.0]*n),
                "snowfall_amount_sfc": [0.0]*n,
                "total_cloud_cover_sfc": hourly.get("cloud_cover", [20]*n),
                "high_cloud_cover_high_cld_lay": hourly.get("cloud_cover_high", [10]*n),
                "medium_cloud_cover_mid_cld_lay": hourly.get("cloud_cover_mid", [15]*n),
                "low_cloud_cover_low_cld_lay": hourly.get("cloud_cover_low", [15]*n),
                "shortwave_radiation_backwards_sfc": hourly.get("shortwave_radiation", [0.0]*n),
                "wind_speed_10_m_above_gnd": hourly.get("wind_speed_10m", [15.0]*n),
                "wind_direction_10_m_above_gnd": hourly.get("wind_direction_10m", [180.0]*n),
                "wind_speed_80_m_above_gnd": np.array(hourly.get("wind_speed_10m", [15.0]*n)) * 1.15,
                "wind_direction_80_m_above_gnd": hourly.get("wind_direction_10m", [180.0]*n),
                "wind_speed_900_mb": hourly.get("wind_speed_10m", [15.0]*n),
                "wind_direction_900_mb": hourly.get("wind_direction_10m", [180.0]*n),
                "wind_gust_10_m_above_gnd": np.array(hourly.get("wind_speed_10m", [15.0]*n)) * 1.35,
            })

            # Synthesize solar angles based on hour index
            hours = [int(t.split("T")[1].split(":")[0]) for t in times]
            zeniths = []
            aois = []
            azimuths = []
            for h in hours:
                # Approximate solar zenith: minimum at noon (h=12 or 13)
                hour_angle = (h - 12.0) * 15.0
                zenith = min(120.0, max(20.0, 25.0 + 0.6 * (hour_angle**2) / 10.0))
                aoi = max(10.0, zenith - 15.0)
                az = 90.0 + (h / 24.0) * 180.0
                zeniths.append(zenith)
                aois.append(aoi)
                azimuths.append(az)

            df["zenith"] = zeniths
            df["angle_of_incidence"] = aois
            df["azimuth"] = azimuths
            return df
    except Exception:
        pass

    return None


def _wmo_code_to_condition(code: int, is_day: int = 1) -> tuple[str, str]:
    """Maps WMO weather interpretation code to human-readable condition and icon."""
    if code == 0:
        return ("Clear Sky", "☀️" if is_day else "🌙")
    if code in (1, 2):
        return ("Partly Cloudy", "⛅" if is_day else "☁️")
    if code == 3:
        return ("Overcast", "☁️")
    if code in (45, 48):
        return ("Foggy", "🌫️")
    if code in (51, 53, 55, 56, 57):
        return ("Drizzle", "🌦️")
    if code in (61, 63, 65, 66, 67, 80, 81, 82):
        return ("Rain", "🌧️")
    if code in (71, 73, 75, 77, 85, 86):
        return ("Snow", "❄️")
    if code in (95, 96, 99):
        return ("Thunderstorm", "⛈️")
    return ("Clear Sky" if is_day else "Clear Night", "☀️" if is_day else "🌙")


def detect_location_by_ip(timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    """
    Auto-detects the current user's approximate location via IP geolocation.
    """
    providers = [
        ("http://ip-api.com/json/?fields=status,country,regionName,city,lat,lon", "ip-api"),
        ("https://ipwho.is/", "ipwho"),
        ("https://ipapi.co/json/", "ipapi"),
    ]
    for url, kind in providers:
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code != 200:
                continue
            data = resp.json()
            if kind == "ip-api" and data.get("status") == "success":
                return {
                    "city": data.get("city", ""),
                    "region": data.get("regionName", ""),
                    "country": data.get("country", ""),
                    "lat": float(data["lat"]),
                    "lon": float(data["lon"]),
                }
            if kind == "ipwho" and data.get("success", True) and "latitude" in data:
                return {
                    "city": data.get("city", ""),
                    "region": data.get("region", ""),
                    "country": data.get("country", ""),
                    "lat": float(data["latitude"]),
                    "lon": float(data["longitude"]),
                }
            if kind == "ipapi" and "latitude" in data:
                return {
                    "city": data.get("city", ""),
                    "region": data.get("region", ""),
                    "country": data.get("country_name", ""),
                    "lat": float(data["latitude"]),
                    "lon": float(data["longitude"]),
                }
        except Exception:
            continue
    return None


def fetch_realtime_weather_by_coords(
    lat: float,
    lon: float,
    location_label: str = "Local Site",
    timeout: float = 2.5
) -> Optional[Dict[str, Any]]:
    """
    Fetches live current weather metrics from Open-Meteo Current Weather API.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": [
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "is_day",
            "precipitation",
            "weather_code",
            "cloud_cover",
            "wind_speed_10m",
            "shortwave_radiation",
        ],
        "timezone": "auto",
    }
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code == 200:
            cur = resp.json().get("current", {})
            if cur:
                wmo = int(cur.get("weather_code", 0))
                is_day = int(cur.get("is_day", 1))
                cond, icon = _wmo_code_to_condition(wmo, is_day)
                return {
                    "location": location_label,
                    "lat": lat,
                    "lon": lon,
                    "temp": round(float(cur.get("temperature_2m", 25.0)), 1),
                    "humidity": round(float(cur.get("relative_humidity_2m", 50.0)), 0),
                    "condition": cond,
                    "icon": icon,
                    "irradiance": round(float(cur.get("shortwave_radiation", 0.0)), 0),
                    "cloud": round(float(cur.get("cloud_cover", 0.0)), 0),
                    "wind": round(float(cur.get("wind_speed_10m", 0.0)), 1),
                    "is_live": True,
                }
    except Exception:
        pass
    return None


def get_realtime_location_weather() -> Dict[str, Any]:
    """
    Auto-detects the current location and retrieves live real-time weather.
    Falls back cleanly if offline.
    """
    from datetime import datetime
    loc = detect_location_by_ip(timeout=2.0)
    if loc:
        parts = [p for p in [loc.get("city"), loc.get("country")] if p]
        label = ", ".join(parts) if parts else "Current Location"
        live = fetch_realtime_weather_by_coords(loc["lat"], loc["lon"], label, timeout=2.5)
        if live:
            return live

    # Try fallback coordinates (India center) via Open-Meteo if IP geolocation blocked
    fallback_live = fetch_realtime_weather_by_coords(23.0225, 72.5714, "Local Area", timeout=2.0)
    if fallback_live:
        return fallback_live

    # Offline fallback estimate based on local clock
    curr_hour = datetime.now().hour
    if 6 <= curr_hour <= 18:
        solar_frac = math.sin(math.pi * (curr_hour - 6) / 12.0)
        irr = max(0.0, round(850.0 * solar_frac, 0))
        temp = round(22.0 + 9.0 * solar_frac, 1)
        cloud = 18.0
        icon = "☀️" if irr > 400 else "⛅"
        cond = "Sunny Sky" if irr > 400 else "Mild Sunlight"
    else:
        irr = 0.0
        temp = 18.5
        cloud = 12.0
        icon = "🌙"
        cond = "Clear Night"

    return {
        "location": "Local Area",
        "lat": 23.0225,
        "lon": 72.5714,
        "temp": temp,
        "humidity": 48.0,
        "condition": cond,
        "icon": icon,
        "irradiance": irr,
        "cloud": cloud,
        "wind": 9.5,
        "is_live": False,
    }


def get_current_weather_widget_data(location_key: str = "Bhadla Solar Park, India") -> Dict[str, Any]:
    """
    Returns quick snapshot of real-time weather metrics for the top corner widget.
    Falls back gracefully to realistic current-hour estimates if offline.
    """
    from datetime import datetime
    loc_info = PRESET_LOCATIONS.get(location_key, PRESET_LOCATIONS["Bhadla Solar Park, India"])
    now = datetime.now()
    curr_hour = now.hour

    # Try live query first
    try:
        df_live = fetch_live_weather(loc_info["lat"], loc_info["lon"], timeout=2.0)
        if df_live is not None and not df_live.empty:
            row = df_live.iloc[min(curr_hour, len(df_live)-1)]
            temp = float(row.get("temperature_2_m_above_gnd", 26.0))
            cloud = float(row.get("total_cloud_cover_sfc", 15.0))
            irr = float(row.get("shortwave_radiation_backwards_sfc", 650.0))
            wind = float(row.get("wind_speed_10_m_above_gnd", 12.0))
            
            if cloud < 20 and irr > 200:
                cond = "Clear & Sunny"
                icon = "☀️"
            elif cloud < 60:
                cond = "Partly Cloudy"
                icon = "⛅"
            elif irr < 50:
                cond = "Nocturnal / Twilight"
                icon = "🌙"
            else:
                cond = "Overcast Clouds"
                icon = "☁️"

            return {
                "location": location_key.split(",")[0],
                "temp": round(temp, 1),
                "condition": cond,
                "icon": icon,
                "irradiance": round(irr, 0),
                "cloud": round(cloud, 0),
                "wind": round(wind, 1),
                "is_live": True
            }
    except Exception:
        pass

    # High-fidelity realistic estimate based on time of day
    if 6 <= curr_hour <= 18:
        solar_frac = math.sin(math.pi * (curr_hour - 6) / 12.0)
        irr = max(0.0, round(850.0 * solar_frac, 0))
        temp = round(22.0 + 9.0 * solar_frac, 1)
        cloud = 18.0
        icon = "☀️" if irr > 400 else "⛅"
        cond = "Sunny Sky" if irr > 400 else "Mild Sunlight"
    else:
        irr = 0.0
        temp = 18.5
        cloud = 12.0
        icon = "🌙"
        cond = "Clear Night"

    return {
        "location": location_key.split(",")[0],
        "temp": temp,
        "condition": cond,
        "icon": icon,
        "irradiance": irr,
        "cloud": cloud,
        "wind": 9.5,
        "is_live": False
    }



def generate_synthetic_weather_profile(
    n_hours: int = 24,
    cloud_profile: str = "variable"
) -> pd.DataFrame:
    """
    Generates a realistic 24-hour microgrid diurnal weather profile for offline execution and interactive testing.
    """
    hours = np.arange(n_hours)
    # Diurnal solar cycle
    zenith_curve = 90.0 - 68.0 * np.maximum(0.0, np.sin(np.pi * (hours - 6) / 12.0))
    zenith_curve = np.where((hours < 6) | (hours > 18), 110.0, zenith_curve)
    
    aoi_curve = np.maximum(10.0, zenith_curve - 15.0)
    azimuth_curve = 80.0 + (hours / 24.0) * 200.0

    # Solar irradiance
    base_irr = 850.0 * np.maximum(0.0, np.sin(np.pi * (hours - 6) / 12.0))
    
    # Cloud profile
    if cloud_profile == "sunny":
        cloud_total = np.full(n_hours, 5.0)
    elif cloud_profile == "cloudy":
        cloud_total = np.full(n_hours, 75.0)
    else: # variable passing clouds around 13:00 - 15:00
        cloud_total = np.array([
            10, 10, 10, 10, 15, 20, 15, 10, 15, 20, 25, 30,
            70, 85, 75, 40, 25, 20, 15, 10, 10, 10, 10, 10
        ])[:n_hours]

    attenuation = 1.0 - 0.75 * (cloud_total / 100.0)
    irr = base_irr * attenuation

    # Ambient temperature
    temp = 18.0 + 10.0 * np.sin(np.pi * (hours - 8) / 14.0)

    df = pd.DataFrame({
        "time": [f"{h:02d}:00" for h in hours],
        "temperature_2_m_above_gnd": temp,
        "relative_humidity_2_m_above_gnd": np.clip(70.0 - 1.2 * temp, 20.0, 95.0),
        "mean_sea_level_pressure_MSL": np.full(n_hours, 1014.2),
        "total_precipitation_sfc": np.where(cloud_total > 80, 0.4, 0.0),
        "snowfall_amount_sfc": np.zeros(n_hours),
        "total_cloud_cover_sfc": cloud_total,
        "high_cloud_cover_high_cld_lay": cloud_total * 0.4,
        "medium_cloud_cover_mid_cld_lay": cloud_total * 0.35,
        "low_cloud_cover_low_cld_lay": cloud_total * 0.25,
        "shortwave_radiation_backwards_sfc": irr,
        "wind_speed_10_m_above_gnd": 12.0 + 4.0 * np.sin(hours / 3.0),
        "wind_direction_10_m_above_gnd": np.full(n_hours, 210.0),
        "wind_speed_80_m_above_gnd": 15.0 + 4.5 * np.sin(hours / 3.0),
        "wind_direction_80_m_above_gnd": np.full(n_hours, 210.0),
        "wind_speed_900_mb": 14.0 + 4.0 * np.sin(hours / 3.0),
        "wind_direction_900_mb": np.full(n_hours, 210.0),
        "wind_gust_10_m_above_gnd": 18.0 + 5.0 * np.sin(hours / 3.0),
        "angle_of_incidence": aoi_curve,
        "zenith": zenith_curve,
        "azimuth": azimuth_curve
    })

    return df
