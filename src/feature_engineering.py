"""
Feature Engineering and Physics-Guided Domain Metrics for Solar Power Prediction.
Derives Clear-Sky Index, Plane of Array (POA) effective irradiance, NOCT cell temperature,
theoretical power potential, and atmospheric interaction features.
"""
import numpy as np
import pandas as pd
from src.config import G_SC, G_STC, T_STC, NOCT, GAMMA_TEMP, P_RATED_KW, INVERTER_EFF


def add_physics_features(df: pd.DataFrame, include_lags: bool = True) -> pd.DataFrame:
    """
    Computes physics-guided solar domain features:
      1. Solar geometry & air mass
      2. Clear-Sky Index (Kt)
      3. Plane of Array (POA) effective irradiance
      4. PV cell temperature via NOCT model with wind cooling
      5. Temperature derating factor and theoretical power (P_theoretical)
      6. Multi-layer cloud attenuation index
      7. Temporal lag and trend dynamics
    """
    data = df.copy()

    # 1. Solar Geometry
    zenith = np.clip(data['zenith'], 0.0, 90.0)
    aoi = np.clip(data['angle_of_incidence'], 0.0, 90.0)
    elevation = 90.0 - zenith

    zenith_rad = np.radians(zenith)
    aoi_rad = np.radians(aoi)
    elevation_rad = np.radians(elevation)

    cos_zenith = np.maximum(0.0, np.cos(zenith_rad))
    cos_aoi = np.maximum(0.0, np.cos(aoi_rad))
    sin_elevation = np.maximum(0.0, np.sin(elevation_rad))

    data['solar_elevation'] = elevation
    data['cos_zenith'] = cos_zenith
    data['cos_aoi'] = cos_aoi
    data['sin_elevation'] = sin_elevation

    if 'azimuth' in data.columns:
        azimuth_rad = np.radians(data['azimuth'])
        data['azimuth_sin'] = np.sin(azimuth_rad)
        data['azimuth_cos'] = np.cos(azimuth_rad)

    # 2. Extraterrestrial Radiation & Clear-Sky Index (Kt)
    G = np.maximum(0.0, data['shortwave_radiation_backwards_sfc'])
    G_extra = G_SC * cos_zenith
    data['extraterrestrial_irr'] = G_extra
    data['clear_sky_index_Kt'] = np.where(
        G_extra > 15.0,
        np.clip(G / (G_extra + 1e-5), 0.0, 1.25),
        0.0
    )

    # 3. Plane of Array (POA) Irradiance
    data['effective_irradiance_poa'] = G * cos_aoi

    # 4. Air Mass (Kasten-Young formulation)
    data['air_mass'] = np.where(
        elevation > 1.0,
        1.0 / (cos_zenith + 0.50572 * np.maximum(0.1, 6.07995 + elevation)**(-1.6364)),
        38.0
    )

    # 5. PV Cell Temperature (NOCT thermodynamic model with convective wind cooling)
    T_amb = data['temperature_2_m_above_gnd']
    wind_10m = np.maximum(0.0, data['wind_speed_10_m_above_gnd'])
    T_cell = T_amb + ((NOCT - 20.0) / 800.0) * (G / (1.0 + 0.05 * wind_10m))
    data['cell_temp_noct'] = T_cell

    # 6. Temperature Derating Factor and Theoretical Power Potential
    temp_derate = np.maximum(0.5, 1.0 - GAMMA_TEMP * (T_cell - T_STC))
    data['temp_derate_factor'] = temp_derate

    # Theoretical maximum power under current physical conditions
    data['P_theoretical'] = np.maximum(
        0.0,
        P_RATED_KW * (data['effective_irradiance_poa'] / G_STC) * temp_derate * INVERTER_EFF
    )

    # 7. Cloud Attenuation & Atmospheric Metrics
    low_cld = data.get('low_cloud_cover_low_cld_lay', 0.0)
    mid_cld = data.get('medium_cloud_cover_mid_cld_lay', 0.0)
    high_cld = data.get('high_cloud_cover_high_cld_lay', 0.0)
    data['cloud_weighted_index'] = (0.5 * low_cld + 0.3 * mid_cld + 0.2 * high_cld) / 100.0

    rh = data.get('relative_humidity_2_m_above_gnd', 50.0)
    data['vapor_pressure_deficit'] = np.maximum(0.0, T_amb * (1.0 - rh / 100.0))

    # Physical Cross-Terms (Energy interactions)
    data['poa_x_cloud_transmittance'] = data['effective_irradiance_poa'] * (1.0 - data['cloud_weighted_index'])
    data['poa_x_temp_efficiency'] = data['effective_irradiance_poa'] * data['temp_derate_factor']

    # 8. Diurnal Solar Hour Index
    if 'azimuth' in data.columns:
        day_ids = []
        hour_in_day = []
        c_day = 0
        c_hour = 0
        az = data['azimuth'].values
        for i in range(len(az)):
            if i > 0 and az[i] < az[i-1] - 50:
                c_day += 1
                c_hour = 0
            day_ids.append(c_day)
            hour_in_day.append(c_hour)
            c_hour += 1
        data['hour_in_day'] = hour_in_day
        data['diurnal_sin'] = np.sin(2.0 * np.pi * data['hour_in_day'] / 10.0)
        data['diurnal_cos'] = np.cos(2.0 * np.pi * data['hour_in_day'] / 10.0)

    # 9. Autoregressive Lags & Rolling Dynamics
    if include_lags:
        if 'generated_power_kw' in data.columns:
            data['power_lag1'] = data['generated_power_kw'].shift(1).fillna(0.0)
            data['power_lag2'] = data['generated_power_kw'].shift(2).fillna(0.0)
            data['power_roll_mean3'] = data['power_lag1'].rolling(3, min_periods=1).mean()
        else:
            data['power_lag1'] = data['P_theoretical'].shift(1).fillna(0.0)
            data['power_lag2'] = data['P_theoretical'].shift(2).fillna(0.0)
            data['power_roll_mean3'] = data['power_lag1'].rolling(3, min_periods=1).mean()

        data['irr_lag1'] = G.shift(1).fillna(0.0)
        data['irr_trend'] = G - data['irr_lag1']
        data['irr_roll_mean3'] = G.rolling(3, min_periods=1).mean()
        data['irr_roll_std3'] = G.rolling(3, min_periods=1).std().fillna(0.0)

    return data
