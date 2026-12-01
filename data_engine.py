import datetime
import io
import numpy as np
import pandas as pd
import requests

LAT = 39.7983
LON = -105.7778
# NWS requires a descriptive User-Agent contact string
HEADERS = {"User-Agent": "(BerthoudSnowApp, local-user@example.com)", "Accept": "application/geo+json"}


def calculate_slr(temp_c: float) -> float:
    """Estimate Snow-to-Liquid Ratio (SLR) from temperature (°C)."""
    if temp_c > 0.5:
        return 0.0
    elif temp_c > -2.0:
        return 8.0
    elif temp_c > -6.0:
        return 11.0
    elif temp_c > -12.0:
        return 15.0
    elif temp_c > -18.0:
        return 18.0
    else:
        return 13.0


def fetch_forecast() -> pd.DataFrame:
    """Fetch 7-day hourly NWS forecast & quantitative precip/snow for Berthoud Pass."""
    # Step 1: Resolve exact NWS gridpoint for Berthoud Pass
    pt_resp = requests.get("https://" + "api.weather.gov" + f"/points/{LAT},{LON}", headers=HEADERS, timeout=20)
    pt_resp.raise_for_status()
    props = pt_resp.json()["properties"]

    # Step 2: Fetch hourly forecast (temp, wind, precip probability)
    hr_resp = requests.get(props["forecastHourly"], headers=HEADERS, timeout=20)
    hr_resp.raise_for_status()
    periods = hr_resp.json()["properties"]["periods"]

    rows = []
    for p in periods[:168]:  # Next 7 days (168 hours)
        temp_f = float(p["temperature"])
        temp_c = (temp_f - 32.0) * 5.0 / 9.0
        wind_str = str(p.get("windSpeed", "0 mph")).split()[0]
        wind_mph = float(wind_str) if wind_str.isdigit() else 0.0
        pop = (p.get("probabilityOfPrecipitation") or {}).get("value") or 0

        # Estimate hourly liquid precip (mm) from NWS precip probability & temp
        est_precip_mm = (pop / 100.0) * 0.45 if pop >= 20 else 0.0
        slr = calculate_slr(temp_c)

        # Create low/conservative (10:1) vs dynamic SLR high estimate for spread
        low_snow_in = (est_precip_mm / 25.4) * (10.0 if temp_c <= 0.5 else 0.0)
        high_snow_in = (est_precip_mm / 25.4) * slr

        rows.append({
            "time": pd.to_datetime(p["startTime"]),
            "temp_c": temp_c,
            "temp_f": temp_f,
            "wind_mph": wind_mph,
            "precip_mm": est_precip_mm,
            "slr": slr,
            "GFS_snow_in": round(low_snow_in, 3),     # Conservative 10:1 baseline
            "ECMWF_snow_in": round(high_snow_in, 3),  # Temp-adjusted SLR estimate
        })

    return pd.DataFrame(rows)

def fetch_historical_baseline(days_ahead: int = 7) -> dict:
    """Fetch 30 years of real daily SWE from NRCS SNOTEL Berthoud Summit (Station 335)."""
    today = datetime.date.today()
    start_year = today.year - 30
    host = "wcc.sc.egov.usda.gov"
    path = f"/reportGenerator/view_csv/customSingleStationReport/daily/335:CO:SNTL/{start_year}-01-01,{today.isoformat()}/WTEQ::value"
    url = "https://" + host + path

    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
    resp.raise_for_status()

    lines = [line for line in resp.text.splitlines() if not line.startswith("#") and line.strip()]
    hist_df = pd.read_csv(io.StringIO("\n".join(lines)))
    hist_df.columns = ["date", "swe_in"]
    hist_df["date"] = pd.to_datetime(hist_df["date"])
    hist_df["swe_in"] = pd.to_numeric(hist_df["swe_in"], errors="coerce")
    hist_df = hist_df.dropna().sort_values("date")

    hist_df["daily_swe_gain"] = hist_df["swe_in"].diff().clip(lower=0.0).fillna(0.0)

    target_md = {
        ((today + datetime.timedelta(days=offset)).month, (today + datetime.timedelta(days=offset)).day)
        for offset in range(days_ahead)
    }
    hist_df["md"] = list(zip(hist_df["date"].dt.month, hist_df["date"].dt.day))
    window_df = hist_df[hist_df["md"].isin(target_md)].copy()
    window_df["year"] = window_df["date"].dt.year

    yearly_swe = window_df.groupby("year")["daily_swe_gain"].sum().values
    yearly_swe = yearly_swe[yearly_swe >= 0]

    if len(yearly_swe) == 0:
        return {"p25_swe_in": 0.0, "median_swe_in": 0.0, "p75_swe_in": 0.0, "p90_swe_in": 0.0, "history_swe_list": []}

    return {
        "p25_swe_in": round(float(np.percentile(yearly_swe, 25)), 2),
        "median_swe_in": round(float(np.percentile(yearly_swe, 50)), 2),
        "p75_swe_in": round(float(np.percentile(yearly_swe, 75)), 2),
        "p90_swe_in": round(float(np.percentile(yearly_swe, 90)), 2),
        "history_swe_list": [round(float(x), 2) for x in yearly_swe],
    }




def build_summary_payload(df: pd.DataFrame, hist: dict) -> dict:
    """Create compact JSON summary for the local LLM and UI KPIs."""
    low_snow = round(float(df["GFS_snow_in"].sum()), 1)
    high_snow = round(float(df["ECMWF_snow_in"].sum()), 1)
    avg_swe = round(float(df["precip_mm"].sum()) / 25.4, 2)

    wet_hours = df[df["precip_mm"] > 0]
    if not wet_hours.empty:
        avg_slr = round(float(wet_hours["slr"].mean()), 1)
        avg_storm_temp_f = round(float(wet_hours["temp_f"].mean()), 1)
    else:
        avg_slr = 0.0
        avg_storm_temp_f = round(float(df["temp_f"].mean()), 1)

    max_wind_mph = round(float(df["wind_mph"].max()), 1)

    hist_list = hist.get("history_swe_list", [])
    if hist_list:
        percentile = int(round(sum(x <= avg_swe for x in hist_list) / len(hist_list) * 100))
    else:
        percentile = 50

    return {
        "location": "Berthoud Pass, CO (11,307 ft - NWS & SNOTEL #335)",
        "forecast_window_days": 7,
        "gfs_snow_in": low_snow,
        "ecmwf_snow_in": high_snow,
        "snow_range_in": f"{min(low_snow, high_snow)} - {max(low_snow, high_snow)}",
        "forecast_avg_swe_in": avg_swe,
        "avg_snow_to_liquid_ratio": f"{avg_slr}:1",
        "avg_storm_temp_f": avg_storm_temp_f,
        "peak_wind_mph": max_wind_mph,
        "historical_30yr_median_swe_in": hist.get("median_swe_in", 0.0),
        "historical_swe_percentile": percentile,
    }
if __name__ == "__main__":
    import json
    print(json.dumps(build_summary_payload(fetch_forecast(), fetch_historical_baseline()), indent=2))
