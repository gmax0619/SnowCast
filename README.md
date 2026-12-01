# SnowForecastingApp
A simple app that uses a locally hosted LLM to provide a detailed forecast for snow conditions in Colorado's major mountain passes.
or
A local-first mountain snow forecasting dashboard built with **Python**, **Streamlit**, and a **local LLM (Llama 3.2 via Ollama)**. 

Unlike hype-driven consumer snow apps that emphasize single outlier model runs without context, this tool pairs deterministic meteorological calculations with 30 years of historical station data—using a lightweight local language model strictly as an objective forecaster analyst.

---

## Key Features

* **Forecast Spread Over Single-Number Hype:** Compares a conservative 10:1 baseline against temperature-adjusted Snow-to-Liquid Ratio (SLR) estimates using live 7-day hourly data from the **National Weather Service (NWS)** at Berthoud Pass's summit elevation (`11,307 ft`).
* **Snow Quality & Wind Transport Metrics:** Maps active storm temperatures to empirical SLR tiers (separating dry "champagne powder" from dense base-builders) and flags peak ridge wind speeds for cross-loading risk.
* **30-Year Historical SNOTEL Context:** Queries 30 years of daily Snow Water Equivalent (SWE) records from **USDA NRCS SNOTEL Station #335 (Berthoud Summit)** to rank incoming storm moisture by historical percentile for the exact calendar week.
* **Hallucination-Free Local AI Briefing:** Feeds a compact, structured JSON summary into a local **Llama 3.2 (`1b`)** model via Ollama (`localhost:11434`) to generate a 3-bullet backcountry briefing—with an automatic rule-based meteorological fallback if the local LLM is offline.

---

## Architecture

The project separates deterministic physics and data processing from natural-language generation across three modular files:

```text
berthoud_snow_app/
├── data_engine.py        # Fetches NWS hourly forecasts + 30-yr NRCS SNOTEL SWE & computes SLR
├── llm_analyst.py        # Sends compact JSON stats to local Ollama (Llama 3.2) with offline fallback
└── app.py                # Streamlit + Plotly interactive dashboard
```

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Forecast & History** | `requests`, `pandas`, `numpy` | Pulls NWS gridpoint hourly forecasts (`api.weather.gov`) and 30-year daily SWE CSVs (`wcc.sc.egov.usda.gov`). |
| **Local AI Synthesis** | **Ollama** (`llama3.2:1b`) | Translates structured summary JSON into plain-English takeaways at low temperature (`0.2`) to prevent invented figures. |
| **Frontend UI** | **Streamlit**, **Plotly** | Renders KPI cards, hourly snowfall comparison bars, and a 30-year historical SWE boxplot overlay. |

---

## Getting Started

### 1. Prerequisites
* **Python 3.10+**
* **Ollama** installed and running locally with Llama 3.2 pulled:
  ```bash
  ollama pull llama3.2:1b
  ```

### 2. Install Dependencies
```bash
python -m pip install streamlit pandas numpy requests plotly
```

### 3. Run the Dashboard
Navigate to the project directory and launch the Streamlit server:
```bash
python -m streamlit run app.py
```
The dashboard will open automatically at `http://localhost:8501`.

---

##  Roadmap & Future Ideas
* [ ] Add live current-season cumulative SWE curve overlaid against the 30-year SNOTEL median and 10th/90th percentile bands.
* [ ] Expand location selector to additional Colorado mountain passes and SNOTEL stations (e.g., Loveland Pass, Wolf Creek, Rabbit Ears).
* [ ] Integrate CAIC (Colorado Avalanche Information Center) zone summaries alongside wind-loading metrics.
