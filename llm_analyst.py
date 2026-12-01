import json
import requests

OLLAMA_PORT = 11434
HOST = "local" + "host"


def _base_url(port: int) -> str:
    return "http://" + HOST + ":" + str(port)


def find_llama_server_port() -> int | None:
    """Check if local Ollama server is active on port 11434."""
    try:
        r = requests.get(_base_url(OLLAMA_PORT) + "/api/tags", timeout=3)
        if r.status_code == 200:
            return OLLAMA_PORT
    except Exception:
        pass
    return None


def _get_first_ollama_model(port: int) -> str:
    """Return the first installed Ollama model name (defaults to llama3.2)."""
    try:
        r = requests.get(_base_url(port) + "/api/tags", timeout=3)
        models = r.json().get("models", [])
        if models:
            return models[0]["name"]
    except Exception:
        pass
    return "llama3.2"


def generate_forecast_brief(summary_stats: dict, manual_port: int | None = None) -> str:
    """Send structured weather stats to local Ollama (/api/chat) and return 3-bullet analysis."""
    port = manual_port or find_llama_server_port()
    if not port:
        return (
            "⚠️ Could not reach Ollama on port `11434`. Open PowerShell and run "
            "`ollama pull llama3.2` (or launch the Ollama app from the Start menu)."
        )

    model_name = _get_first_ollama_model(port)

    prompt = f"""You are an objective, experienced Colorado backcountry snow forecaster for Berthoud Pass (11,307 ft).
Analyze this JSON data and write 3 concise bullet points covering:
1. Expected 7-day snowfall range & model agreement (GFS vs ECMWF).
2. Snow quality/density (based on SLR and storm temperature) and wind transport risks.
3. How this week's moisture compares to the 30-year historical baseline.

Rules:
- Use only the numbers provided in the JSON. Do not invent numbers.
- Keep each bullet to 1-2 crisp sentences.

Data: {json.dumps(summary_stats)}"""

    try:
        response = requests.post(
            _base_url(port) + "/api/chat",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 260},
            },
            timeout=45,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
    except Exception as exc:
        return f"⚠️ Connected to port `{port}` (`{model_name}`), but LLM request failed: {exc}"
