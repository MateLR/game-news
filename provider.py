from pathlib import Path
import os, json, time
import httpx
from benchmark import setting_from_file

ROOT = Path(__file__).resolve().parent
MODEL = "deepseek/deepseek-v4.1-flash-1214"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def chat(messages, limit=400, **kwargs):
    env = Path(os.getenv("NEWS_ENV", ROOT / ".env"))
    key = os.getenv("WAVESPEED_API_KEY") or setting_from_file(env, "WAVESPEED_API_KEY")
    if not key:
        raise RuntimeError("Заполните WAVESPEED_API_KEY в .env")
    start = time.perf_counter()
    response = httpx.post("https://llm.wavespeed.ai/v1/chat/completions",
                          headers={"Authorization": "Bearer " + key}, timeout=90,
                          json=dict(model=MODEL, messages=messages, temperature=0,
                                    reasoning_effort="none", max_tokens=limit, **kwargs))
    if response.is_error:
        raise RuntimeError(f"WaveSpeed HTTP {response.status_code}")
    data = response.json()
    usage = data["usage"]
    return data["choices"][0]["message"], dict(
        seconds=round(time.perf_counter()-start, 4), model=data.get("model", MODEL),
        tokens=usage["total_tokens"], input=usage["prompt_tokens"], output=usage["completion_tokens"])
