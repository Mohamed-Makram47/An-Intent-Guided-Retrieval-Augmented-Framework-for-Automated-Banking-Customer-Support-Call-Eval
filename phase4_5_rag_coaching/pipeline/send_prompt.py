"""
The only file that talks to Llama 4 Scout.

The two judges and the coaching all use ask(), so a change of model or provider is made
here and in config.py. The API key comes from .env.
"""
import json

import httpx

from config import CLOUDFLARE_API_TOKEN, LLM_BASE_URL, LLM_MODEL


def ask(prompt: str, temperature: float, max_tokens: int) -> str:
    response = httpx.post(
        f"{LLM_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"},
        json={
            "model":       LLM_MODEL,
            "messages":    [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens":  max_tokens,
            "response_format": {"type": "json_object"},
        },
        timeout=300,  
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    if not isinstance(content, str):  
        content = json.dumps(content)
    return content.strip()
