"""LLM client access (Claude or OpenAI) and a provider-neutral JSON chat helper.

Callers build OpenAI-style messages (system/user/assistant, text + image_url data URLs); `chat_json` translates
them for Anthropic when the client is Claude.
"""
import json
import re

from app.config import ANTHROPIC_MODEL, LLM_MODEL, anthropic_api_key, llm_provider, openai_api_key

ANTHROPIC_MAX_TOKENS = 16000
JSON_REMINDER = "Respond with a single valid JSON object only: no markdown fences, no prose."


def get_client():
    """Return the configured LLM client (anthropic.Anthropic or openai.OpenAI), or None if no key is set."""
    provider = llm_provider()
    if provider == "anthropic":
        from anthropic import Anthropic

        return Anthropic(api_key=anthropic_api_key())
    if provider == "openai":
        return get_openai_client()
    return None


def get_openai_client():
    key = openai_api_key()
    if not key:
        return None
    from openai import OpenAI

    return OpenAI(api_key=key)


def provider_label(client) -> str:
    if client is None:
        return "none"
    return "Claude" if is_anthropic(client) else "OpenAI"


def is_anthropic(client) -> bool:
    return type(client).__module__.startswith("anthropic")


def parse_json(text: str) -> dict:
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def _to_anthropic_content(content) -> str | list[dict]:
    if isinstance(content, str):
        return content
    blocks = []
    for part in content:
        if part.get("type") == "image_url":
            url = part["image_url"]["url"]
            m = re.match(r"data:(?P<mime>[^;]+);base64,(?P<data>.+)", url, re.DOTALL)
            if m:
                source = {"type": "base64", "media_type": m["mime"], "data": m["data"]}
            else:
                source = {"type": "url", "url": url}
            blocks.append({"type": "image", "source": source})
        else:
            blocks.append({"type": "text", "text": part.get("text", "")})
    return blocks


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """Split OpenAI-style messages into (system prompt, Anthropic messages)."""
    system = [m["content"] for m in messages if m["role"] == "system"]
    converted = [
        {"role": m["role"], "content": _to_anthropic_content(m["content"])} for m in messages if m["role"] != "system"
    ]
    return "\n\n".join([*system, JSON_REMINDER]), converted


def chat_json(client, messages: list[dict], model: str | None = None, temperature: float = 0.3) -> dict:
    if is_anthropic(client):
        system, converted = to_anthropic(messages)
        resp = client.messages.create(
            model=model or ANTHROPIC_MODEL,
            max_tokens=ANTHROPIC_MAX_TOKENS,
            system=system,
            messages=converted,
        )
        if resp.stop_reason == "max_tokens":
            raise ValueError("Claude's response was cut off (max_tokens); try a shorter brief or fewer assets.")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return parse_json(text or "{}")
    resp = client.chat.completions.create(
        model=model or LLM_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=temperature,
    )
    return parse_json(resp.choices[0].message.content or "{}")
