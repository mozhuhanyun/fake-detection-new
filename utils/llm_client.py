"""Support Qwen, OpenAI-compatible providers and an offline simulator."""
import json
import re
import time
from config import (
    API_KEY,
    API_PROVIDER,
    API_TIMEOUT_SECONDS,
    FAST_AGENT_MODE,
    FAST_MAX_OUTPUT_TOKENS,
    LLM_RETRY_ATTEMPTS,
    MODEL_NAME,
    RETRY_BASE_SLEEP_SECONDS,
    TEMPERATURE,
)
from utils.evaluation import normalize_label


FAST_JSON_INSTRUCTION = """
Fast mode: Return strict JSON only, without Markdown or commentary. Include at most two items per array. Keep each explanation within 35 words. Do not repeat the claim."""


def call_llm(system_prompt: str, user_message: str, retry=None) -> dict:
    """Submit a request and return a parsed JSON object."""
    if API_PROVIDER == "mock":
        return _call_mock(system_prompt, user_message)

    if retry is None:
        retry = LLM_RETRY_ATTEMPTS

    if not API_KEY:
        raise ValueError(
            "Set QWEN_API_KEY or DASHSCOPE_API_KEY for Qwen, OPENAI_API_KEY for OpenAI-compatible inference, or LLM_PROVIDER=mock for a demonstration."
        )

    raw_response = ""
    for attempt in range(retry):
        try:
            raw_response = _call_api(system_prompt, user_message)
            result = _parse_json_response(raw_response)
            return result
        except Exception as e:
            print(f"  [Retry {attempt+1}/{retry}] Error: {e}")
            time.sleep(RETRY_BASE_SLEEP_SECONDS * (attempt + 1))

    fallback = _extract_label_from_text(raw_response)
    return {
        "error": "API request or JSON parsing failed",
        "raw": raw_response,
        "judgment": fallback,
        "confidence": 0.3,
        "reasoning": "The response was invalid JSON, The fallback used label cues from the text. ",
    }


def _call_api(system_prompt: str, user_message: str) -> str:
    """Dispatch the configured provider."""
    if FAST_AGENT_MODE:
        system_prompt = f"{system_prompt}{FAST_JSON_INSTRUCTION}"

    if API_PROVIDER == "qwen":
        return _call_qwen(system_prompt, user_message)
    elif API_PROVIDER == "openai":
        return _call_openai(system_prompt, user_message)
    elif API_PROVIDER == "openai_compatible":
        return _call_openai(system_prompt, user_message)
    else:
        raise ValueError(f"Unsupported provider: {API_PROVIDER}")


def _call_qwen(system_prompt: str, user_message: str) -> str:
    """Request a Qwen response."""
    if not API_KEY:
        raise ValueError("Set QWEN_API_KEY or select LLM_PROVIDER=mock.")

    try:
        import dashscope
        from dashscope import Generation
    except ImportError:
        raise ImportError("Please install dashscope: pip install dashscope")

    dashscope.api_key = API_KEY

    call_kwargs = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "temperature": TEMPERATURE,
        "result_format": "message",
    }
    if FAST_AGENT_MODE:
        call_kwargs["max_tokens"] = FAST_MAX_OUTPUT_TOKENS

    response = Generation.call(**call_kwargs)

    if response.status_code == 200:
        return response.output.choices[0].message.content
    else:
        raise Exception(f"Qwen API Error: {response.code} - {response.message}")


def _call_openai(system_prompt: str, user_message: str) -> str:
    """Request an OpenAI-compatible response."""
    if not API_KEY:
        raise ValueError("Set OPENAI_API_KEY or select LLM_PROVIDER=mock.")

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Please install openai: pip install openai")

    kwargs = {"api_key": API_KEY}
    if API_PROVIDER == "openai_compatible":
        from config import API_BASE_URL
        kwargs["base_url"] = _normalize_openai_base_url(API_BASE_URL)

    client = OpenAI(timeout=API_TIMEOUT_SECONDS, **kwargs)

    call_kwargs = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "temperature": TEMPERATURE,
        "stream": False,
    }
    if FAST_AGENT_MODE:
        call_kwargs["max_tokens"] = FAST_MAX_OUTPUT_TOKENS

    response = client.chat.completions.create(**call_kwargs)

    return _extract_openai_chat_content(response)


def _normalize_openai_base_url(base_url: str) -> str:
    """Normalize the API base URL and version suffix."""
    cleaned = (base_url or "").rstrip("/")
    if not cleaned:
        return cleaned
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def _extract_openai_chat_content(response) -> str:
    """Read content from supported response formats."""
    if isinstance(response, str):
        text = response.strip()
        if text.startswith("data:"):
            streamed = _extract_sse_content(text)
            if streamed:
                return streamed
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return text
        if isinstance(parsed, dict):
            content = _extract_openai_chat_content(parsed)
            return content if content else text
        return text

    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            message = choices[0].get("message", {})
            if isinstance(message, dict) and message.get("content"):
                return message["content"]
            delta = choices[0].get("delta", {})
            if isinstance(delta, dict) and delta.get("content"):
                return delta["content"]
            if response.get("object") == "chat.completion.chunk":
                raise ValueError("Unexpected streamed response. Check stream=False. ")
        if response.get("output_text"):
            return response["output_text"]
        return json.dumps(response, ensure_ascii=False)

    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if content:
            return content
        delta = getattr(choices[0], "delta", None)
        delta_content = getattr(delta, "content", None)
        if delta_content:
            return delta_content
        object_type = getattr(response, "object", "")
        if object_type == "chat.completion.chunk":
            raise ValueError("Unexpected streamed response. Check stream=False. ")

    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text

    return str(response)


def _extract_sse_content(text: str) -> str:
    """Extract assistant content from plain-text SSE events."""
    chunks = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = event.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if content:
            chunks.append(content)
    return "".join(chunks).strip()


def _parse_json_response(response_text: str) -> dict:
    """Decode a structured response."""
    text = response_text.strip()

    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    start = text.find("{")
    if start != -1:
        text = text[start:]

    decoder = json.JSONDecoder()
    parsed, _ = decoder.raw_decode(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object at the top level.")
    return parsed


def _extract_label_from_text(text: str) -> str:
    """Recover a fallback label from unstructured text."""
    if not text:
        return "Uncertain"
    for label in ("False", "True", "Uncertain", "False", "True", "uncertain", "false", "true"):
        if label in text:
            return normalize_label(label)
    return "Uncertain"


def _call_mock(system_prompt: str, user_message: str) -> dict:
    """Use deterministic cues for offline demonstration only."""
    text = user_message.lower()
    fake_patterns = [
        "shocking", "urgent", "share", "inside source", "wechat group", "absolutely true",
        "concealed", "conspiracy", "explosion", "death", "iq", "nasa", "pants-fire",
    ]
    true_patterns = [
        "xinhua", "national bureau of statistics", "people’s bank of china", "ministry of education", "according to",
        "reported", "data", "official", "politiFact".lower(),
    ]
    uncertain_patterns = ["Response", "Not yet", "According to the Internet", "Different data sources", "Part", "unclear"]

    fake_score = sum(1 for word in fake_patterns if word in text)
    true_score = sum(1 for word in true_patterns if word in text)
    uncertain_score = sum(1 for word in uncertain_patterns if word in text)

    if "Revised judgment" in user_message or "revised_judgment" in user_message:
        label_key = "revised_judgment"
        confidence_key = "revised_confidence"
    elif "final_verdict" in user_message or "Final verdict" in user_message:
        label_key = "final_verdict"
        confidence_key = "confidence"
    else:
        label_key = "judgment"
        confidence_key = "confidence"

    if fake_score > true_score and fake_score >= uncertain_score:
        label = "False"
        confidence = min(0.9, 0.55 + fake_score * 0.08)
        reason = "The claim contains inflammatory language, anonymous sourcing or unverifiable cues."
    elif true_score > fake_score and true_score >= uncertain_score:
        label = "True"
        confidence = min(0.88, 0.55 + true_score * 0.08)
        reason = "The claim cites an institution, data or an official setting."
    else:
        label = "Uncertain"
        confidence = 0.55 + min(uncertain_score, 3) * 0.06
        reason = "The available cues do not support a definitive judgment."

    if label_key == "final_verdict":
        return {
            "final_verdict": label,
            "confidence": round(confidence, 2),
            "key_reasons": [reason],
            "consensus_points": ["Offline demonstration only."],
            "debate_highlights": ["Use live inference for experimental results."],
            "summary": reason,
        }

    if label_key == "revised_judgment":
        return {
            "agent": _mock_agent_name(system_prompt),
            "revised_judgment": label,
            "revised_confidence": round(confidence, 2),
            "agreements": ["Review overlapping risk and credibility cues."],
            "disagreements": ["Simulated responses use lexical cues only."],
            "new_insights": reason,
            "final_reasoning": reason,
        }

    return {
        "agent": _mock_agent_name(system_prompt),
        "judgment": label,
        "confidence": round(confidence, 2),
        "reasoning": reason,
        "key_claims": _mock_key_claims(user_message),
        "red_flags": ["The source is unclear or expressed strongly"] if label != "True" else [],
        "credibility_signals": ["There are institutional or data leads"] if label != "False" else [],
    }


def _mock_agent_name(system_prompt: str) -> str:
    if "Fact checker" in system_prompt:
        return "Fact checker"
    if "Logic analyst" in system_prompt:
        return "Logic analyst"
    if "Communication analyst" in system_prompt:
        return "Communication analyst"
    return "Judge"


def _mock_key_claims(user_message: str) -> list[str]:
    match = re.search(r"Content[:](.+)", user_message, flags=re.S)
    if not match:
        return []
    content = match.group(1).strip().splitlines()[0]
    return [content[:80]]
