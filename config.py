"""Read provider settings, runtime options and LIAR label mappings."""
import os

# === Provider configuration ===

try:
    from local_config import (
        API_BASE_URL as LOCAL_API_BASE_URL,
        API_KEY as LOCAL_API_KEY,
        API_PROVIDER as LOCAL_API_PROVIDER,
        MODEL_NAME as LOCAL_MODEL_NAME,
    )
except ImportError:
    LOCAL_API_PROVIDER = ""
    LOCAL_API_KEY = ""
    LOCAL_MODEL_NAME = ""
    LOCAL_API_BASE_URL = ""

try:
    from local_config import FAST_AGENT_MODE as LOCAL_FAST_AGENT_MODE
except ImportError:
    LOCAL_FAST_AGENT_MODE = None

try:
    from local_config import FAST_MAX_OUTPUT_TOKENS as LOCAL_FAST_MAX_OUTPUT_TOKENS
except ImportError:
    LOCAL_FAST_MAX_OUTPUT_TOKENS = None

try:
    from local_config import LLM_RETRY_ATTEMPTS as LOCAL_LLM_RETRY_ATTEMPTS
except ImportError:
    LOCAL_LLM_RETRY_ATTEMPTS = None

PLACEHOLDER_KEYS = {
    "",
    "Fill out your general questions here API key",
    "Fill you in here DeepSeek API key",
    "Fill you in here OpenAI API key",
    "",
}

API_PROVIDER = (os.getenv("LLM_PROVIDER") or LOCAL_API_PROVIDER or "qwen").strip().lower()

if API_PROVIDER == "qwen":
    API_KEY = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or LOCAL_API_KEY
    MODEL_NAME = os.getenv("LLM_MODEL") or LOCAL_MODEL_NAME or "qwen-plus"
elif API_PROVIDER in ("openai", "openai_compatible"):
    API_KEY = os.getenv("OPENAI_API_KEY") or LOCAL_API_KEY
    MODEL_NAME = os.getenv("LLM_MODEL") or LOCAL_MODEL_NAME or "gpt-4o-mini"
elif API_PROVIDER == "mock":
    API_KEY = "mock"
    MODEL_NAME = os.getenv("LLM_MODEL") or LOCAL_MODEL_NAME or "mock"
else:
    API_KEY = LOCAL_API_KEY
    MODEL_NAME = os.getenv("LLM_MODEL") or LOCAL_MODEL_NAME or "qwen-plus"

if API_KEY in PLACEHOLDER_KEYS:
    API_KEY = ""

# API_PROVIDER = "openai_compatible"
# API_KEY = os.getenv("OPENAI_API_KEY", "")
# API_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
# MODEL_NAME = "deepseek-chat"

# API_PROVIDER = "openai"
# API_KEY = os.getenv("OPENAI_API_KEY", "")
# MODEL_NAME = "gpt-4o-mini"

API_BASE_URL = (
    os.getenv("OPENAI_BASE_URL")
    or LOCAL_API_BASE_URL
    or ("https://api.deepseek.com/v1" if API_PROVIDER == "openai_compatible" else "")
)


def _to_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# === Parameters for debate ===
DEBATE_ROUNDS = 3  # Round of debates (Round1 Independent judgment + Round2 Cross-examination + Round3 Final verdict)
TEMPERATURE = 0.3  # Low temperature guarantees stability of output
API_TIMEOUT_SECONDS = 120  # Third-party compatibility interfaces are sometimes slow to respond, (c) Appropriately relaxing time-out
RETRY_BASE_SLEEP_SECONDS = 5  # API The base wait after failure
FAST_AGENT_MODE = _to_bool(
    os.getenv("FAST_AGENT_MODE"),
    default=_to_bool(LOCAL_FAST_AGENT_MODE, False),
)
FAST_MAX_OUTPUT_TOKENS = int(
    os.getenv("FAST_MAX_OUTPUT_TOKENS")
    or LOCAL_FAST_MAX_OUTPUT_TOKENS
    or 360
)
LLM_RETRY_ATTEMPTS = int(
    os.getenv("LLM_RETRY_ATTEMPTS")
    or LOCAL_LLM_RETRY_ATTEMPTS
    or (2 if FAST_AGENT_MODE else 3)
)

# === Data configuration ===
DATA_DIR = "data"
RESULTS_DIR = "results"

# === Label mapping (LIAR 6-class → 3-class) ===
LABEL_MAP = {
    "true": "True",
    "mostly-true": "True",
    "half-true": "Uncertain",
    "barely-true": "Uncertain",
    "false": "False",
    "pants-fire": "False",
}

LABELS = ["True", "False", "Uncertain"]

LABEL_ALIASES = {
    "true": "True",
    "mostly true": "True",
    "mostly-true": "True",
    "real": "True",
    "credible": "True",
    "True": "True",
    "True": "True",
    "false": "False",
    "fake": "False",
    "pants fire": "False",
    "pants-fire": "False",
    "False": "False",
    "untrue": "False",
    "False": "False",
    "half true": "Uncertain",
    "half-true": "Uncertain",
    "barely true": "Uncertain",
    "barely-true": "Uncertain",
    "uncertain": "Uncertain",
    "unknown": "Uncertain",
    "mixed": "Uncertain",
    "partly true": "Uncertain",
    "indeterminate": "Uncertain",
    "unverified": "Uncertain",
    "Uncertain": "Uncertain",
}
