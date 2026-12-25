"""Inspect the selected provider without submitting an inference request."""
from config import API_BASE_URL, API_KEY, API_PROVIDER, MODEL_NAME


def mask_key(key: str) -> str:
    if not key:
        return "not set"
    if key == "mock":
        return "mock"
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]} (length={len(key)})"


if __name__ == "__main__":
    print("Provider configuration")
    print("=" * 40)
    print(f"API_PROVIDER: {API_PROVIDER}")
    print(f"MODEL_NAME:   {MODEL_NAME}")
    print(f"API_KEY:      {mask_key(API_KEY)}")
    if API_BASE_URL:
        print(f"API_BASE_URL: {API_BASE_URL}")

    if API_PROVIDER == "mock":
        print("Offline demonstration only. Exclude mock predictions from reported results.")
    elif API_KEY:
        print("Live inference is configured.")
    else:
        print("Missing API key. Live inference will fail until a key is supplied.")
