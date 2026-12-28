"""Azure OpenAI settings, read from environment variables / .env (values are never printed).

Two connection styles are supported:
  1. v1 base-URL style  (as in Basket Bench):  AZURE_OPENAI_BASE_URL + AZURE_OPENAI_API_KEY
  2. classic style:                            AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY (+ API version)
The model/deployment name is read from the first of these that is set:
  AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_MODEL, AZURE_OPENAI_DEPLOYMENT_NAME, AZURE_OPENAI_CHAT_DEPLOYMENT
A separate judge deployment can be set with AZURE_OPENAI_JUDGE_DEPLOYMENT.
"""
import os

DEPLOYMENT_VARS = ["AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_MODEL",
                   "AZURE_OPENAI_DEPLOYMENT_NAME", "AZURE_OPENAI_CHAT_DEPLOYMENT"]


def _load():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def deployment(kind="agent"):
    _load()
    if kind == "judge" and os.environ.get("AZURE_OPENAI_JUDGE_DEPLOYMENT"):
        return os.environ["AZURE_OPENAI_JUDGE_DEPLOYMENT"]
    for name in DEPLOYMENT_VARS:
        if os.environ.get(name):
            return os.environ[name]
    raise RuntimeError("No model/deployment name found. Set one of: " + ", ".join(DEPLOYMENT_VARS)
                       + " (in .env or the environment).")


def make_client():
    _load()
    key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("AZURE_OPENAI_KEY")
    base = os.environ.get("AZURE_OPENAI_BASE_URL")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    if not key or not (base or endpoint):
        missing = []
        if not key: missing.append("AZURE_OPENAI_API_KEY")
        if not (base or endpoint): missing.append("AZURE_OPENAI_BASE_URL (or AZURE_OPENAI_ENDPOINT)")
        raise RuntimeError("Missing settings: " + ", ".join(missing) + ". See .env.example.")
    if base:
        from openai import OpenAI
        return OpenAI(base_url=base, api_key=key)
    from openai import AzureOpenAI
    return AzureOpenAI(azure_endpoint=endpoint, api_key=key,
                       api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"))
