import os

# Tests never import vLLM (LangControlVllmCore is checked without it).
os.environ.setdefault("THAKI_LC_NO_VLLM", "1")
