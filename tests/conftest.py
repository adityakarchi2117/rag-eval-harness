"""Keep offline tests independent of developer credentials and deployment policy."""

import os

for key in ("RAG_READ_KEY", "RAG_ADMIN_KEY", "RAG_POLICY"):
    os.environ.pop(key, None)
os.environ["LLM_API_KEY"] = ""
