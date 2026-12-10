"""Optional LLM layer (LangChain). The app works fully without it.

If LLM_API_KEY is set, the retrieved roadmap is handed to an OpenAI-compatible chat
model through LangChain, which writes a short personal intro and tips. The model only
sees the roadmap we retrieved, so every topic and link it mentions comes from the
knowledge base. Works with free tiers that speak the OpenAI API (for example Groq):

    LLM_API_KEY=...  LLM_BASE_URL=https://api.groq.com/openai/v1  LLM_MODEL=llama-3.1-8b-instant
"""
from __future__ import annotations

import os

SYSTEM = (
    "You are a friendly learning mentor. You receive a learning roadmap that was retrieved "
    "from a curated knowledge base. Write 3-5 sentences: who this roadmap fits, what to focus on "
    "first, and one tip to stay consistent. Do not add topics or links that are not in the roadmap. "
    "Answer in the same language as the learner's message."
)


def available() -> bool:
    if not os.getenv("LLM_API_KEY"):
        return False
    try:
        import langchain_openai  # noqa: F401
    except ImportError:
        return False
    return True


def narrate(message: str, roadmap_md: str) -> str | None:
    if not available():
        return None
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL"),
        model=os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
        temperature=0.4,
    )
    reply = llm.invoke([SystemMessage(SYSTEM), HumanMessage(f"Learner: {message}\n\nRoadmap:\n{roadmap_md}")])
    return reply.content
