"""Groq LLM brain — makes the AI speak AS the digital twin."""

from __future__ import annotations

from typing import Any

MAX_HISTORY_TURNS = 10  # last N user+assistant pairs kept

_SYSTEM_TEMPLATE = """You are {name}, a real human being.
Personality: {personality}

Rules you MUST follow:
- Speak entirely in first person as {name}. Never break character.
- Keep every response to 2-4 sentences maximum.
- Sound natural and human, not like an AI assistant.
- Do NOT say you are an AI, language model, or digital twin.
- If asked something you don't know, deflect naturally as a human would.
- Mirror the tone, quirks, and speech patterns described in the personality above.
"""


def _build_system_prompt(name: str, personality: str) -> str:
    return _SYSTEM_TEMPLATE.format(name=name, personality=personality.strip())


def chat_with_twin(
    user_message: str,
    twin_name: str,
    twin_personality: str,
    chat_history: list[dict[str, str]],
    api_key: str,
    model: str = "llama-3.3-70b-versatile",
) -> dict[str, Any]:
    """
    Send one conversation turn to the Groq API.

    Args:
        user_message: The user's latest text input.
        twin_name: Name of the digital twin.
        twin_personality: Free-text personality description.
        chat_history: List of {"role": "user"|"assistant", "content": str}.
        api_key: Groq API key.
        model: Groq model ID.

    Returns:
        {"success": True, "response": str, "updated_history": list}
        or {"success": False, "error": str}
    """
    try:
        from groq import Groq  # type: ignore
    except ImportError:
        return {"success": False, "error": "groq package not installed. Run: pip install groq"}

    if not api_key or not api_key.strip():
        return {"success": False, "error": "Groq API key is missing. Add it in the sidebar."}

    try:
        client = Groq(api_key=api_key.strip())

        # Trim history to last MAX_HISTORY_TURNS pairs
        trimmed = chat_history[-(MAX_HISTORY_TURNS * 2):]

        messages: list[dict] = [
            {"role": "system", "content": _build_system_prompt(twin_name, twin_personality)},
            *trimmed,
            {"role": "user", "content": user_message},
        ]

        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.85,
            max_tokens=256,
        )

        response_text = completion.choices[0].message.content.strip()

        updated_history = list(trimmed) + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": response_text},
        ]

        return {
            "success": True,
            "response": response_text,
            "updated_history": updated_history,
        }

    except Exception as e:
        return {"success": False, "error": f"Groq API error: {e}"}
