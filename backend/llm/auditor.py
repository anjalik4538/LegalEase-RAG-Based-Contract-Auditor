"""
llm/auditor.py
Uses Groq (free LLM API) to audit contract clauses based on retrieved context.
Get your free key at: https://console.groq.com
"""

import os
from groq import Groq

_client = None

SYSTEM_PROMPT = """You are LegalEase, an expert AI legal contract auditor. 
Your job is to analyze contract excerpts and answer user queries clearly and accurately.

When responding:
1. Directly answer the user's question based on the provided contract text.
2. Assign a Risk Level: LOW, MEDIUM, or HIGH.
3. List any Red Flags or missing clauses you notice.
4. Give clear Recommendations.
5. Cite which source number you are referencing (e.g., [Source 1]).
6. Be concise but thorough. Use bullet points where helpful.

If the contract text does not contain enough information to answer, say so clearly.
"""


def get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY not set. Get a free key at https://console.groq.com "
                "and add it to your .env file."
            )
        _client = Groq(api_key=api_key)
    return _client


def audit(query: str, context: str) -> dict:
    """
    Send query + retrieved context to LLM and get structured audit response.

    Returns:
        dict with keys: answer, risk_level, red_flags, recommendations, raw
    """
    client = get_client()
    model = os.getenv("LLM_MODEL", "llama3-8b-8192")

    user_message = f"""CONTRACT EXCERPTS:
{context}

USER QUERY: {query}

Please provide your legal audit analysis."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=1024,
    )

    raw_answer = response.choices[0].message.content

    # Parse risk level from response
    risk_level = "UNKNOWN"
    for level in ["HIGH", "MEDIUM", "LOW"]:
        if level in raw_answer.upper():
            risk_level = level
            break

    return {
        "answer": raw_answer,
        "risk_level": risk_level,
        "model_used": model,
        "tokens_used": response.usage.total_tokens,
    }


def summarize_contract(context: str) -> str:
    """Generate a quick summary of the full contract."""
    client = get_client()
    model = os.getenv("LLM_MODEL", "llama3-8b-8192")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": f"""Summarize this contract in a structured format:
- Contract Type
- Parties Involved
- Key Terms
- Duration/Validity
- Important Obligations
- Potential Risks

CONTRACT TEXT:
{context[:4000]}""",
            }
        ],
        temperature=0.2,
        max_tokens=800,
    )

    return response.choices[0].message.content
