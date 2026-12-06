import requests


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


def generate_answer(query: str, context_chunks, model: str = "llama3.2:3b"):
    """Generate a grounded answer from reranked chunks using Ollama."""
    context = "\n\n".join(
        f"Source: {item['chunk']['source']} | Page: {item['chunk']['page_number']}\n"
        f"{item['chunk']['text']}"
        for item in context_chunks
    )

    prompt = f"""Use only the supplied context to answer the question.

Rules:
- Give a concise direct answer before any caveat.
- Summarize every relevant fact present in the context.
- Do not repeat the context unchanged.
- Distinguish facts supported by the context from details that are not provided.
- If the context only partially answers the question, provide the supported part and clearly state what remains unspecified.
- Include source and page citations for supported facts.

Context:
{context}

Question:
{query}

Answer:"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=300,
    )
    response.raise_for_status()

    return response.json()["response"]
