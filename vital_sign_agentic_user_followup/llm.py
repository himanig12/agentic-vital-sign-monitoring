"""Optional Ollama wrapper."""
import re

def ollama_llm(prompt: str, model: str = "qwen3:8b", temperature: float = 0.2) -> str:
    import ollama
    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature},
    )
    text = resp["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
