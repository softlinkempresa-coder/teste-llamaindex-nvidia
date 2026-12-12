import os

from fastapi import FastAPI, HTTPException
from llama_index.llms.nvidia import NVIDIA

app = FastAPI(
    title="Teste LlamaIndex + NVIDIA",
    description="Backend experimental para testar um modelo NVIDIA através do LlamaIndex.",
    version="1.0.0",
)


def get_nvidia_llm():
    # Inicializa o conector LlamaIndex para o endpoint hospedado pela NVIDIA.
    api_key = os.getenv("NVIDIA_API_KEY")

    if not api_key:
        raise RuntimeError(
            "A variável de ambiente NVIDIA_API_KEY não está configurada."
        )

    if not api_key.startswith("nvapi-"):
        raise RuntimeError(
            "A NVIDIA_API_KEY não parece ter o formato esperado."
        )

    return NVIDIA(
        model="nvidia/nemotron-3.5-super-vl-120b-a12b"
    )


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "Backend LlamaIndex + NVIDIA disponível."
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/test")
def test_model():
    # Esta rota pode consumir créditos ou limites da API NVIDIA.
    try:
        llm = get_nvidia_llm()

        prompt = (
            "Responde em português claro. "
            "Explica o que é uma monografia académica, "
            "quais são as suas partes principais e "
            "qual é a diferença entre introdução e revisão da literatura."
        )

        response = llm.complete(prompt)

        return {
            "status": "success",
            "provider": "NVIDIA",
            "integration": "LlamaIndex",
            "model": llm.model,
            "response": str(response),
        }

    except Exception as exc:
        # Em produção, registar detalhes internamente e não expor
        # mensagens técnicas ou segredos ao cliente.
        raise HTTPException(
            status_code=502,
            detail=(
                "Não foi possível obter resposta do modelo NVIDIA: "
                f"{type(exc).__name__}"
            )
        )
