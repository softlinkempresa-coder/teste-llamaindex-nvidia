import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from openai import OpenAI

app = FastAPI(
    title="Teste NVIDIA Nemotron VL",
    description="Backend experimental para testar o modelo nvidia/nemotron-3.5-super-vl-120b-a12b na NVIDIA.",
    version="1.0.0",
)

MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
BASE_URL = "https://integrate.api.nvidia.com/v1"


def get_client():
    api_key = os.getenv("NVIDIA_API_KEY")

    if not api_key:
        raise RuntimeError(
            "A variável de ambiente NVIDIA_API_KEY não está configurada."
        )

    if not api_key.startswith("nvapi-"):
        raise RuntimeError(
            "A NVIDIA_API_KEY não parece ter o formato esperado."
        )

    return OpenAI(base_url=BASE_URL, api_key=api_key)


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "Backend NVIDIA Nemotron VL disponível."
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/test")
def test_model(
    prompt: str = Query(
        "Read the traffic sign in this image. What does it say, and what color is the sign?"
    ),
    image_url: str = Query(
        "https://assets.ngc.nvidia.com/products/api-catalog/phi-3-5-vision/example1a.jpg"
    ),
):
    # Esta rota pode consumir créditos ou limites da API NVIDIA.
    try:
        client = get_client()

        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            temperature=1,
            top_p=0.95,
            max_tokens=16384,
            seed=42,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            stream=False,
        )

        choice = completion.choices[0]
        message = choice.message
        content = message.content if message else ""
        reasoning = getattr(message, "reasoning_content", None)

        return JSONResponse({
            "status": "success",
            "provider": "NVIDIA",
            "model": MODEL,
            "prompt": prompt,
            "image_url": image_url,
            "reasoning": reasoning,
            "response": content,
        })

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
