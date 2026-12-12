import os
import io
import base64
import uuid
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Body, File, Form, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from llama_index.llms.nvidia import NVIDIA
from llama_index.core.agent.workflow import FunctionAgent
from openai import OpenAI
from pptx import Presentation
from pptx.util import Inches, Pt

app = FastAPI(
    title="Plataforma Acadêmica — LlamaIndex + NVIDIA",
    description=(
        "Backend experimental com LlamaIndex para agentes/workflows de texto, "
        "modelo VL da NVIDIA para análise de imagem (URL ou upload) e geração "
        "de ficheiros PPTX."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Modelos e clientes
# ---------------------------------------------------------------------------

# Modelo de texto para agentes/workflows da plataforma acadêmica
TEXT_MODEL = "nvidia/nemotron-3.5-bolt-e4b"

# Modelo VL (visão + linguagem) da NVIDIA — usado diretamente via OpenAI SDK
VL_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
VL_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Estado em memória (protótipo). Em produção, substituir por base de dados
# persistente (ex: Firebase) conforme o documento de visão.
PROJECT_STATE: Dict[str, Dict[str, Any]] = {}


def get_llm():
    """Conector LlamaIndex para o endpoint NVIDIA (modelo de texto)."""
    api_key = os.getenv("NVIDIA_API_KEY")

    if not api_key:
        raise RuntimeError(
            "A variável de ambiente NVIDIA_API_KEY não está configurada."
        )

    if not api_key.startswith("nvapi-"):
        raise RuntimeError(
            "A NVIDIA_API_KEY não parece ter o formato esperado."
        )

    return NVIDIA(model=TEXT_MODEL)


def get_vl_client():
    """Cliente OpenAI direto para o modelo VL da NVIDIA."""
    api_key = os.getenv("NVIDIA_API_KEY")

    if not api_key:
        raise RuntimeError(
            "A variável de ambiente NVIDIA_API_KEY não está configurada."
        )

    if not api_key.startswith("nvapi-"):
        raise RuntimeError(
            "A NVIDIA_API_KEY não parece ter o formato esperado."
        )

    return OpenAI(base_url=VL_BASE_URL, api_key=api_key)


# ---------------------------------------------------------------------------
# Rotas gerais
# ---------------------------------------------------------------------------

@app.get("/")
def home():
    return {
        "status": "online",
        "message": "Backend LlamaIndex + NVIDIA disponível.",
        "framework": "llama-index + openai-sdk",
        "provider": "NVIDIA",
        "text_model": TEXT_MODEL,
        "vl_model": VL_MODEL,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Modelo de texto via LlamaIndex
# ---------------------------------------------------------------------------

@app.get("/test")
def test_model():
    """
    Valida a conectividade básica com o modelo de texto da NVIDIA
    através do LlamaIndex.
    """
    try:
        llm = get_llm()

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
        raise HTTPException(
            status_code=502,
            detail=(
                "Não foi possível obter resposta do modelo NVIDIA: "
                f"{type(exc).__name__}"
            )
        )


# ---------------------------------------------------------------------------
# Agente LlamaIndex simples (plataforma acadêmica)
# ---------------------------------------------------------------------------

class QuestionRequest(BaseModel):
    question: str


@app.post("/agent/simple")
async def simple_agent(request: QuestionRequest):
    """
    Executa um agente LlamaIndex com responsabilidade delimitada:
    apoiar produção de trabalhos académicos em português.
    """
    try:
        llm = get_llm()

        agent = FunctionAgent(
            name="assistente_academico",
            description=(
                "Agente especializado em apoio à produção de trabalhos "
                "académicos. Responde em português de forma clara, "
                "objetiva e fundamentada."
            ),
            llm=llm,
            system_prompt=(
                "Você é um assistente acadêmico especializado em apoiar "
                "estudantes na produção de monografias, TCCs, dissertações "
                "e outros trabalhos de investigação. Responda sempre em "
                "português, de forma clara, objetiva e fundamentada. Não "
                "invente fontes, autores, dados ou referências. Se não souber "
                "a resposta, diga que não tem informação suficiente."
            ),
        )

        handler = agent.run(user_msg=request.question)
        result = await handler

        return {
            "status": "success",
            "provider": "NVIDIA",
            "integration": "LlamaIndex",
            "model": TEXT_MODEL,
            "agent": "assistente_academico",
            "question": request.question,
            "response": str(result),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Não foi possível executar o agente LlamaIndex: "
                f"{type(exc).__name__}"
            )
        )


# ---------------------------------------------------------------------------
# Modelo VL — análise de imagem (URL ou upload)
# ---------------------------------------------------------------------------

class VLAnalyzeRequest(BaseModel):
    prompt: str = "O que esta imagem mostra?"
    image_url: Optional[str] = None


def _image_to_data_url(upload: UploadFile) -> str:
    contents = upload.file.read()
    b64 = base64.b64encode(contents).decode("utf-8")
    mime = upload.content_type or "application/octet-stream"
    return f"data:{mime};base64,{b64}"


@app.post("/vl/analyze")
def vl_analyze(
    prompt: str = Form("O que esta imagem mostra?"),
    image_url: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
):
    """
    Analisa uma imagem usando o modelo VL da NVIDIA
    (nvidia/nemotron-3.5-super-vl-120b-a12b) através do OpenAI SDK direto.
    Aceita imagem por URL ou upload de ficheiro.
    """
    try:
        client = get_vl_client()

        if image is not None:
            image_source = _image_to_data_url(image)
            source_info = f"upload:{image.filename or 'sem-nome'}"
        elif image_url:
            image_source = image_url
            source_info = f"url:{image_url}"
        else:
            raise HTTPException(
                status_code=400,
                detail="Forneça um image_url ou faça upload de um ficheiro imagem.",
            )

        completion = client.chat.completions.create(
            model=VL_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_source}},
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
            "model": VL_MODEL,
            "integration": "openai-sdk",
            "prompt": prompt,
            "image_source": source_info,
            "reasoning": reasoning,
            "response": content,
        })

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Não foi possível analisar a imagem com o modelo VL: "
                f"{type(exc).__name__}"
            )
        )


# ---------------------------------------------------------------------------
# Criação de ficheiro PPTX
# ---------------------------------------------------------------------------

class SlideInput(BaseModel):
    title: str
    content: str


class PPTXCreateRequest(BaseModel):
    title: str = "Apresentação"
    slides: List[SlideInput]


@app.post("/pptx/create")
def pptx_create(request: PPTXCreateRequest):
    """
    Gera um ficheiro PowerPoint (.pptx) a partir de título e lista de slides.
    Devolve o ficheiro como download.
    """
    try:
        prs = Presentation()

        title_layout = prs.slide_layouts[0]
        title_slide = prs.slides.add_slide(title_layout)
        title_slide.shapes.title.text = request.title
        if title_slide.placeholders[1]:
            title_slide.placeholders[1].text = (
                "Gerado pela plataforma acadêmica — LlamaIndex + NVIDIA"
            )

        for slide_data in request.slides:
            content_layout = prs.slide_layouts[1]
            slide = prs.slides.add_slide(content_layout)
            slide.shapes.title.text = slide_data.title
            body = slide.placeholders[1]
            body.text = slide_data.content
            for paragraph in body.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(16)

        buffer = io.BytesIO()
        prs.save(buffer)
        buffer.seek(0)

        safe_filename = "".join(
            c for c in request.title if c.isalnum() or c in (" ", "-", "_")
        ).strip() or "apresentacao"
        filename = f"{safe_filename}.pptx"

        return StreamingResponse(
            buffer,
            media_type=(
                "application/vnd.openxmlformats-"
                "officedocument.presentationml.presentation"
            ),
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"'
            },
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Não foi possível criar o ficheiro PPTX: "
                f"{type(exc).__name__}"
            )
        )


# ---------------------------------------------------------------------------
# Workflow: dois agentes sequenciais (pesquisa + revisão bibliográfica)
# ---------------------------------------------------------------------------

class PesquisaRequest(BaseModel):
    tema: str = Field(..., description="Tema do trabalho académico")
    idioma: str = Field("português", description="Idioma da resposta")


class ResultadoPesquisa(BaseModel):
    projeto_id: str
    tema: str
    agente_pesquisador: Dict[str, Any]
    agente_revisor: Dict[str, Any]
    estado: str


@app.post("/workflow/pesquisa-bibliografica", response_model=ResultadoPesquisa)
async def workflow_pesquisa_bibliografica(request: PesquisaRequest):
    """
    Workflow com dois agentes LlamaIndex sequenciais:

    1. Agente pesquisador: sugere fontes bibliográficas sobre o tema.
    2. Agente revisor bibliográfico: analisa as fontes sugeridas e produz
       uma síntese fundamentada.

    O resultado do agente 1 é passado como contexto para o agente 2,
    simulando a partilha de contexto entre agentes prevista no documento
    de visão da plataforma acadêmica.
    """
    projeto_id = str(uuid.uuid4())

    try:
        llm = get_llm()

        # -----------------------------------------------------------
        # Agente 1: Pesquisador
        # -----------------------------------------------------------
        pesquisador = FunctionAgent(
            name="agente_pesquisador",
            description=(
                "Especialista em pesquisa bibliográfica acadêmica. "
                "Sugere fontes relevantes sobre um tema de investigação."
            ),
            llm=llm,
            system_prompt=(
                "Você é um agente de pesquisa bibliográfica acadêmica. "
                "Dado um tema de investigação, sugira entre 4 e 6 fontes "
                "relevantes e realistas (artigos, livros, teses, relatórios). "
                "Para cada fonte, informe: autor, ano, título, tipo e uma "
                "breve justificativa de relevância. Responda em português. "
                "Não invente DOIs ou URLs reais. Indique claramente que são "
                "sugestões a serem verificadas pelo estudante."
            ),
        )

        prompt_pesquisador = (
            f"Tema de investigação: {request.tema}\n"
            f"Idioma: {request.idioma}\n\n"
            "Sugira fontes bibliográficas relevantes para este tema."
        )

        handler_pesq = pesquisador.run(user_msg=prompt_pesquisador)
        resultado_pesq = await handler_pesq

        fontes_texto = str(resultado_pesq)

        # Armazena resultado do agente 1 no estado do projeto (memória)
        PROJECT_STATE[projeto_id] = {
            "tema": request.tema,
            "idioma": request.idioma,
            "agente_pesquisador": {
                "nome": "agente_pesquisador",
                "resultado": fontes_texto,
            },
            "agente_revisor": None,
            "estado": "pesquisa_concluida",
        }

        # -----------------------------------------------------------
        # Agente 2: Revisor bibliográfico
        # Recebe o resultado do agente 1 como contexto
        # -----------------------------------------------------------
        revisor = FunctionAgent(
            name="agente_revisor_bibliografico",
            description=(
                "Especialista em revisão bibliográfica. Analisa fontes "
                "sugeridas e produz síntese comparativa fundamentada."
            ),
            llm=llm,
            system_prompt=(
                "Você é um agente de revisão bibliográfica acadêmica. "
                "Recebe uma lista de fontes sugeridas por um pesquisador e "
                "deve: (1) agrupar as fontes por tema ou abordagem, "
                "(2) identificar pontos de consenso e divergência, "
                "(3) apontar lacunas na cobertura bibliográfica, "
                "(4) produzir uma síntese fundamentada em português. "
                "Não valide a existência real das fontes; trate-as como "
                "sugestões do pesquisador. Responda sempre em português."
            ),
        )

        prompt_revisor = (
            f"Tema: {request.tema}\n\n"
            "Fontes sugeridas pelo agente pesquisador:\n"
            f"{fontes_texto}\n\n"
            "Produza uma revisão bibliográfica preliminar com essas fontes."
        )

        handler_rev = revisor.run(user_msg=prompt_revisor)
        resultado_rev = await handler_rev

        # Atualiza estado com resultado do agente 2
        PROJECT_STATE[projeto_id]["agente_revisor"] = {
            "nome": "agente_revisor_bibliografico",
            "resultado": str(resultado_rev),
        }
        PROJECT_STATE[projeto_id]["estado"] = "concluido"

        return {
            "projeto_id": projeto_id,
            "tema": request.tema,
            "agente_pesquisador": {
                "nome": "agente_pesquisador",
                "resultado": fontes_texto,
            },
            "agente_revisor": {
                "nome": "agente_revisor_bibliografico",
                "resultado": str(resultado_rev),
            },
            "estado": "concluido",
        }

    except Exception as exc:
        # Marca falha no estado, se o projeto foi criado
        if projeto_id in PROJECT_STATE:
            PROJECT_STATE[projeto_id]["estado"] = "falhou"
            PROJECT_STATE[projeto_id]["erro"] = str(exc)
        raise HTTPException(
            status_code=502,
            detail=(
                "Não foi possível executar o workflow de pesquisa bibliográfica: "
                f"{type(exc).__name__}"
            )
        )


@app.get("/workflow/projeto/{projeto_id}")
def consultar_projeto(projeto_id: str):
    """
    Consulta o estado e resultados de um projeto workflow já executado.
    (Em produção, ler de base de dados persistente.)
    """
    projeto = PROJECT_STATE.get(projeto_id)
    if not projeto:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    return projeto
