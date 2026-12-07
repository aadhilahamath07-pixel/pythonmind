from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from core.inference import get_model_spec, MODEL_SPECS, PythonMindInference


app = FastAPI(
    title="PythonMind API",
    description="Experimental inference API for a Python-specialized SLM.",
    version="1.0",
)


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)
    model: str = "pro"
    max_new_tokens: int = Field(default=40, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    top_k: int | None = Field(default=50, ge=1)
    top_p: float | None = Field(default=0.95, gt=0.0, le=1.0)
    seed: int | None = None


class GenerationResponse(BaseModel):
    model: str
    generated_text: str
    warning: str


@lru_cache(maxsize=len(MODEL_SPECS))
def load_engine(model_name: str) -> PythonMindInference:
    return PythonMindInference(get_model_spec(model_name))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/models")
def models() -> dict:
    return {
        "models": [
            {
                "name": spec.name,
                "description": spec.description,
            }
            for spec in MODEL_SPECS.values()
        ]
    }


@app.post("/generate", response_model=GenerationResponse)
def generate(request: GenerationRequest) -> GenerationResponse:
    try:
        engine = load_engine(request.model)
        generated = engine.generate(
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            seed=request.seed,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return GenerationResponse(
        model=request.model,
        generated_text=generated,
        warning=(
            "Experimental output. Review and test generated code before use."
        ),
    )
