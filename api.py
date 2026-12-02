"""HTTP wrapper around the ClaimTrace checkers."""

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from grounded import check as check_with_rules


app = FastAPI(
    title="ClaimTrace",
    description="Check which claims in an AI answer are supported by a reference policy.",
    version="0.1.0",
)


class CheckRequest(BaseModel):
    reference: str = Field(min_length=1, description="Plain-text policy or reference document")
    answer: str = Field(min_length=1, description="AI answer to check")
    backend: Literal["rules", "model"] = "rules"


class ClaimResult(BaseModel):
    claim: str
    verdict: Literal["supported", "unsupported"]
    evidence: str | None
    reason: str
    similarity: float | None = None
    nli: dict[str, float] | None = None


class CheckResponse(BaseModel):
    backend: Literal["rules", "model"]
    results: list[ClaimResult]


@lru_cache(maxsize=1)
def get_model_checker():
    """Load the optional models on the first model request, then reuse them."""
    from model_checker import ModelChecker
    return ModelChecker()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/check", response_model=CheckResponse)
async def check_answer(request: CheckRequest) -> CheckResponse:
    if request.backend == "model":
        try:
            results = get_model_checker().check(request.reference, request.answer)
        except (ImportError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail="Model backend unavailable. Install requirements-model.txt and allow the first model download.",
            ) from exc
    else:
        results = check_with_rules(request.reference, request.answer)
    return CheckResponse(backend=request.backend, results=results)
