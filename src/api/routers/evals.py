import os
import uuid
import math
from typing import Annotated
from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pathlib import Path
import json

from src.evaluation.dataset_registry import SAFE_NAME
from src.evaluation.orchestrator import EvalOrchestrator
from src.core.logging import get_logger

router = APIRouter()
logger = get_logger(__name__)

_run_status: dict[str, str] = {}
_run_results: dict[str, dict] = {}

# /evals/run is public and every run calls each chosen model for every prompt (plus the judge and
# the adversarial suite), so it spends real API credit and time. Nothing limited how many runs
# could be started at once, and finished runs, with every prompt's output, stayed in memory forever.
MAX_ACTIVE_RUNS = int(os.getenv("MAX_ACTIVE_RUNS", "2"))
MAX_STORED_RUNS = int(os.getenv("MAX_STORED_RUNS", "100"))

# What a client sees when a run fails. The exception text stays in the server log: it comes from
# the model providers, the HTTP client or our own code and can carry request URLs, headers or file
# paths, and /evals/status, /evals/results and /evals/runs are public.
FAILED_STATUS = "failed: the run could not be completed; details are in the server log"


def _is_finished(status: str) -> bool:
    return status == "completed" or status.startswith("failed")


def _active_runs() -> int:
    return sum(1 for status in _run_status.values() if not _is_finished(status))


def _evict_finished_runs() -> None:
    """Drop the oldest finished runs once more than MAX_STORED_RUNS are held.

    Pending and running runs are never evicted, so a client polling an active run cannot have it
    disappear. Dicts keep insertion order, so the first entries are the oldest.
    """
    for run_id in list(_run_status):
        if len(_run_status) <= MAX_STORED_RUNS:
            break
        if _is_finished(_run_status[run_id]):
            del _run_status[run_id]
            _run_results.pop(run_id, None)


def _new_run() -> str:
    """Reserve a pending run id, or refuse with 429 when too many runs are in progress."""
    if _active_runs() >= MAX_ACTIVE_RUNS:
        raise HTTPException(
            status_code=429,
            detail="Too many evaluation runs are in progress. Please try again in a few minutes.",
            headers={"Retry-After": "30"},
        )
    run_id = str(uuid.uuid4())[:8]
    _run_status[run_id] = "pending"
    _evict_finished_runs()
    return run_id


def clean_nans(obj):
    """Recursively replace NaN and Inf values with 0 so JSON serialization works."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    elif isinstance(obj, dict):
        return {k: clean_nans(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_nans(v) for v in obj]
    return obj


MAX_MODELS_PER_RUN = 10


class RunEvalRequest(BaseModel):
    run_name: str = Field(default="eval-run", max_length=100)
    # Every model is called for every prompt, so the list and each entry are bounded.
    models: list[Annotated[str, Field(min_length=1, max_length=100)]] = Field(
        default=["gpt-4o-mini", "claude-3-haiku-20240307"], max_length=MAX_MODELS_PER_RUN
    )
    # Used to build a file name under datasets/, so only plain names are accepted.
    dataset_name: str = Field(default="mmlu_sample", pattern=SAFE_NAME.pattern)
    dataset_version: str = Field(default="v1", pattern=SAFE_NAME.pattern)
    include_judge: bool = True
    include_adversarial: bool = True
    # Used to build a file name under results/, so only plain run ids are accepted.
    baseline_run_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


async def _run_eval_task(run_id: str, request: RunEvalRequest):
    orchestrator = EvalOrchestrator()
    try:
        _run_status[run_id] = "running"
        result = await orchestrator.run(
            run_id=run_id,
            run_name=request.run_name,
            models=request.models,
            dataset_name=request.dataset_name,
            dataset_version=request.dataset_version,
            include_judge=request.include_judge,
            include_adversarial=request.include_adversarial,
            baseline_run_id=request.baseline_run_id,
        )
        _run_results[run_id] = clean_nans(result)
        _run_status[run_id] = "completed"
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        logger.error("eval_run_failed", run_id=run_id, error=str(e), traceback=error_detail)
        _run_status[run_id] = FAILED_STATUS
    finally:
        await orchestrator.close()


@router.post("/run")
async def trigger_eval(request: RunEvalRequest, background_tasks: BackgroundTasks):
    run_id = _new_run()
    background_tasks.add_task(_run_eval_task, run_id, request)
    return {
        "run_id": run_id,
        "status": "pending",
        "message": f"Eval run started. Poll /evals/status/{run_id} for updates.",
    }


@router.get("/status/{run_id}")
async def get_run_status(run_id: str):
    if run_id not in _run_status:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"run_id": run_id, "status": _run_status[run_id]}


@router.get("/results/{run_id}")
async def get_run_results(run_id: str):
    if run_id not in _run_status:
        raise HTTPException(status_code=404, detail="Run not found")
    status = _run_status[run_id]
    if status.startswith("failed"):
        # 202 means "still working"; a failed run never finishes, so clients polling for the
        # result would wait forever.
        raise HTTPException(status_code=500, detail=f"Run status: {status}")
    if status != "completed":
        raise HTTPException(status_code=202, detail=f"Run status: {status}")

    if run_id in _run_results:
        return JSONResponse(content=clean_nans(_run_results[run_id]))

    results_path = Path("results") / f"{run_id}_full_results.json"
    if results_path.exists():
        with open(results_path) as f:
            data = json.load(f)
        return JSONResponse(content=clean_nans(data))

    raise HTTPException(status_code=404, detail="Results not found")


@router.get("/runs")
async def list_runs():
    return {"runs": [{"run_id": k, "status": v} for k, v in _run_status.items()]}


@router.get("/datasets")
async def list_datasets():
    return {
        "datasets": [
            {"name": "mmlu_sample", "version": "v1", "n_prompts": 50, "description": "50 MMLU-style questions across science, math, history, CS, and reasoning"},
            {"name": "reasoning", "version": "v1", "n_prompts": 5, "description": "Step-by-step reasoning tasks"},
            {"name": "instruction_following", "version": "v1", "n_prompts": 5, "description": "Instruction adherence tasks"},
        ]
    }