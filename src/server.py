"""
MCP Server for RhoDesign

Provides both synchronous and asynchronous (submit) APIs for RNA structure-to-sequence design.
"""

from fastmcp import FastMCP
from pathlib import Path
from typing import Optional, List, Dict, Any
import sys
import json
import os
import subprocess
import time

# Setup paths
SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
CONFIGS_DIR = MCP_ROOT / "configs"

# Add scripts to path for imports
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import job_manager
from loguru import logger

# Create MCP server
mcp = FastMCP("RhoDesign")


def _run_model_job_sync(
    *,
    script_path: str,
    args: Dict[str, Any],
    job_name: str,
    expected_artifacts: List[str],
    artifact_paths: List[str],
    timeout_seconds: int = 600,
) -> dict:
    """Run a model script through the job manager and wait for its artifacts."""
    submitted = job_manager.submit_job(
        script_path=script_path,
        args=args,
        job_name=job_name,
        expected_artifacts=expected_artifacts,
        artifact_paths=artifact_paths,
    )
    if submitted.get("status") != "submitted":
        return submitted

    job_id = submitted["job_id"]
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        status = job_manager.get_job_status(job_id)
        state = status.get("status")
        if state == "completed":
            result = job_manager.get_job_result(job_id)
            if result.get("status") == "success":
                return result
            return {
                "status": "error",
                "job_id": job_id,
                "error": result.get("error", "completed job has no valid result"),
            }
        if state in {"failed", "cancelled", "error"}:
            log_payload = job_manager.get_job_log(job_id, tail=100)
            log_lines = log_payload.get("log_lines", [])
            detail = result_detail(log_lines) or status.get("error") or f"job {state}"
            return {
                "status": "error",
                "job_id": job_id,
                "error": detail,
                "log_tail": log_lines,
            }
        time.sleep(0.25)

    job_manager.cancel_job(job_id)
    return {
        "status": "error",
        "job_id": job_id,
        "error": f"prediction timed out after {timeout_seconds} seconds",
    }


def result_detail(log_lines: List[str]) -> str:
    """Return a concise failure detail from the end of a job log."""
    nonempty = [line.strip() for line in log_lines if line.strip()]
    for line in reversed(nonempty):
        lowered = line.lower()
        if any(
            token in lowered
            for token in ("error", "exception", "traceback", "not found", "unsupported")
        ):
            return line
    return nonempty[-1] if nonempty else ""


# ==============================================================================
# Job Management Tools (for async operations)
# ==============================================================================

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """
    Get the status of a submitted job.

    Args:
        job_id: The job ID returned from a submit_* function

    Returns:
        Dictionary with job status, timestamps, and any errors
    """
    return job_manager.get_job_status(job_id)


@mcp.tool()
def get_job_result(job_id: str) -> dict:
    """
    Get the results of a completed job.

    Args:
        job_id: The job ID of a completed job

    Returns:
        Dictionary with the job results or error if not completed
    """
    return job_manager.get_job_result(job_id)


@mcp.tool()
def get_job_log(job_id: str, tail: int = 50) -> dict:
    """
    Get log output from a running or completed job.

    Args:
        job_id: The job ID to get logs for
        tail: Number of lines from end (default: 50, use 0 for all)

    Returns:
        Dictionary with log lines and total line count
    """
    return job_manager.get_job_log(job_id, tail)


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """
    Cancel a running job.

    Args:
        job_id: The job ID to cancel

    Returns:
        Success or error message
    """
    return job_manager.cancel_job(job_id)


@mcp.tool()
def list_jobs(status: Optional[str] = None) -> dict:
    """
    List all submitted jobs.

    Args:
        status: Filter by status (pending, running, completed, failed, cancelled)

    Returns:
        List of jobs with their status
    """
    return job_manager.list_jobs(status)


# ==============================================================================
# Synchronous Tools (for fast operations < 10 min)
# ==============================================================================

@mcp.tool()
def predict_rna_sequence_with_ss(
    pdb_file: str,
    ss_file: str,
    output_file: Optional[str] = None,
    device: int = 0,
    temperature: float = 1.0
) -> dict:
    """
    Generate RNA sequence from 3D structure with secondary structure constraints.

    Fast operation suitable for single sequences (about 6-8 seconds including
    model load on the tested T4).
    For batch processing, use submit_batch_rna_prediction.

    Args:
        pdb_file: Path to PDB file containing 3D RNA structure
        ss_file: Path to .npy file containing secondary structure contact map
        output_file: Optional basename for the FASTA inside the job directory
        device: CUDA device ID (CPU inference is unsupported)
        temperature: Sampling temperature for sequence generation

    Returns:
        Dictionary with predicted sequence, recovery rate, and metadata
    """
    try:
        if not Path(pdb_file).is_file():
            raise FileNotFoundError(pdb_file)
        if not Path(ss_file).is_file():
            raise FileNotFoundError(ss_file)
        output_path = (
            job_manager.validate_output_file(output_file)
            if output_file
            else job_manager.output_path(None, ".fasta")
        )
        result = _run_model_job_sync(
            script_path="scripts/rna_structure_to_sequence_with_ss.py",
            args={
                "pdb": pdb_file,
                "ss": ss_file,
                "output": output_path,
                "metadata-output": str(Path(output_path).with_suffix(".json")),
                "device": device,
                "temperature": temperature,
            },
            job_name=f"sync_with_ss_{Path(pdb_file).stem}",
            expected_artifacts=["result.fasta", "result.json"],
            artifact_paths=[
                output_path,
                str(Path(output_path).with_suffix(".json")),
            ],
        )
        if result.get("status") != "success":
            return result
        payload = result.get("result")
        if not isinstance(payload, dict):
            raise ValueError("prediction job returned no result object")
        return {"status": "success", **payload}

    except FileNotFoundError as e:
        return {
            "status": "error",
            "error": f"File not found: {e}",
            "suggestion": "Check that input files exist and paths are correct"
        }
    except Exception as e:
        logger.error(f"RNA sequence prediction with SS failed: {e}")
        return {
            "status": "error",
            "error": str(e),
            "suggestion": "Check logs for detailed error information"
        }


@mcp.tool()
def predict_rna_sequence_no_ss(
    pdb_file: str,
    output_file: Optional[str] = None,
    device: int = 0,
    temperature: float = 1.0
) -> dict:
    """
    Generate RNA sequence from 3D structure only (no secondary structure constraints).

    Fast operation suitable for single sequences (about 6-8 seconds including
    model load on the tested T4).
    For batch processing, use submit_batch_rna_prediction.

    Args:
        pdb_file: Path to PDB file containing 3D RNA structure
        output_file: Optional basename for the FASTA inside the job directory
        device: CUDA device ID (CPU inference is unsupported)
        temperature: Sampling temperature for sequence generation

    Returns:
        Dictionary with predicted sequence, recovery rate, and metadata
    """
    try:
        if not Path(pdb_file).is_file():
            raise FileNotFoundError(pdb_file)
        output_path = (
            job_manager.validate_output_file(output_file)
            if output_file
            else job_manager.output_path(None, ".fasta")
        )
        result = _run_model_job_sync(
            script_path="scripts/rna_structure_to_sequence_no_ss.py",
            args={
                "pdb": pdb_file,
                "output": output_path,
                "metadata-output": str(Path(output_path).with_suffix(".json")),
                "device": device,
                "temperature": temperature,
            },
            job_name=f"sync_no_ss_{Path(pdb_file).stem}",
            expected_artifacts=["result.fasta", "result.json"],
            artifact_paths=[
                output_path,
                str(Path(output_path).with_suffix(".json")),
            ],
        )
        if result.get("status") != "success":
            return result
        payload = result.get("result")
        if not isinstance(payload, dict):
            raise ValueError("prediction job returned no result object")
        return {"status": "success", **payload}

    except FileNotFoundError as e:
        return {
            "status": "error",
            "error": f"File not found: {e}",
            "suggestion": "Check that input files exist and paths are correct"
        }
    except Exception as e:
        logger.error(f"RNA sequence prediction without SS failed: {e}")
        return {
            "status": "error",
            "error": str(e),
            "suggestion": "Check logs for detailed error information"
        }


# ==============================================================================
# Submit Tools (for long-running operations > 10 min)
# ==============================================================================

@mcp.tool()
def submit_rna_sequence_prediction_with_ss(
    pdb_file: str,
    ss_file: str,
    output_dir: Optional[str] = None,
    device: int = 0,
    temperature: float = 1.0,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit RNA sequence generation with secondary structure for background processing.

    Use this for batch processing or when you want to run predictions in the background.
    Returns a job_id for tracking. Use get_job_status() to monitor progress.

    Args:
        pdb_file: Path to PDB file containing 3D RNA structure
        ss_file: Path to .npy file containing secondary structure contact map
        output_dir: Optional relative subdirectory hint inside the job directory
        device: CUDA device ID (CPU inference is unsupported)
        temperature: Sampling temperature for sequence generation
        job_name: Optional name for the job (for easier tracking)

    Returns:
        Dictionary with job_id for tracking. Use:
        - get_job_status(job_id) to check progress
        - get_job_result(job_id) to get results when completed
        - get_job_log(job_id) to see execution logs
    """
    script_path = "scripts/rna_structure_to_sequence_with_ss.py"

    output_path = job_manager.output_path(output_dir, ".fasta")
    return job_manager.submit_job(
        script_path=script_path,
        args={
            "pdb": pdb_file,
            "ss": ss_file,
            "output": output_path,
            "metadata-output": str(Path(output_path).with_suffix(".json")),
            "device": device,
            "temperature": temperature
        },
        job_name=job_name or f"rna_predict_with_ss_{Path(pdb_file).stem}",
        expected_artifacts=["result.fasta", "result.json"],
        artifact_paths=[output_path, str(Path(output_path).with_suffix(".json"))],
    )


@mcp.tool()
def submit_rna_sequence_prediction_no_ss(
    pdb_file: str,
    output_dir: Optional[str] = None,
    device: int = 0,
    temperature: float = 1.0,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit RNA sequence generation without secondary structure for background processing.

    Use this for batch processing or when you want to run predictions in the background.
    Returns a job_id for tracking.

    Args:
        pdb_file: Path to PDB file containing 3D RNA structure
        output_dir: Optional relative subdirectory hint inside the job directory
        device: CUDA device ID (CPU inference is unsupported)
        temperature: Sampling temperature for sequence generation
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the prediction job
    """
    script_path = "scripts/rna_structure_to_sequence_no_ss.py"

    output_path = job_manager.output_path(output_dir, ".fasta")
    return job_manager.submit_job(
        script_path=script_path,
        args={
            "pdb": pdb_file,
            "output": output_path,
            "metadata-output": str(Path(output_path).with_suffix(".json")),
            "device": device,
            "temperature": temperature
        },
        job_name=job_name or f"rna_predict_no_ss_{Path(pdb_file).stem}",
        expected_artifacts=["result.fasta", "result.json"],
        artifact_paths=[output_path, str(Path(output_path).with_suffix(".json"))],
    )


@mcp.tool()
def submit_rna_batch_evaluation(
    test_dir: str,
    ss_dir: str,
    output_dir: Optional[str] = None,
    max_files: Optional[int] = None,
    device: int = 0,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch RNA sequence evaluation for background processing.

    Processes multiple RNA structures and evaluates sequence generation performance.
    This operation can take 10+ minutes for large datasets.

    Args:
        test_dir: Directory containing test PDB files
        ss_dir: Directory containing secondary structure files (.npy)
        output_dir: Optional relative subdirectory hint inside the job directory
        max_files: Maximum number of files to process (optional)
        device: CUDA device ID (CPU inference is unsupported)
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the batch evaluation
    """
    script_path = "scripts/rna_batch_evaluation.py"

    output_path = job_manager.output_path(output_dir, ".json")
    return job_manager.submit_job(
        script_path=script_path,
        args={
            "test_dir": test_dir,
            "ss_dir": ss_dir,
            "output": output_path,
            "max_files": max_files,
            "device": device
        },
        job_name=job_name or f"batch_eval_{Path(test_dir).name}",
        expected_artifacts=["result.json"],
        artifact_paths=[output_path],
    )


# ==============================================================================
# Batch Processing Tools
# ==============================================================================

@mcp.tool()
def submit_batch_rna_prediction(
    input_files: List[str],
    prediction_type: str = "with_ss",
    ss_files: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    device: int = 0,
    temperature: float = 1.0,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch RNA sequence prediction for multiple structures.

    Processes multiple PDB files in a single job. Suitable for:
    - Processing many RNA structures at once
    - Large-scale sequence generation
    - Serial processing of independent structures on the exclusive GPU

    Args:
        input_files: List of PDB file paths to process
        prediction_type: Type of prediction ("with_ss" or "no_ss")
        ss_files: List of secondary structure files (required if prediction_type="with_ss")
        output_dir: Optional relative subdirectory hint inside the job directory
        device: CUDA device ID (CPU inference is unsupported)
        temperature: Sampling temperature for all predictions
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch job
    """
    # Validate inputs
    if prediction_type not in {"with_ss", "no_ss"}:
        return {
            "status": "error",
            "error": "prediction_type must be 'with_ss' or 'no_ss'",
        }
    if not input_files:
        return {"status": "error", "error": "input_files must not be empty"}
    if any("," in str(path) for path in input_files + (ss_files or [])):
        return {
            "status": "error",
            "error": "batch file paths containing commas are unsupported",
        }
    if any(not Path(path).is_file() for path in input_files):
        return {"status": "error", "error": "one or more input_files do not exist"}
    if prediction_type == "with_ss" and not ss_files:
        return {
            "status": "error",
            "error": "ss_files required when prediction_type='with_ss'"
        }

    if prediction_type == "with_ss" and len(input_files) != len(ss_files):
        return {
            "status": "error",
            "error": "Number of PDB files must match number of SS files"
        }
    if prediction_type == "with_ss" and any(not Path(path).is_file() for path in ss_files):
        return {"status": "error", "error": "one or more ss_files do not exist"}

    output_path = job_manager.output_path(output_dir, ".json")
    output_root = job_manager.output_dir_path(output_dir)
    record_paths = [
        f"{output_root}/{index:04d}_{Path(path).stem}.fasta"
        for index, path in enumerate(input_files)
    ]
    record_args = []
    for record_path in record_paths:
        record_args.extend(["--record-output", record_path])

    # Determine which script to use
    if prediction_type == "with_ss":
        extra_args = [
            "--pdb-list",
            ",".join(input_files),
            "--ss-list",
            ",".join(ss_files or []),
            "--prediction-type",
            prediction_type,
        ] + record_args
        script_path = "scripts/rna_batch_prediction.py"
        args = {
            "output": output_path,
            "output-dir": output_root,
            "device": device,
            "temperature": temperature,
        }
    else:
        script_path = "scripts/rna_batch_prediction.py"
        extra_args = [
            "--pdb-list",
            ",".join(input_files),
            "--prediction-type",
            prediction_type,
        ] + record_args
        args = {
            "output": output_path,
            "output-dir": output_root,
            "device": device,
            "temperature": temperature,
        }

    return job_manager.submit_job(
        script_path=script_path,
        args=args,
        job_name=job_name or f"batch_{prediction_type}_{len(input_files)}_files",
        expected_artifacts=[
            Path(path).name for path in record_paths
        ] + ["result.json"],
        extra_args=extra_args,
        artifact_paths=record_paths + [output_path],
    )


# ==============================================================================
# Utility Tools
# ==============================================================================

@mcp.tool()
def validate_rna_structure(pdb_file: str) -> dict:
    """
    Validate RNA structure file format and content.

    Args:
        pdb_file: Path to PDB file to validate

    Returns:
        Dictionary with validation results
    """
    try:
        requested = Path(pdb_file)
        if not requested.is_file():
            return {"status": "error", "valid": False, "error": f"PDB file not found: {requested}"}
        python_path = Path(
            os.environ.get(
                "RHO_DESIGN_PYTHON",
                str(MCP_ROOT / "env_py39" / "bin" / "python"),
            )
        )
        if not python_path.is_file():
            return {
                "status": "error",
                "valid": False,
                "error": f"RhoDesign model interpreter not found: {python_path}",
            }
        completed = subprocess.run(
            [str(python_path), str(SCRIPTS_DIR / "validate_structure.py"), "--pdb", str(requested)],
            cwd=str(MCP_ROOT),
            env={
                **os.environ,
                "PYTHONPATH": str(SCRIPTS_DIR),
                "RHO_DESIGN_REPO": os.environ.get(
                    "RHO_DESIGN_REPO",
                    str(MCP_ROOT / "repo" / "RhoDesign"),
                ),
            },
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        try:
            payload = json.loads(completed.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError) as exc:
            detail = completed.stderr.strip() or completed.stdout.strip() or "no output"
            return {
                "status": "error",
                "valid": False,
                "error": f"validator exited {completed.returncode} without JSON: {detail[:1000]}",
            }
        if completed.returncode != 0:
            return {
                "status": "error",
                "valid": False,
                "error": payload.get("error", f"validator exited {completed.returncode}"),
            }
        return {"status": "success", **payload}

    except subprocess.TimeoutExpired:
        return {"status": "error", "valid": False, "error": "structure validation timed out"}
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "valid": False
        }


@mcp.tool()
def get_example_data() -> dict:
    """
    Get information about available example datasets for testing.

    Returns:
        Dictionary with example files and their descriptions
    """
    examples_dir = MCP_ROOT / "examples" / "data"

    if not examples_dir.exists():
        return {
            "status": "error",
            "error": "Examples directory not found",
            "suggestion": "Check if examples/data directory exists"
        }

    try:
        example_files = []
        for file_path in examples_dir.iterdir():
            if file_path.is_file():
                example_files.append({
                    "name": file_path.name,
                    "path": str(file_path),
                    "size": file_path.stat().st_size,
                    "type": file_path.suffix
                })

        return {
            "status": "success",
            "examples_directory": str(examples_dir),
            "files": example_files,
            "total_files": len(example_files)
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }


@mcp.tool()
def get_available_configs() -> dict:
    """
    Get information about available configuration files.

    Returns:
        Dictionary with available configurations
    """
    if not CONFIGS_DIR.exists():
        return {
            "status": "error",
            "error": "Configs directory not found"
        }

    try:
        configs = []
        for config_file in CONFIGS_DIR.glob("*.json"):
            try:
                with open(config_file) as f:
                    config_data = json.load(f)

                configs.append({
                    "name": config_file.name,
                    "path": str(config_file),
                    "description": config_data.get(
                        "description",
                        config_data.get("_description", "No description"),
                    ),
                    "model_type": config_data.get("model", {}).get("type", "unknown")
                })
            except Exception as e:
                configs.append({
                    "name": config_file.name,
                    "path": str(config_file),
                    "error": f"Failed to parse: {e}"
                })

        return {
            "status": "success",
            "configs_directory": str(CONFIGS_DIR),
            "configurations": configs,
            "total_configs": len(configs)
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }


# ==============================================================================
# Entry Point
# ==============================================================================

if __name__ == "__main__":
    mcp.run()
