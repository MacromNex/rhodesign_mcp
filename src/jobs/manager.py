"""Job management for long-running tasks."""

import uuid
import json
import subprocess
import threading
import re
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List, Union
from enum import Enum
from loguru import logger
import os
import signal
import shutil
import tempfile


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_JOB_ID_RE = re.compile(r"^[0-9a-f]{8}$")


def validate_job_id(job_id: str) -> str:
    """Return a valid generated job ID or raise without touching the filesystem."""
    if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id):
        raise ValueError("invalid job_id: expected eight lowercase hexadecimal characters")
    return job_id


class JobManager:
    """Manages asynchronous job execution."""

    def __init__(
        self,
        jobs_dir: Path = None,
        python_path: Optional[Path] = None,
        output_root: Optional[Path] = None,
    ):
        self.jobs_dir = jobs_dir or Path(__file__).parent.parent.parent / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        configured_output_root = output_root or os.environ.get(
            "RHO_DESIGN_OUTPUT_ROOT", str(self.jobs_dir)
        )
        self.output_root = Path(configured_output_root).resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        default_python = Path(__file__).parent.parent.parent / "env_py39" / "bin" / "python"
        self.python_path = python_path or Path(
            os.environ.get("RHO_DESIGN_PYTHON", str(default_python))
        )
        self._job_slots = threading.BoundedSemaphore(1)
        self._state_lock = threading.Lock()
        self._metadata_lock = threading.RLock()
        self._cancelled_jobs = set()
        self._running_jobs: Dict[str, subprocess.Popen] = {}
        self._job_threads: Dict[str, threading.Thread] = {}

    def submit_job(
        self,
        script_path: str,
        args: Dict[str, Any],
        job_name: str = None,
        expected_artifacts: Optional[List[str]] = None,
        extra_args: Optional[List[str]] = None,
        artifact_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Submit a new job for background execution.

        Args:
            script_path: Path to the script to run
            args: Arguments to pass to the script
            job_name: Optional name for the job

        Returns:
            Dict with job_id and status
        """
        job_id = str(uuid.uuid4())[:8]
        job_dir = self.jobs_dir / job_id
        resolved_args = self._resolve_value(args, job_id, job_dir)
        resolved_extra_args = [
            self._resolve_value(value, job_id, job_dir) for value in (extra_args or [])
        ]
        resolved_artifact_paths = [
            str(self._resolve_value(value, job_id, job_dir))
            for value in (artifact_paths or [])
        ]
        for artifact_path in resolved_artifact_paths:
            self._validate_artifact_path(artifact_path)
        archived_names = [
            Path(path).name for path in resolved_artifact_paths
        ] or [Path(name).name for name in (expected_artifacts or [])]
        for artifact_name in archived_names:
            self._validate_artifact_name(artifact_name)

        # Save job metadata
        job_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "job_id": job_id,
            "job_name": job_name or f"job_{job_id}",
            "script": script_path,
            "args": resolved_args,
            "status": JobStatus.PENDING.value,
            "submitted_at": datetime.now().isoformat(),
            "started_at": None,
            "completed_at": None,
            "error": None,
            "expected_artifacts": archived_names,
            "artifact_paths": resolved_artifact_paths,
        }

        self._save_metadata(job_id, metadata)

        # Start job in background
        self._start_job(
            job_id,
            script_path,
            resolved_args,
            job_dir,
            archived_names,
            resolved_extra_args,
            resolved_artifact_paths,
        )

        return {
            "status": "submitted",
            "job_id": job_id,
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress."
        }

    @staticmethod
    def _resolve_value(value: Any, job_id: str, job_dir: Path) -> Any:
        if isinstance(value, str):
            return value.replace("{job_id}", job_id).replace("{job_dir}", str(job_dir))
        if isinstance(value, dict):
            return {
                key: JobManager._resolve_value(item, job_id, job_dir)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                JobManager._resolve_value(item, job_id, job_dir) for item in value
            ]
        return value

    def _confined_output_path(self, requested: Union[str, Path]) -> Path:
        candidate = Path(requested)
        if not candidate.is_absolute():
            candidate = self.output_root / candidate
        resolved = candidate.resolve()
        root = self.output_root.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(
                f"output path must stay under {root}: {resolved}"
            )
        return resolved

    def output_dir_path(self, output_dir: Optional[str]) -> str:
        """Resolve a caller output directory within the configured output root."""
        if not output_dir:
            return "{job_dir}/output"
        return str(self._confined_output_path(output_dir))

    def validate_output_file(self, output_file: Union[str, Path]) -> str:
        """Validate an explicit output file name and location."""
        resolved = self._confined_output_path(output_file)
        if resolved.name in {"metadata.json", "job.log"}:
            raise ValueError(f"reserved output filename: {resolved.name}")
        return str(resolved)

    def _validate_artifact_path(self, artifact_path: Union[str, Path]) -> None:
        resolved = Path(artifact_path).resolve()
        job_root = self.jobs_dir.resolve()
        output_root = self.output_root.resolve()
        if job_root not in resolved.parents and output_root not in resolved.parents:
            raise ValueError(
                "artifact path must stay under the job or output root: "
                f"{resolved}"
            )
        self._validate_artifact_name(resolved.name)

    @staticmethod
    def _validate_artifact_name(artifact_name: str) -> None:
        if artifact_name in {"metadata.json", "job.log"}:
            raise ValueError(f"reserved artifact filename: {artifact_name}")

    def output_path(self, output_dir: Optional[str], suffix: str) -> str:
        """Return a placeholder path that submit_job resolves after allocating a job."""
        if output_dir:
            return str(self._confined_output_path(output_dir) / f"result{suffix}")
        return "{job_dir}/result" + suffix

    def _start_job(
        self,
        job_id: str,
        script_path: str,
        args: Dict,
        job_dir: Path,
        expected_artifacts: List[str],
        extra_args: List[str],
        artifact_paths: List[str],
    ):
        """Start job execution in background thread."""
        def run_job_locked():
            with self._state_lock:
                if job_id in self._cancelled_jobs:
                    metadata = self._load_metadata(job_id)
                    metadata["status"] = JobStatus.CANCELLED.value
                    metadata["completed_at"] = datetime.now().isoformat()
                    self._save_metadata(job_id, metadata)
                    self._job_threads.pop(job_id, None)
                    self._cancelled_jobs.discard(job_id)
                    return

            metadata = self._load_metadata(job_id)
            metadata["status"] = JobStatus.RUNNING.value
            metadata["started_at"] = datetime.now().isoformat()
            self._save_metadata(job_id, metadata)

            try:
                # Resolve script path - ensure it's absolute (capture script_path in closure)
                resolved_script_path = script_path
                if not os.path.isabs(resolved_script_path):
                    # If relative, assume it's relative to project root
                    project_root = Path(__file__).parent.parent.parent
                    resolved_script_path = str(project_root / resolved_script_path)

                # Build command with the configured model interpreter.
                python_path = self.python_path
                if not python_path.is_file():
                    raise FileNotFoundError(
                        f"RhoDesign model interpreter not found: {python_path}. "
                        "Run quick_setup.sh or set the model environment path."
                    )

                cmd = [str(python_path), resolved_script_path]
                cmd.extend(extra_args)

                # Convert args to command line arguments
                for key, value in args.items():
                    if value is not None:
                        # Handle different argument formats
                        if key == "output":
                            cmd.extend(["--output", str(value)])
                        else:
                            cmd.extend([f"--{key}", str(value)])

                # Set working directory to project root for script imports
                project_root = Path(__file__).parent.parent.parent

                # Set up environment
                env = os.environ.copy()
                env["PYTHONPATH"] = str(project_root) + ":" + env.get("PYTHONPATH", "")

                # Run script
                log_file = job_dir / "job.log"
                with open(log_file, 'w') as log:
                    with self._state_lock:
                        if job_id in self._cancelled_jobs:
                            metadata["status"] = JobStatus.CANCELLED.value
                            return
                        process = subprocess.Popen(
                            cmd,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            cwd=str(project_root),
                            env=env
                        )
                        self._running_jobs[job_id] = process

                    logger.info(f"Job {job_id} started with PID {process.pid}")
                    logger.info(f"Command: {' '.join(cmd)}")

                    # Wait for completion
                    return_code = process.wait()

                if return_code == 0:
                    missing = [
                        path
                        for path in artifact_paths
                        if not Path(path).is_file() or Path(path).stat().st_size == 0
                    ]
                    if missing:
                        metadata["status"] = JobStatus.FAILED.value
                        metadata["error"] = (
                            "required artifact missing or empty: " + ", ".join(missing)
                        )
                        logger.error(f"Job {job_id}: {metadata['error']}")
                    else:
                        for path in artifact_paths:
                            source = Path(path)
                            destination = job_dir / source.name
                            if source.resolve() != destination.resolve():
                                shutil.copy2(source, destination)
                        metadata["status"] = JobStatus.COMPLETED.value
                        logger.info(f"Job {job_id} completed successfully")
                else:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = f"Process exited with code {return_code}"
                    logger.error(f"Job {job_id} failed with code {return_code}")

            except Exception as e:
                with self._state_lock:
                    cancellation_requested = job_id in self._cancelled_jobs
                if cancellation_requested:
                    metadata["status"] = JobStatus.CANCELLED.value
                    metadata["error"] = None
                else:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = str(e)
                log_path = job_dir / "job.log"
                log_path.write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
                logger.error(f"Job {job_id} failed: {e}")

            finally:
                with self._state_lock:
                    if job_id in self._cancelled_jobs:
                        metadata["status"] = JobStatus.CANCELLED.value
                        metadata["error"] = None
                    metadata["completed_at"] = datetime.now().isoformat()
                    self._save_metadata(job_id, metadata)
                    self._running_jobs.pop(job_id, None)
                    self._job_threads.pop(job_id, None)
                    self._cancelled_jobs.discard(job_id)

        def run_job():
            with self._job_slots:
                run_job_locked()

        # Start thread
        thread = threading.Thread(target=run_job, daemon=True)
        thread.start()
        self._job_threads[job_id] = thread

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a submitted job."""
        try:
            validate_job_id(job_id)
        except ValueError as e:
            return {"status": "error", "error": str(e)}
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        result = {
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "status": metadata["status"],
            "submitted_at": metadata.get("submitted_at"),
            "started_at": metadata.get("started_at"),
            "completed_at": metadata.get("completed_at")
        }

        if metadata["status"] == JobStatus.FAILED.value:
            result["error"] = metadata.get("error")

        return result

    def get_job_result(self, job_id: str) -> Dict[str, Any]:
        """Get results of a completed job."""
        try:
            validate_job_id(job_id)
        except ValueError as e:
            return {"status": "error", "error": str(e)}
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        if metadata["status"] != JobStatus.COMPLETED.value:
            return {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata['status']}"
            }

        job_dir = self.jobs_dir / job_id
        expected = [
            Path(name).name
            for name in (metadata.get("expected_artifacts") or ["result.json"])
            if Path(name).suffix.lower() == ".json"
        ]
        if not expected:
            return {"status": "error", "error": "no JSON result artifact is expected"}
        for artifact_name in expected:
            result_file = job_dir / artifact_name
            if not result_file.is_file() or result_file.stat().st_size == 0:
                continue
            try:
                with result_file.open(encoding="utf-8") as handle:
                    payload = json.load(handle)
                return {"status": "success", "result": payload}
            except (json.JSONDecodeError, OSError) as exc:
                return {
                    "status": "error",
                    "error": f"invalid artifact {artifact_name}: {exc}",
                }
        return {
            "status": "error",
            "error": f"required artifact missing or empty: {', '.join(expected)}",
        }

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        """Get log output from a job."""
        try:
            validate_job_id(job_id)
        except ValueError as e:
            return {"status": "error", "error": str(e)}
        if not isinstance(tail, int) or isinstance(tail, bool) or tail < 0:
            return {"status": "error", "error": "tail must be a non-negative integer"}
        job_dir = self.jobs_dir / job_id
        log_file = job_dir / "job.log"

        if not log_file.exists():
            return {"status": "error", "error": f"Log not found for job {job_id}"}

        try:
            with open(log_file, 'r') as f:
                lines = f.readlines()

            if tail > 0:
                log_lines = lines[-tail:]
            else:
                log_lines = lines

            return {
                "status": "success",
                "job_id": job_id,
                "log_lines": log_lines,
                "total_lines": len(lines)
            }
        except Exception as e:
            return {"status": "error", "error": f"Failed to read log: {e}"}

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Cancel a running job."""
        try:
            validate_job_id(job_id)
        except ValueError as e:
            return {"status": "error", "error": str(e)}

        with self._state_lock:
            metadata = self._load_metadata(job_id)
            if not metadata:
                return {"status": "error", "error": f"Job {job_id} not found"}
            current_status = metadata.get("status")
            if current_status in [JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value]:
                return {"status": "error", "error": f"Job {job_id} already {current_status}"}
            self._cancelled_jobs.add(job_id)
            metadata["status"] = JobStatus.CANCELLED.value
            metadata["completed_at"] = datetime.now().isoformat()
            self._save_metadata(job_id, metadata)
            process = self._running_jobs.get(job_id)

        if process is not None:
            try:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            except Exception as e:
                return {"status": "error", "error": f"Failed to cancel job: {e}"}

        return {"status": "success", "message": f"Job {job_id} cancelled"}

    def list_jobs(self, status: Optional[str] = None) -> Dict[str, Any]:
        """List all jobs, optionally filtered by status."""
        jobs = []
        try:
            for job_dir in self.jobs_dir.iterdir():
                if job_dir.is_dir():
                    metadata = self._load_metadata(job_dir.name)
                    if metadata:
                        if status is None or metadata["status"] == status:
                            jobs.append({
                                "job_id": metadata["job_id"],
                                "job_name": metadata.get("job_name"),
                                "status": metadata["status"],
                                "submitted_at": metadata.get("submitted_at"),
                                "script": metadata.get("script")
                            })

            # Sort by submission time (newest first)
            jobs.sort(key=lambda x: x.get("submitted_at", ""), reverse=True)

            return {"status": "success", "jobs": jobs, "total": len(jobs)}
        except Exception as e:
            return {"status": "error", "error": f"Failed to list jobs: {e}"}

    def cleanup_old_jobs(self, max_age_days: int = 7) -> Dict[str, Any]:
        """Clean up old completed jobs."""
        cutoff_time = datetime.now().timestamp() - (max_age_days * 24 * 3600)
        cleaned = 0

        try:
            for job_dir in self.jobs_dir.iterdir():
                if job_dir.is_dir():
                    metadata = self._load_metadata(job_dir.name)
                    if metadata:
                        # Parse submission time
                        try:
                            submit_time = datetime.fromisoformat(metadata["submitted_at"]).timestamp()
                            status = metadata["status"]

                            # Only clean up completed/failed/cancelled jobs older than cutoff
                            if (submit_time < cutoff_time and
                                status in [JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value]):

                                shutil.rmtree(job_dir)
                                cleaned += 1
                                logger.info(f"Cleaned up old job {job_dir.name}")
                        except Exception as e:
                            logger.warning(f"Failed to parse job {job_dir.name}: {e}")

            return {"status": "success", "cleaned_jobs": cleaned}
        except Exception as e:
            return {"status": "error", "error": f"Failed to cleanup jobs: {e}"}

    def _save_metadata(self, job_id: str, metadata: Dict):
        """Save job metadata to disk."""
        validate_job_id(job_id)
        meta_file = self.jobs_dir / job_id / "metadata.json"
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        with self._metadata_lock:
            temp_path = None
            try:
                fd, temp_path = tempfile.mkstemp(
                    prefix="metadata.", suffix=".tmp", dir=str(meta_file.parent)
                )
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(metadata, handle, indent=2)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_path, meta_file)
                temp_path = None
            except Exception as e:
                logger.error(f"Failed to save metadata for job {job_id}: {e}")
            finally:
                if temp_path:
                    try:
                        os.unlink(temp_path)
                    except FileNotFoundError:
                        pass

    def _load_metadata(self, job_id: str) -> Optional[Dict]:
        """Load job metadata from disk."""
        try:
            validate_job_id(job_id)
        except ValueError:
            return None
        meta_file = self.jobs_dir / job_id / "metadata.json"
        with self._metadata_lock:
            if meta_file.exists():
                try:
                    with open(meta_file, encoding="utf-8") as handle:
                        return json.load(handle)
                except Exception as e:
                    logger.error(f"Failed to load metadata for job {job_id}: {e}")
        return None


# Global job manager instance
job_manager = JobManager()
