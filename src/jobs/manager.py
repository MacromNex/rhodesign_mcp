"""Job management for long-running tasks."""

import uuid
import json
import subprocess
import threading
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
from enum import Enum
from loguru import logger
import os
import signal
import shutil


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobManager:
    """Manages asynchronous job execution."""

    def __init__(self, jobs_dir: Path = None):
        self.jobs_dir = jobs_dir or Path(__file__).parent.parent.parent / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._running_jobs: Dict[str, subprocess.Popen] = {}
        self._job_threads: Dict[str, threading.Thread] = {}

    def submit_job(
        self,
        script_path: str,
        args: Dict[str, Any],
        job_name: str = None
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
        job_dir.mkdir(parents=True, exist_ok=True)

        # Save job metadata
        metadata = {
            "job_id": job_id,
            "job_name": job_name or f"job_{job_id}",
            "script": script_path,
            "args": args,
            "status": JobStatus.PENDING.value,
            "submitted_at": datetime.now().isoformat(),
            "started_at": None,
            "completed_at": None,
            "error": None
        }

        self._save_metadata(job_id, metadata)

        # Start job in background
        self._start_job(job_id, script_path, args, job_dir)

        return {
            "status": "submitted",
            "job_id": job_id,
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress."
        }

    def _start_job(self, job_id: str, script_path: str, args: Dict, job_dir: Path):
        """Start job execution in background thread."""
        def run_job():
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

                # Build command - use the env_py39 with Python 3.9 and RhoDesign dependencies
                env_path = Path(__file__).parent.parent.parent / "env_py39"
                python_path = env_path / "bin" / "python"

                cmd = [str(python_path), resolved_script_path]

                # Convert args to command line arguments
                for key, value in args.items():
                    if value is not None:
                        # Handle different argument formats
                        if key == "output_dir":
                            # Ensure output goes to job directory
                            output_path = job_dir / "output"
                            output_path.mkdir(exist_ok=True)
                            cmd.extend([f"--{key}", str(output_path)])
                        elif key == "output_file":
                            # Set output file in job directory
                            if not value:
                                value = str(job_dir / "result.json")
                            cmd.extend([f"--{key}", str(value)])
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

                # Update status based on return code
                if return_code == 0:
                    metadata["status"] = JobStatus.COMPLETED.value
                    logger.info(f"Job {job_id} completed successfully")
                else:
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["error"] = f"Process exited with code {return_code}"
                    logger.error(f"Job {job_id} failed with code {return_code}")

            except Exception as e:
                metadata["status"] = JobStatus.FAILED.value
                metadata["error"] = str(e)
                logger.error(f"Job {job_id} failed: {e}")

            finally:
                metadata["completed_at"] = datetime.now().isoformat()
                self._save_metadata(job_id, metadata)
                self._running_jobs.pop(job_id, None)
                self._job_threads.pop(job_id, None)

        # Start thread
        thread = threading.Thread(target=run_job, daemon=True)
        thread.start()
        self._job_threads[job_id] = thread

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a submitted job."""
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
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        if metadata["status"] != JobStatus.COMPLETED.value:
            return {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata['status']}"
            }

        # Look for output files in job directory
        job_dir = self.jobs_dir / job_id

        # Try different possible output files
        result_files = [
            job_dir / "result.json",
            job_dir / "output.json",
            job_dir / "output" / "result.json"
        ]

        for result_file in result_files:
            if result_file.exists():
                try:
                    with open(result_file) as f:
                        result = json.load(f)
                    return {"status": "success", "result": result}
                except Exception as e:
                    logger.error(f"Failed to load result file {result_file}: {e}")

        # If no result file, return success with basic info
        return {
            "status": "success",
            "result": {
                "message": "Job completed successfully",
                "job_id": job_id,
                "output_dir": str(job_dir),
                "log_file": str(job_dir / "job.log")
            }
        }

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        """Get log output from a job."""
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
        # Check if job is running
        if job_id in self._running_jobs:
            process = self._running_jobs[job_id]
            try:
                # Try graceful termination first
                process.terminate()

                # Wait a bit for graceful shutdown
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # Force kill if it doesn't shut down gracefully
                    process.kill()
                    process.wait()

                # Update metadata
                metadata = self._load_metadata(job_id)
                if metadata:
                    metadata["status"] = JobStatus.CANCELLED.value
                    metadata["completed_at"] = datetime.now().isoformat()
                    self._save_metadata(job_id, metadata)

                return {"status": "success", "message": f"Job {job_id} cancelled"}

            except Exception as e:
                return {"status": "error", "error": f"Failed to cancel job: {e}"}

        # Check if job exists but isn't running
        metadata = self._load_metadata(job_id)
        if metadata:
            current_status = metadata.get("status")
            if current_status in [JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value]:
                return {"status": "error", "error": f"Job {job_id} already {current_status}"}
            else:
                return {"status": "error", "error": f"Job {job_id} not running (status: {current_status})"}

        return {"status": "error", "error": f"Job {job_id} not found"}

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
        meta_file = self.jobs_dir / job_id / "metadata.json"
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(meta_file, 'w') as f:
                json.dump(metadata, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save metadata for job {job_id}: {e}")

    def _load_metadata(self, job_id: str) -> Optional[Dict]:
        """Load job metadata from disk."""
        meta_file = self.jobs_dir / job_id / "metadata.json"
        if meta_file.exists():
            try:
                with open(meta_file) as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load metadata for job {job_id}: {e}")
        return None


# Global job manager instance
job_manager = JobManager()