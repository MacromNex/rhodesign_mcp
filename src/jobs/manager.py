"""Job management for long-running tasks."""

import uuid
import json
import hashlib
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
import stat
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
    ):
        requested_jobs_dir = jobs_dir or Path(__file__).parent.parent.parent / "jobs"
        requested_jobs_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir = requested_jobs_dir.resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        jobs_stat = self.jobs_dir.stat()
        if jobs_stat.st_uid != os.geteuid() or jobs_stat.st_mode & 0o022:
            raise PermissionError(
                f"jobs directory must be owned by the server user and not "
                f"group/other writable: {self.jobs_dir}"
            )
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
        artifact_fds: Dict[str, int] = {}
        job_dir_created = False
        ownership_transferred = False
        try:
            resolved_args = self._resolve_value(args, job_id, job_dir)
            resolved_extra_args = [
                self._resolve_value(value, job_id, job_dir)
                for value in (extra_args or [])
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
            if len(set(archived_names)) != len(archived_names):
                raise ValueError("artifact filenames must be unique")

            # Save job metadata
            job_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
            job_dir_created = True
            job_stat = job_dir.stat()
            if job_stat.st_uid != os.geteuid() or job_stat.st_mode & 0o077:
                raise PermissionError(
                    f"unsafe job directory permissions: {job_dir}"
                )
            artifact_fds = self._prepare_artifact_fds(
                job_dir, resolved_artifact_paths
            )
            execution_args = self._replace_artifact_values(
                resolved_args, artifact_fds
            )
            execution_extra_args = self._replace_artifact_values(
                resolved_extra_args, artifact_fds
            )
            metadata = {
                "job_id": job_id,
                "job_name": job_name or f"job_{job_id}",
                "script": script_path,
                "args": resolved_args,
                "execution_outputs": {
                    path: f"/proc/self/fd/{fd}"
                    for path, fd in artifact_fds.items()
                },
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
                execution_args,
                job_dir,
                archived_names,
                execution_extra_args,
                resolved_artifact_paths,
                artifact_fds,
            )
            ownership_transferred = True
            return {
                "status": "submitted",
                "job_id": job_id,
                "message": (
                    f"Job submitted. Use get_job_status('{job_id}') "
                    "to check progress."
                ),
            }
        finally:
            if not ownership_transferred:
                self._close_fds(artifact_fds.values())
                if job_dir_created:
                    shutil.rmtree(job_dir, ignore_errors=True)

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

    def output_dir_path(self, output_dir: Optional[str]) -> str:
        """Return a job-local output directory from a relative caller hint."""
        if not output_dir:
            return "{job_dir}/output"
        requested = Path(output_dir)
        if requested.is_absolute() or ".." in requested.parts:
            raise ValueError("output_dir must be a relative path without '..'")
        return "{job_dir}/output/" + requested.as_posix()

    def validate_output_file(self, output_file: Union[str, Path]) -> str:
        """Return a job-local output file from a basename-only caller hint."""
        requested = Path(output_file)
        if requested.is_absolute() or len(requested.parts) != 1:
            raise ValueError("output_file must be a basename without directories")
        if requested.suffix.lower() == ".json":
            raise ValueError(
                "output_file must not use .json; that suffix is reserved for "
                "result metadata"
            )
        self._validate_artifact_name(requested.name)
        return "{job_dir}/" + requested.name

    def _validate_artifact_path(self, artifact_path: Union[str, Path]) -> None:
        resolved = Path(artifact_path).resolve()
        job_root = self.jobs_dir.resolve()
        if job_root not in resolved.parents:
            raise ValueError(
                f"artifact path must stay under the jobs root: {resolved}"
            )
        self._validate_artifact_name(resolved.name)

    @staticmethod
    def _validate_artifact_name(artifact_name: str) -> None:
        if artifact_name in {"metadata.json", "job.log"}:
            raise ValueError(f"reserved artifact filename: {artifact_name}")

    @staticmethod
    def _close_fds(fds) -> None:
        for fd in tuple(fds):
            try:
                os.close(fd)
            except OSError:
                pass

    def _prepare_artifact_fds(
        self, job_dir: Path, artifact_paths: List[str]
    ) -> Dict[str, int]:
        """Create artifact files through open directory descriptors."""
        if not artifact_paths:
            return {}
        job_dir = job_dir.resolve()
        root_fd = os.open(
            job_dir,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        directory_fds = {"": root_fd}
        artifact_fds: Dict[str, int] = {}
        try:
            for raw_path in artifact_paths:
                path = Path(raw_path).resolve()
                try:
                    relative = path.relative_to(job_dir)
                except ValueError as exc:
                    raise ValueError(
                        f"artifact path must stay under job directory: {path}"
                    ) from exc
                current_fd = root_fd
                key_parts = []
                for component in relative.parts[:-1]:
                    key_parts.append(component)
                    key = "/".join(key_parts)
                    if key not in directory_fds:
                        try:
                            os.mkdir(component, mode=0o700, dir_fd=current_fd)
                        except FileExistsError:
                            pass
                        directory_fds[key] = os.open(
                            component,
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=current_fd,
                        )
                    current_fd = directory_fds[key]
                self._validate_artifact_name(relative.name)
                fd = os.open(
                    relative.name,
                    os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=current_fd,
                )
                artifact_fds[str(path)] = fd
            return artifact_fds
        except Exception:
            for fd in artifact_fds.values():
                os.close(fd)
            raise
        finally:
            for fd in directory_fds.values():
                os.close(fd)

    @staticmethod
    def _replace_artifact_values(value: Any, artifact_fds: Dict[str, int]) -> Any:
        if isinstance(value, str):
            fd = artifact_fds.get(str(Path(value).resolve()))
            return f"/proc/self/fd/{fd}" if fd is not None else value
        if isinstance(value, dict):
            return {
                key: JobManager._replace_artifact_values(item, artifact_fds)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                JobManager._replace_artifact_values(item, artifact_fds)
                for item in value
            ]
        return value

    @staticmethod
    def _replace_string_mapping(value: Any, mapping: Dict[str, str]) -> Any:
        if isinstance(value, str):
            return mapping.get(value, value)
        if isinstance(value, dict):
            return {
                key: JobManager._replace_string_mapping(item, mapping)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                JobManager._replace_string_mapping(item, mapping)
                for item in value
            ]
        return value

    @staticmethod
    def _read_all_fd(fd: int) -> bytes:
        os.lseek(fd, 0, os.SEEK_SET)
        chunks = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)

    @staticmethod
    def _write_all_fd(fd: int, data: bytes) -> None:
        offset = 0
        while offset < len(data):
            written = os.write(fd, data[offset:])
            if written <= 0:
                raise OSError("short write while installing artifact")
            offset += written

    def _install_artifact_bytes(
        self, job_dir_fd: int, artifact_name: str, data: bytes
    ) -> None:
        temp_name = f".{artifact_name}.{uuid.uuid4().hex}.tmp"
        temp_fd = None
        installed = False
        try:
            temp_fd = os.open(
                temp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=job_dir_fd,
            )
            self._write_all_fd(temp_fd, data)
            os.fsync(temp_fd)
            os.close(temp_fd)
            temp_fd = None
            os.replace(
                temp_name,
                artifact_name,
                src_dir_fd=job_dir_fd,
                dst_dir_fd=job_dir_fd,
            )
            installed = True
            os.fsync(job_dir_fd)
        finally:
            if temp_fd is not None:
                os.close(temp_fd)
            if not installed:
                try:
                    os.unlink(temp_name, dir_fd=job_dir_fd)
                except FileNotFoundError:
                    pass

    def _archive_artifacts(
        self,
        job_dir: Path,
        artifact_paths: List[str],
        artifact_fds: Dict[str, int],
    ) -> tuple[List[str], Dict[str, str], List[str]]:
        errors: List[str] = []
        archived_paths: List[str] = []
        artifact_hashes: Dict[str, str] = {}
        fd_paths = {
            f"/proc/self/fd/{fd}": str(job_dir / Path(path).name)
            for path, fd in artifact_fds.items()
        }
        try:
            job_dir_fd = os.open(
                job_dir,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            )
        except OSError as exc:
            return [], {}, [f"cannot open job directory safely: {exc}"]

        try:
            for path in artifact_paths:
                lexical_path = Path(path)
                artifact_name = lexical_path.name
                self._validate_artifact_name(artifact_name)
                fd = artifact_fds.get(str(lexical_path))
                if fd is None:
                    errors.append(f"{path}: no inherited fd")
                    continue
                fd_stat = os.fstat(fd)
                if not stat.S_ISREG(fd_stat.st_mode):
                    errors.append(f"{path}: artifact is not a regular file")
                    continue
                try:
                    path_stat = os.lstat(lexical_path)
                except OSError:
                    errors.append(f"{path}: artifact path missing")
                    continue
                if (
                    not stat.S_ISREG(path_stat.st_mode)
                    or path_stat.st_dev != fd_stat.st_dev
                    or path_stat.st_ino != fd_stat.st_ino
                ):
                    errors.append(f"{path}: artifact path replaced")
                    continue
                if fd_stat.st_size == 0:
                    errors.append(f"{path}: artifact is empty")
                    continue
                try:
                    data = self._read_all_fd(fd)
                    if artifact_name.lower().endswith(".json"):
                        payload = json.loads(data.decode("utf-8"))
                        payload = self._replace_string_mapping(payload, fd_paths)
                        data = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
                    self._install_artifact_bytes(
                        job_dir_fd, artifact_name, data
                    )
                    destination = job_dir / artifact_name
                    archived_paths.append(str(destination))
                    artifact_hashes[str(destination)] = hashlib.sha256(data).hexdigest()
                except Exception as exc:
                    errors.append(f"{path}: failed to finalize artifact: {exc}")
        finally:
            os.close(job_dir_fd)
        return archived_paths, artifact_hashes, errors

    def _read_job_file(self, job_id: str, filename: str) -> bytes:
        job_dir = self.jobs_dir / job_id
        try:
            job_dir_fd = os.open(
                job_dir,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            )
        except OSError as exc:
            raise OSError(f"cannot open job directory safely: {exc}") from exc
        file_fd = None
        try:
            try:
                file_fd = os.open(
                    filename,
                    os.O_RDONLY | os.O_NOFOLLOW,
                    dir_fd=job_dir_fd,
                )
            except OSError as exc:
                raise OSError(f"unsafe {filename}: {exc}") from exc
            file_stat = os.fstat(file_fd)
            if not stat.S_ISREG(file_stat.st_mode):
                raise OSError(f"unsafe {filename}: not a regular file")
            return self._read_all_fd(file_fd)
        finally:
            if file_fd is not None:
                os.close(file_fd)
            os.close(job_dir_fd)

    def output_path(self, output_dir: Optional[str], suffix: str) -> str:
        """Return a placeholder path that submit_job resolves after allocating a job."""
        if output_dir:
            return self.output_dir_path(output_dir) + f"/result{suffix}"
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
        artifact_fds: Dict[str, int],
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
                            env=env,
                            pass_fds=tuple(artifact_fds.values()),
                        )
                        self._running_jobs[job_id] = process

                    logger.info(f"Job {job_id} started with PID {process.pid}")
                    logger.info(f"Command: {' '.join(cmd)}")

                    # Wait for completion
                    return_code = process.wait()

                if return_code == 0:
                    (
                        archived_paths,
                        artifact_hashes,
                        artifact_errors,
                    ) = self._archive_artifacts(
                        job_dir, artifact_paths, artifact_fds
                    )
                    if artifact_errors:
                        metadata["status"] = JobStatus.FAILED.value
                        metadata["error"] = "; ".join(artifact_errors)
                        logger.error(f"Job {job_id}: {metadata['error']}")
                    else:
                        metadata["artifact_paths"] = archived_paths
                        metadata["artifact_hashes"] = artifact_hashes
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
                try:
                    run_job_locked()
                finally:
                    for fd in artifact_fds.values():
                        try:
                            os.close(fd)
                        except OSError:
                            pass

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
            try:
                data = self._read_job_file(job_id, artifact_name)
                if not data:
                    continue
                expected_hash = (metadata.get("artifact_hashes") or {}).get(
                    str(result_file)
                )
                if expected_hash:
                    digest = hashlib.sha256(data).hexdigest()
                    if digest != expected_hash:
                        return {
                            "status": "error",
                            "error": f"artifact hash mismatch: {artifact_name}",
                        }
                payload = json.loads(data.decode("utf-8"))
                return {"status": "success", "result": payload}
            except OSError as exc:
                if isinstance(exc.__cause__, FileNotFoundError):
                    continue
                return {
                    "status": "error",
                    "error": f"unsafe artifact {artifact_name}: {exc}",
                }
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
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
        try:
            data = self._read_job_file(job_id, "job.log")
            lines = data.decode("utf-8").splitlines(keepends=True)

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
        except OSError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                return {
                    "status": "error",
                    "error": f"Log not found for job {job_id}",
                }
            return {
                "status": "error",
                "error": f"Failed to read log safely: {exc}",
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
        with self._metadata_lock:
            try:
                data = self._read_job_file(job_id, "metadata.json")
                return json.loads(data.decode("utf-8"))
            except OSError as exc:
                if not isinstance(exc.__cause__, FileNotFoundError):
                    logger.error(
                        f"Failed to load metadata safely for job {job_id}: {exc}"
                    )
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.error(f"Failed to parse metadata for job {job_id}: {exc}")
        return None


# Global job manager instance
job_manager = JobManager()
