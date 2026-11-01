import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _model_script_paths():
    return [
        SCRIPTS_DIR / "rna_structure_to_sequence_with_ss.py",
        SCRIPTS_DIR / "rna_structure_to_sequence_no_ss.py",
        SCRIPTS_DIR / "rna_batch_evaluation.py",
    ]


def _method_calls(path):
    tree = ast.parse(path.read_text())
    return [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]


def _function_calls(path):
    tree = ast.parse(path.read_text())
    return [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]


def test_model_scripts_use_pinned_upstream_sample_api():
    assert "sample" in _method_calls(
        SCRIPTS_DIR / "lib" / "model_contract.py"
    )
    for path in _model_script_paths():
        calls = _method_calls(path)
        assert "generate" not in calls, path
        assert "run_model_sample" in _function_calls(path), path


def test_model_scripts_add_pinned_upstream_source_before_imports():
    for path in _model_script_paths():
        text = path.read_text()
        assert "upstream_source_path" in text, path
    helper = (SCRIPTS_DIR / "lib" / "model_contract.py").read_text()
    assert "RHO_DESIGN_REPO" in helper


def test_example_scripts_use_verified_checkpoint_loader():
    for path in sorted((PROJECT_ROOT / "examples").glob("use_case_*.py")):
        text = path.read_text()
        assert "load_checkpoint(model, args.checkpoint, device)" in text, path
        assert "torch.load(" not in text, path
        assert "resolve_cuda_device(" in text, path


def test_model_args_match_upstream_constructor_contract():
    from lib.model_contract import ModelArgs

    args = ModelArgs()
    expected = {
        "encoder_layers": 3,
        "encoder_attention_heads": 4,
        "encoder_embed_dim": 512,
        "encoder_ffn_embed_dim": 512,
        "decoder_layers": 3,
        "decoder_attention_heads": 4,
        "decoder_embed_dim": 512,
        "decoder_ffn_embed_dim": 512,
        "gvp_top_k_neighbors": 15,
        "gvp_node_hidden_dim_vector": 256,
        "gvp_node_hidden_dim_scalar": 512,
        "gvp_edge_hidden_dim_scalar": 32,
        "gvp_edge_hidden_dim_vector": 1,
        "gvp_num_encoder_layers": 3,
        "gvp_dropout": 0.1,
    }
    for name, value in expected.items():
        assert getattr(args, name) == value, name


def test_model_args_config_overrides_are_validated_and_applied():
    from lib.model_contract import build_model_args

    args = build_model_args({"encoder_layers": 5, "dropout": 0.2})
    assert args.encoder_layers == 5
    assert args.dropout == 0.2
    with pytest.raises(ValueError, match="unsupported"):
        build_model_args({"not_a_real_field": 1})


def test_checkpoint_directory_can_be_configured_without_repo_symlink(
    monkeypatch, tmp_path
):
    from lib.model_contract import default_checkpoint_path

    monkeypatch.setenv("RHO_DESIGN_CHECKPOINT_DIR", str(tmp_path / "models"))
    assert default_checkpoint_path("ss_apexp_best.pth") == str(
        tmp_path / "models" / "ss_apexp_best.pth"
    )


def test_cpu_device_is_rejected_with_actionable_error():
    from lib.model_contract import resolve_cuda_device

    with pytest.raises(ValueError, match="CUDA"):
        resolve_cuda_device(-1, cuda_available=True, device_count=1)


def test_cuda_device_must_exist():
    from lib.model_contract import resolve_cuda_device

    with pytest.raises(ValueError, match="device"):
        resolve_cuda_device(2, cuda_available=True, device_count=2)


def test_checkpoint_loader_supports_verified_torch_1_12(monkeypatch, tmp_path):
    import types
    import lib.model_contract as contract

    checkpoint = tmp_path / "no_ss_apexp_best.pth"
    checkpoint.write_bytes(b"official-checkpoint-fixture")

    class FakeTorch(types.ModuleType):
        __version__ = "1.12.1"
        def __init__(self):
            super().__init__("torch")
            self.calls = []
        def load(self, path, **kwargs):
            self.calls.append((path, kwargs))
            return {"weight": "ok"}

    fake = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(contract, "OFFICIAL_CHECKPOINT_SHA256", {
        "no_ss_apexp_best.pth": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    })
    model = types.SimpleNamespace(load_state_dict=lambda state, strict: state)
    contract.load_checkpoint(model, checkpoint, "cpu")
    assert fake.calls


def test_checkpoint_loader_rejects_official_name_with_wrong_hash_on_torch2(
    monkeypatch, tmp_path
):
    import types
    import lib.model_contract as contract

    checkpoint = tmp_path / "no_ss_apexp_best.pth"
    checkpoint.write_bytes(b"not-the-official-file")
    fake_torch = types.SimpleNamespace(__version__="2.1.0", load=lambda *a, **k: {})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    model = types.SimpleNamespace(load_state_dict=lambda state, strict: state)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        contract.load_checkpoint(model, checkpoint, "cpu")


def test_nested_config_is_normalized_and_explicit_overrides_win():
    from lib.config import build_effective_config

    nested = {
        "model": {
            "checkpoint": "/models/from-file.pth",
            "args": {"encoder_layers": 9},
        },
        "inference": {"device": 0, "temperature": 0.25, "random_seed": 7},
        "output": {"format": "fasta"},
    }
    effective = build_effective_config(
        defaults={
            "model_checkpoint": "/models/default.pth",
            "device": -1,
            "temperature": 1.0,
            "random_seed": 1,
        },
        file_config=nested,
        explicit_overrides={"temperature": 1e-5},
    )
    assert effective["model_checkpoint"] == "/models/from-file.pth"
    assert effective["device"] == 0
    assert effective["temperature"] == 1e-5
    assert effective["random_seed"] == 7
    assert effective["model_args"]["encoder_layers"] == 9
    normalized_again = build_effective_config(
        defaults=effective,
        file_config=effective,
    )
    assert normalized_again["model_args"]["encoder_layers"] == 9


def test_cli_does_not_override_config_with_unset_defaults(tmp_path):
    python = Path(
        os.environ.get(
            "RHO_DESIGN_PYTHON",
            str(PROJECT_ROOT / "env_py39" / "bin" / "python"),
        )
    )
    if not python.is_file():
        pytest.skip("model environment is not installed")

    config = tmp_path / "no-ss.json"
    config.write_text(
        json.dumps(
            {
                "model": {
                    "checkpoint": str(
                        PROJECT_ROOT / "checkpoint" / "no_ss_apexp_best.pth"
                    )
                },
                "inference": {"device": -1, "temperature": 0.25},
            }
        )
    )
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "RHO_DESIGN_PYTHON": str(python),
        "RHO_DESIGN_REPO": str(PROJECT_ROOT / "repo" / "RhoDesign"),
    }
    result = subprocess.run(
        [
            str(python),
            str(SCRIPTS_DIR / "rna_structure_to_sequence_no_ss.py"),
            "--pdb",
            str(PROJECT_ROOT / "examples/data/2zh6_B.pdb"),
            "--config",
            str(config),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    combined = result.stdout + result.stderr
    assert "CPU inference is not supported" in combined, combined


def test_default_config_template_applies_supported_model_and_inference_keys():
    from lib.config import build_effective_config

    template = json.loads((PROJECT_ROOT / "configs/default_config.json").read_text())
    effective = build_effective_config(
        defaults={
            "model_checkpoint": "fallback.pth",
            "device": -1,
            "temperature": 1.0,
        },
        file_config=template,
    )
    assert effective["model_checkpoint"] == "checkpoint/ss_apexp_best.pth"
    assert effective["device"] == 0
    assert effective["temperature"] == 1.0


def test_job_id_rejects_path_traversal():
    from jobs.manager import validate_job_id

    with pytest.raises(ValueError, match="job_id"):
        validate_job_id("../canary-parent")


def test_job_log_traversal_is_rejected(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir()
    canary = tmp_path / "canary-parent"
    canary.mkdir()
    (canary / "job.log").write_text("must not be returned\n")

    manager = JobManager(jobs_dir=jobs_root)
    result = manager.get_job_log("../canary-parent", tail=0)
    assert result["status"] == "error"
    assert "invalid" in result["error"].lower()


def test_completed_job_without_artifact_is_not_success(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    job_dir = jobs_root / "deadbeef"
    job_dir.mkdir(parents=True)
    (job_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": "deadbeef",
                "status": "completed",
                "expected_artifacts": ["result.json"],
            }
        )
    )
    (job_dir / "job.log").write_text("completed without output\n")

    manager = JobManager(jobs_dir=jobs_root)
    result = manager.get_job_result("deadbeef")
    assert result["status"] == "error"
    assert "artifact" in result["error"].lower()


def test_real_batch_result_artifact_is_returned(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    job_dir = jobs_root / "deadbeef"
    job_dir.mkdir(parents=True)
    payload = {"results": [], "statistics": {"total_files": 0}}
    (job_dir / "result.json").write_text(json.dumps(payload))
    (job_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": "deadbeef",
                "status": "completed",
                "expected_artifacts": ["result.json"],
            }
        )
    )

    manager = JobManager(jobs_dir=jobs_root)
    result = manager.get_job_result("deadbeef")
    assert result == {"status": "success", "result": payload}


def test_submit_job_completes_only_after_archiving_artifacts(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    fake_python = tmp_path / "env_py39" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        """#!/bin/sh
set -eu
out=""
metadata=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output) shift; out="$1" ;;
    --metadata-output) shift; metadata="$1" ;;
  esac
  shift
done
printf '>test\\nACGU\\n' > "$out"
printf '{"predicted_sequence":"ACGU","recovery_rate":1.0,"output_file":"%s"}\\n' "$out" > "$metadata"
"""
    )
    fake_python.chmod(0o755)

    manager = JobManager(jobs_dir=jobs_root, python_path=fake_python)
    output_path = manager.output_path("caller-output", ".fasta")
    submitted = manager.submit_job(
        script_path=str(PROJECT_ROOT / "scripts" / "rna_structure_to_sequence_no_ss.py"),
        args={
            "output": output_path,
            "metadata-output": str(Path(output_path).with_suffix(".json")),
        },
        expected_artifacts=["result.fasta", "result.json"],
        artifact_paths=[output_path, str(Path(output_path).with_suffix(".json"))],
    )
    job_id = submitted["job_id"]
    for _ in range(50):
        status = manager.get_job_status(job_id)
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)
    assert status["status"] == "completed", status
    archived = jobs_root / job_id
    assert (archived / "result.fasta").is_file()
    assert (archived / "result.json").is_file()
    result = manager.get_job_result(job_id)
    assert result["status"] == "success"
    assert result["result"]["output_file"] == str(archived / "result.fasta")
    with (archived / "result.json").open("a") as handle:
        handle.write(" ")
    tampered = manager.get_job_result(job_id)
    assert tampered["status"] == "error"
    assert "hash mismatch" in tampered["error"]


def test_artifact_path_replacement_during_execution_is_detected(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    target = tmp_path / "attacker-target.fasta"
    fake_python = tmp_path / "env_py39" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        """#!/bin/sh
set -eu
out=""
metadata=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output) shift; out="$1" ;;
    --metadata-output) shift; metadata="$1" ;;
  esac
  shift
done
sleep 1
printf '>test\\nACGU\\n' > "$out"
printf '{"predicted_sequence":"ACGU","recovery_rate":1.0}\\n' > "$metadata"
"""
    )
    fake_python.chmod(0o755)

    manager = JobManager(jobs_dir=jobs_root, python_path=fake_python)
    output_path = manager.output_path(None, ".fasta")
    metadata_path = str(Path(output_path).with_suffix(".json"))
    submitted = manager.submit_job(
        script_path=str(PROJECT_ROOT / "scripts" / "rna_structure_to_sequence_no_ss.py"),
        args={"output": output_path, "metadata-output": metadata_path},
        expected_artifacts=["result.fasta", "result.json"],
        artifact_paths=[output_path, metadata_path],
    )
    job_id = submitted["job_id"]
    for _ in range(100):
        status = manager.get_job_status(job_id)
        if status["status"] == "running":
            break
        time.sleep(0.01)
    artifact_path = Path(manager._load_metadata(job_id)["artifact_paths"][0])
    if artifact_path.exists() or artifact_path.is_symlink():
        artifact_path.unlink()
    artifact_path.symlink_to(target)

    for _ in range(200):
        status = manager.get_job_status(job_id)
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.02)
    assert status["status"] == "failed", status
    assert "artifact path" in status.get("error", "").lower()


def test_json_finalization_does_not_follow_swapped_symlink(monkeypatch, tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    target = tmp_path / "do-not-touch.json"
    target.write_text("DO NOT TOUCH\n")
    fake_python = tmp_path / "env_py39" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        """#!/bin/sh
set -eu
out=""
metadata=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output) shift; out="$1" ;;
    --metadata-output) shift; metadata="$1" ;;
  esac
  shift
done
printf '>test\\nACGU\\n' > "$out"
printf '{"predicted_sequence":"ACGU","recovery_rate":1.0}\\n' > "$metadata"
"""
    )
    fake_python.chmod(0o755)

    context = {}
    original_replace = JobManager._replace_string_mapping
    swapped = False

    def replace_after_swap(value, mapping):
        nonlocal swapped
        if not swapped:
            for destination in mapping.values():
                if destination.endswith(".json"):
                    path = Path(destination)
                    if path.exists() or path.is_symlink():
                        path.unlink()
                    path.symlink_to(target)
                    swapped = True
                    break
        return original_replace(value, mapping)

    monkeypatch.setattr(
        JobManager, "_replace_string_mapping", staticmethod(replace_after_swap)
    )
    manager = JobManager(jobs_dir=jobs_root, python_path=fake_python)
    output_path = manager.output_path(None, ".fasta")
    submitted = manager.submit_job(
        script_path=str(PROJECT_ROOT / "scripts/rna_structure_to_sequence_no_ss.py"),
        args={
            "output": output_path,
            "metadata-output": str(Path(output_path).with_suffix(".json")),
        },
        expected_artifacts=["result.fasta", "result.json"],
        artifact_paths=[output_path, str(Path(output_path).with_suffix(".json"))],
    )
    context["job_id"] = submitted["job_id"]
    for _ in range(200):
        status = manager.get_job_status(context["job_id"])
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.02)

    assert swapped
    assert target.read_text() == "DO NOT TOUCH\n"


def test_failed_submission_closes_artifact_fds_and_removes_job_dir(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    manager = JobManager(jobs_dir=jobs_root)
    output_path = manager.output_path(None, ".fasta")
    metadata_path = str(Path(output_path).with_suffix(".json"))
    before = set(os.listdir("/proc/self/fd"))
    with pytest.raises(ValueError, match="null"):
        manager.submit_job(
            script_path="irrelevant.py",
            args={
                "output": output_path,
                "metadata-output": metadata_path,
                "bad": "\x00",
            },
            expected_artifacts=["result.fasta", "result.json"],
            artifact_paths=[output_path, metadata_path],
        )
    after = set(os.listdir("/proc/self/fd"))
    assert after - before == set()
    assert list(jobs_root.iterdir()) == []


def test_completed_result_rejects_symlink_without_hash_metadata(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    job_dir = jobs_root / "deadbeef"
    job_dir.mkdir(parents=True)
    external = tmp_path / "external.json"
    external.write_text(json.dumps({"predicted_sequence": "ATTACK"}))
    (job_dir / "result.json").symlink_to(external)
    (job_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": "deadbeef",
                "status": "completed",
                "expected_artifacts": ["result.json"],
            }
        )
    )

    manager = JobManager(jobs_dir=jobs_root)
    result = manager.get_job_result("deadbeef")
    assert result["status"] == "error"
    assert "symlink" in result["error"].lower() or "unsafe" in result["error"].lower()


def test_job_log_rejects_symlink(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    job_dir = jobs_root / "deadbeef"
    job_dir.mkdir(parents=True)
    external = tmp_path / "external.log"
    external.write_text("secret\n")
    (job_dir / "job.log").symlink_to(external)

    manager = JobManager(jobs_dir=jobs_root)
    result = manager.get_job_log("deadbeef")
    assert result["status"] == "error"
    assert "symlink" in result["error"].lower() or "unsafe" in result["error"].lower()


def test_job_metadata_rejects_symlink(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    job_dir = jobs_root / "deadbeef"
    job_dir.mkdir(parents=True)
    external = tmp_path / "external.json"
    external.write_text(
        json.dumps({"job_id": "deadbeef", "status": "completed"})
    )
    (job_dir / "metadata.json").symlink_to(external)

    manager = JobManager(jobs_dir=jobs_root)
    assert manager.get_job_status("deadbeef")["status"] == "error"


def test_metadata_output_preserves_existing_positional_wrapper_arguments():
    def parameters(path, function_name):
        tree = ast.parse(path.read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == function_name
        )
        return [argument.arg for argument in function.args.args]

    no_ss = parameters(
        SCRIPTS_DIR / "rna_structure_to_sequence_no_ss.py",
        "run_structure_to_sequence_no_ss",
    )
    with_ss = parameters(
        SCRIPTS_DIR / "rna_structure_to_sequence_with_ss.py",
        "run_structure_to_sequence_with_ss",
    )
    assert no_ss[:4] == ["pdb_file", "output_file", "config", "metadata_output"]
    assert with_ss[:4] == [
        "pdb_file",
        "ss_file",
        "output_file",
        "config",
    ]
    assert with_ss[4] == "metadata_output"


def test_json_output_basename_is_rejected_as_fasta_collision(tmp_path):
    from jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    with pytest.raises(ValueError, match="json"):
        manager.validate_output_file("prediction.json")


def test_jobs_are_serialized_for_the_exclusive_gpu(tmp_path):
    from jobs.manager import JobManager

    events_file = tmp_path / "events.log"
    fake_python = tmp_path / "env_py39" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        f"""#!/bin/sh
set -eu
printf 'start\\n' >> '{events_file}'
sleep 0.5
printf 'end\\n' >> '{events_file}'
"""
    )
    fake_python.chmod(0o755)

    manager = JobManager(jobs_dir=tmp_path / "jobs", python_path=fake_python)
    job_ids = [
        manager.submit_job(
            script_path=str(PROJECT_ROOT / "scripts" / "rna_structure_to_sequence_no_ss.py"),
            args={},
        )["job_id"]
        for _ in range(3)
    ]
    for job_id in job_ids:
        for _ in range(100):
            status = manager.get_job_status(job_id)
            if status["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.05)
        assert status["status"] == "completed", status

    active = 0
    max_active = 0
    for event in events_file.read_text().splitlines():
        active += 1 if event == "start" else -1
        max_active = max(max_active, active)
    assert max_active == 1


def test_pending_job_can_be_cancelled_before_start(tmp_path):
    from jobs.manager import JobManager

    events_file = tmp_path / "events.log"
    fake_python = tmp_path / "env_py39" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        f"""#!/bin/sh
set -eu
printf 'start\\n' >> '{events_file}'
sleep 0.5
printf 'end\\n' >> '{events_file}'
"""
    )
    fake_python.chmod(0o755)

    manager = JobManager(jobs_dir=tmp_path / "jobs", python_path=fake_python)
    first = manager.submit_job(script_path="irrelevant.py", args={})["job_id"]
    time.sleep(0.1)
    second = manager.submit_job(script_path="irrelevant.py", args={})["job_id"]
    cancelled = manager.cancel_job(second)
    assert cancelled["status"] == "success", cancelled

    for job_id in (first, second):
        for _ in range(100):
            status = manager.get_job_status(job_id)
            if status["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.05)
        assert status["status"] in {"completed", "cancelled"}, status

    assert events_file.read_text().splitlines() == ["start", "end"]
    assert manager.get_job_status(second)["status"] == "cancelled"


def test_job_metadata_reads_are_atomic_under_concurrent_writes(tmp_path):
    from jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    job_id = "deadbeef"
    manager._save_metadata(
        job_id,
        {"job_id": job_id, "status": "pending", "payload": ["x" * 256] * 1000},
    )
    errors = []

    def writer():
        for index in range(80):
            manager._save_metadata(
                job_id,
                {
                    "job_id": job_id,
                    "status": "running",
                    "payload": [f"{index}-" + "x" * 256] * 1000,
                },
            )

    def reader():
        for _ in range(400):
            metadata = manager._load_metadata(job_id)
            if not metadata:
                errors.append("missing or empty metadata")

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def test_output_paths_are_confined_and_reserved_artifacts_rejected(tmp_path):
    from jobs.manager import JobManager

    manager = JobManager(
        jobs_dir=tmp_path / "jobs",
    )
    with pytest.raises(ValueError, match="output_dir"):
        manager.output_path(str(tmp_path / "outside"), ".fasta")
    with pytest.raises(ValueError, match="basename"):
        manager.validate_output_file(tmp_path / "outside.fasta")
    with pytest.raises(ValueError, match="reserved"):
        manager.validate_output_file("metadata.json")
    with pytest.raises(ValueError, match="reserved"):
        manager._validate_artifact_path(tmp_path / "jobs" / "deadbeef" / "job.log")
    assert manager.output_dir_path("nested") == "{job_dir}/output/nested"
    assert manager.validate_output_file("prediction.fasta") == "{job_dir}/prediction.fasta"


def test_rejected_expected_artifacts_do_not_create_job_directory(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    manager = JobManager(jobs_dir=jobs_root)
    with pytest.raises(ValueError, match="reserved"):
        manager.submit_job(
            script_path="irrelevant.py",
            args={},
            expected_artifacts=["metadata.json"],
        )
    assert list(jobs_root.iterdir()) == []


def test_job_directory_is_private_to_the_server_user(tmp_path):
    from jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path="irrelevant.py",
        args={},
    )
    job_dir = manager.jobs_dir / submitted["job_id"]
    assert job_dir.stat().st_mode & 0o777 == 0o700


def test_missing_model_interpreter_is_reported_in_job_log(monkeypatch, tmp_path):
    from jobs.manager import JobManager

    missing_python = tmp_path / "missing-env" / "bin" / "python"
    monkeypatch.setenv("RHO_DESIGN_PYTHON", str(missing_python))
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(PROJECT_ROOT / "scripts" / "rna_structure_to_sequence_no_ss.py"),
        args={},
    )
    job_id = submitted["job_id"]
    for _ in range(50):
        status = manager.get_job_status(job_id)
        if status["status"] == "failed":
            break
        time.sleep(0.1)
    assert status["status"] == "failed"
    log = manager.get_job_log(job_id, tail=0)
    assert log["status"] == "success"
    assert "interpreter not found" in "".join(log["log_lines"])


def test_job_manager_honors_model_interpreter_env(monkeypatch, tmp_path):
    from jobs.manager import JobManager

    configured_python = tmp_path / "custom-env" / "bin" / "python"
    monkeypatch.setenv("RHO_DESIGN_PYTHON", str(configured_python))
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    assert manager.python_path == configured_python


def test_sync_predictions_delegate_to_model_environment(monkeypatch, tmp_path):
    import server

    class FakeJobManager:
        def __init__(self):
            self.submissions = []

        def output_path(self, output_dir, suffix):
            return str(tmp_path / f"result{suffix}")

        def validate_output_file(self, output_file):
            return str(output_file)

        def output_dir_path(self, output_dir):
            return str(tmp_path / "output")

        def submit_job(self, **kwargs):
            self.submissions.append(kwargs)
            return {
                "status": "submitted",
                "job_id": "deadbeef",
                "message": "submitted",
            }

        def get_job_status(self, job_id):
            return {"job_id": job_id, "status": "completed"}

        def get_job_result(self, job_id):
            return {
                "status": "success",
                "result": {
                    "predicted_sequence": "ACGU",
                    "recovery_rate": 1.0,
                },
            }

        def get_job_log(self, job_id, tail=50):
            return {"status": "success", "job_id": job_id, "log_lines": []}

    fake = FakeJobManager()
    monkeypatch.setattr(server, "job_manager", fake)
    pdb = str(PROJECT_ROOT / "examples/data/2zh6_B.pdb")
    ss = str(PROJECT_ROOT / "examples/data/2zh6_B.npy")

    no_ss = server.predict_rna_sequence_no_ss.fn(
        pdb,
        output_file="no_ss.fasta",
        device=0,
    )
    with_ss = server.predict_rna_sequence_with_ss.fn(
        pdb,
        ss,
        output_file="with_ss.fasta",
        device=0,
    )

    assert no_ss["status"] == "success"
    assert with_ss["status"] == "success"
    assert [entry["script_path"] for entry in fake.submissions] == [
        "scripts/rna_structure_to_sequence_no_ss.py",
        "scripts/rna_structure_to_sequence_with_ss.py",
    ]


def test_submit_batch_rejects_invalid_enum_and_empty_inputs():
    from server import submit_batch_rna_prediction

    result = submit_batch_rna_prediction.fn(
        input_files=[],
        prediction_type="bogus",
        ss_files=[],
    )
    assert result["status"] == "error"
    assert "prediction_type" in result["error"] or "input_files" in result["error"]


def test_batch_submission_uses_script_output_dir_flag(monkeypatch, tmp_path):
    import server

    captured = {}

    class FakeJobManager:
        def output_path(self, output_dir, suffix):
            return str(tmp_path / f"result{suffix}")

        def output_dir_path(self, output_dir):
            return "{job_dir}/output"

        def submit_job(self, **kwargs):
            captured.update(kwargs)
            return {"status": "submitted", "job_id": "deadbeef"}

    monkeypatch.setattr(server, "job_manager", FakeJobManager())
    result = server.submit_batch_rna_prediction.fn(
        input_files=[str(PROJECT_ROOT / "examples/data/2zh6_B.pdb")],
        prediction_type="with_ss",
        ss_files=[str(PROJECT_ROOT / "examples/data/2zh6_B.npy")],
    )
    assert result["status"] == "submitted"
    assert captured["args"]["output-dir"] == "{job_dir}/output"
    assert "output_dir" not in captured["args"]


def test_batch_submission_binds_each_record_fasta_to_a_descriptor(
    monkeypatch, tmp_path
):
    import server

    captured = {}

    class FakeJobManager:
        def output_path(self, output_dir, suffix):
            return "{job_dir}/output/result" + suffix

        def output_dir_path(self, output_dir):
            return "{job_dir}/output"

        def submit_job(self, **kwargs):
            captured.update(kwargs)
            return {"status": "submitted", "job_id": "deadbeef"}

    monkeypatch.setattr(server, "job_manager", FakeJobManager())
    inputs = [
        str(PROJECT_ROOT / "examples/data/2zh6_B.pdb"),
        str(PROJECT_ROOT / "examples/data/2zh6_B.pdb"),
    ]
    result = server.submit_batch_rna_prediction.fn(
        input_files=inputs,
        prediction_type="no_ss",
    )
    assert result["status"] == "submitted"
    record_paths = [
        "{job_dir}/output/0000_2zh6_B.fasta",
        "{job_dir}/output/0001_2zh6_B.fasta",
    ]
    assert captured["artifact_paths"] == [
        record_paths[0],
        record_paths[1],
        "{job_dir}/output/result.json",
    ]
    assert captured["expected_artifacts"] == [
        "0000_2zh6_B.fasta",
        "0001_2zh6_B.fasta",
        "result.json",
    ]
    extra_args = captured["extra_args"]
    bound_paths = [
        extra_args[index + 1]
        for index, value in enumerate(extra_args)
        if value == "--record-output"
    ]
    assert bound_paths == record_paths


def test_batch_artifact_extra_args_are_replaced_with_inherited_fds(tmp_path):
    from jobs.manager import JobManager

    jobs_root = tmp_path / "jobs"
    fake_python = tmp_path / "env_py39" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        """#!/bin/sh
set -eu
out=""
record=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output) shift; out="$1" ;;
    --record-output) shift; record="$1" ;;
  esac
  shift
done
printf '>record\\nACGU\\n' > "$record"
printf '{"record_output":"%s"}\\n' "$record" > "$out"
"""
    )
    fake_python.chmod(0o755)

    manager = JobManager(jobs_dir=jobs_root, python_path=fake_python)
    output_path = manager.output_path(None, ".json")
    record_path = "{job_dir}/output/0000_test.fasta"
    submitted = manager.submit_job(
        script_path="irrelevant.py",
        args={"output": output_path},
        extra_args=["--record-output", record_path],
        expected_artifacts=["0000_test.fasta", "result.json"],
        artifact_paths=[record_path, output_path],
    )
    job_id = submitted["job_id"]
    for _ in range(200):
        status = manager.get_job_status(job_id)
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.02)
    assert status["status"] == "completed", status
    archived = jobs_root / job_id
    assert (archived / "0000_test.fasta").is_file()
    result = manager.get_job_result(job_id)
    assert result["status"] == "success"
    assert result["result"]["record_output"] == str(
        archived / "0000_test.fasta"
    )


def test_batch_submission_rejects_comma_containing_paths():
    from server import submit_batch_rna_prediction

    result = submit_batch_rna_prediction.fn(
        input_files=["/data/a,b.pdb"],
        prediction_type="no_ss",
    )
    assert result["status"] == "error"
    assert "comma" in result["error"]


def test_integration_runner_does_not_count_dependency_errors_as_pass():
    from tests.run_integration_tests import MCPTestRunner

    runner = MCPTestRunner()
    runner.results["tests"] = {
        "dependency": {"status": "dependency_error"},
        "passed": {"status": "passed"},
    }
    report = json.loads(runner.generate_report())
    assert report["summary"]["passed"] == 1
    assert report["summary"]["failed"] == 1
    assert report["summary"]["production_ready"] is False
    assert report["summary"]["test_scope_passed"] is False


def test_integration_runner_unwraps_fastmcp_function_tools():
    from server import get_example_data
    from tests.run_integration_tests import tool_fn

    result = tool_fn(get_example_data)()
    assert result["status"] == "success"
    assert result["total_files"] == 3


def test_integration_runner_specific_tool_executes_imported_function():
    from tests.run_integration_tests import MCPTestRunner

    runner = MCPTestRunner()
    runner.test_specific_tool("get_example_data")
    result = runner.results["tests"]["specific_tool_get_example_data"]
    assert result["status"] == "passed", result


def test_integration_runner_specific_tool_skips_broad_gpu_suite(
    monkeypatch, tmp_path
):
    from tests.run_integration_tests import MCPTestRunner

    runner = MCPTestRunner()
    calls = []
    monkeypatch.setenv("RHO_DESIGN_TEST_REPORT", str(tmp_path / "report.json"))
    monkeypatch.setattr(runner, "test_server_startup", lambda: True)
    monkeypatch.setattr(
        runner, "test_example_data_availability", lambda: True
    )
    monkeypatch.setattr(
        runner, "test_utility_tools", lambda: calls.append("utility") or True
    )
    monkeypatch.setattr(
        runner, "test_job_management", lambda: calls.append("jobs") or True
    )
    for name in (
        "test_sync_tools",
        "test_submit_api_workflow",
        "test_batch_processing",
    ):
        monkeypatch.setattr(
            runner, name, lambda name=name: calls.append(name) or True
        )
    monkeypatch.setattr(
        runner,
        "test_specific_tool",
        lambda name: calls.append(f"specific:{name}"),
    )

    runner.run_all_tests(quick=False, specific_tool="get_example_data")
    assert calls == ["utility", "jobs", "specific:get_example_data"]


def test_integration_runner_writes_reports_outside_repository():
    from tests.run_integration_tests import default_report_path

    report_path = default_report_path()
    assert PROJECT_ROOT not in report_path.parents
    assert report_path.name.startswith("rhodesign_integration_")
    assert report_path.suffix == ".json"


def test_historical_reports_are_removed_from_tracked_tree():
    report_files = sorted(
        path.name for path in (PROJECT_ROOT / "reports").iterdir() if path.is_file()
    )
    assert report_files == ["README.md"]
    readme = (PROJECT_ROOT / "reports" / "README.md").read_text()
    assert "removed on 2026-11-01" in readme
    assert "withdrawn pass/readiness claims" in readme


def test_readme_commands_match_current_cli_and_existing_paths():
    readme = (PROJECT_ROOT / "README.md").read_text()
    configs = (PROJECT_ROOT / "configs" / "README.md").read_text()
    scripts = (PROJECT_ROOT / "scripts" / "README.md").read_text()
    assert "fastmcp install claude-code src/server.py --name RhoDesign" in readme
    assert "python src/server.py --help" not in readme
    assert "configs/custom_config.json" not in scripts
    assert "/tmp/rhodesign_my_config.json" in configs
    assert "// Use GPU" not in configs


def test_config_utility_reports_embedded_descriptions():
    from server import get_available_configs

    result = get_available_configs.fn()
    assert result["status"] == "success"
    assert len(result["configurations"]) == 4
    assert all(
        config.get("description") and config["description"] != "No description"
        for config in result["configurations"]
    )


def test_failed_tool_error_includes_dependency_message():
    from server import predict_rna_sequence_no_ss

    result = predict_rna_sequence_no_ss.fn(
        str(PROJECT_ROOT / "examples/data/2zh6_B.pdb"), device=-1
    )
    assert result["status"] == "error"
    assert any(
        token in result["error"].lower()
        for token in ("cpu", "cuda", "torch", "interpreter")
    )


def test_job_failure_detail_prefers_real_error_over_generic_hint():
    from server import result_detail

    detail = result_detail(
        [
            "Error during execution: CUDA out of memory",
            "Make sure you're running in the env_py39 environment with RhoDesign dependencies installed.",
        ]
    )
    assert "CUDA out of memory" in detail


def test_structure_validation_runs_in_model_environment(monkeypatch, tmp_path):
    from server import validate_rna_structure

    fake_python = tmp_path / "env_py39" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        """#!/bin/sh
set -eu
cat >/dev/null <<'EOS'
EOS
printf '%s\\n' '{"valid": true, "sequence_length": 34, "structure_shape": [34, 7, 3], "sequence": "ACGU"}'
"""
    )
    fake_python.chmod(0o755)
    monkeypatch.setenv("RHO_DESIGN_PYTHON", str(fake_python))
    result = validate_rna_structure.fn(str(PROJECT_ROOT / "examples/data/2zh6_B.pdb"))
    assert result["status"] == "success"
    assert result["valid"] is True
    assert result["sequence_length"] == 34


def test_structure_validation_rejects_missing_model_interpreter(monkeypatch, tmp_path):
    from server import validate_rna_structure

    missing = tmp_path / "env_py39" / "bin" / "python"
    monkeypatch.setenv("RHO_DESIGN_PYTHON", str(missing))
    result = validate_rna_structure.fn(str(PROJECT_ROOT / "examples/data/2zh6_B.pdb"))
    assert result["status"] == "error"
    assert result["valid"] is False
    assert "interpreter" in result["error"].lower()


def test_cli_test_entrypoint_passes_from_project_root():
    python = os.environ.get("PYTHON", sys.executable)
    result = subprocess.run(
        [python, "tests/test_server.py"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_quick_setup_pins_compatible_mcp_versions():
    text = (PROJECT_ROOT / "quick_setup.sh").read_text()
    assert "fastmcp==2.14.1" in text
    assert "mcp==1.30.0" in text
    assert "data.pyg.org/whl/torch-1.12.1+cu113.html" in text
    assert "torch-scatter==2.1.0" in text
    assert "grep -vE 'torch-(cluster|scatter|sparse|spline-conv)'" in text


def test_readme_uses_measured_recovery_and_zenodo_provenance():
    text = (PROJECT_ROOT / "README.md").read_text()
    assert "60-90%" not in text
    assert "52.8%" in text
    assert "10.5281/zenodo.13892413" in text
    assert "drive.google.com" not in text


def test_quick_setup_provisions_upstream_and_model_env(tmp_path):
    clone = tmp_path / "rhodesign_mcp"
    shutil.copytree(
        PROJECT_ROOT,
        clone,
        ignore=shutil.ignore_patterns(
            ".git",
            ".pytest_cache",
            "__pycache__",
            "*.pyc",
            "checkpoint",
            "env",
            "env_py39",
            "jobs",
            "repo",
        ),
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "mamba").write_text(
        """#!/bin/sh
set -eu
if [ "$1" = "create" ] || [ "$1" = "env" ]; then
  prefix=""
  while [ "$#" -gt 0 ]; do
    if [ "$1" = "-p" ]; then shift; prefix="$1"; fi
    shift
  done
  mkdir -p "$prefix/bin"
  cat > "$prefix/bin/python" <<'EOS'
#!/bin/sh
exit 0
EOS
  chmod +x "$prefix/bin/python"
  if [ -d "$prefix" ] && [ ! -e "$prefix/bin/pip" ]; then
    cat > "$prefix/bin/pip" <<'EOS'
#!/bin/sh
exit 0
EOS
    chmod +x "$prefix/bin/pip"
  fi
  exit 0
fi
exit 0
"""
    )
    (fake_bin / "mamba").chmod(0o755)
    (fake_bin / "git").write_text(
        """#!/bin/bash
set -eu
target="${@: -1}"
mkdir -p "$target/src"
printf 'name: RhoDesign\\n' > "$target/environment.yml"
exit 0
"""
    )
    (fake_bin / "git").chmod(0o755)

    env = {
        **os.environ,
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "TMPDIR": str(tmp_path / "tmp"),
    }
    result = subprocess.run(
        ["bash", "quick_setup.sh"],
        cwd=clone,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (clone / "repo" / "RhoDesign" / "environment.yml").is_file()
    assert (clone / "env_py39" / "bin" / "python").is_file()
