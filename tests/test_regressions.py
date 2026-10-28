import ast
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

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


def test_cpu_device_is_rejected_with_actionable_error():
    from lib.model_contract import resolve_cuda_device

    with pytest.raises(ValueError, match="CUDA"):
        resolve_cuda_device(-1, cuda_available=True, device_count=1)


def test_cuda_device_must_exist():
    from lib.model_contract import resolve_cuda_device

    with pytest.raises(ValueError, match="device"):
        resolve_cuda_device(2, cuda_available=True, device_count=2)


def test_nested_config_is_normalized_and_explicit_overrides_win():
    from lib.config import build_effective_config

    nested = {
        "model": {"checkpoint": "/models/from-file.pth"},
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
    output_dir = tmp_path / "caller-output"
    fake_python = tmp_path / "env_py39" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(
        """#!/bin/sh
set -eu
out=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--output" ]; then shift; out="$1"; fi
  shift
done
mkdir -p "$(dirname "$out")"
printf '>test\\nACGU\\n' > "$out"
printf '{"predicted_sequence":"ACGU","recovery_rate":1.0}\\n' > "${out%.*}.json"
"""
    )
    fake_python.chmod(0o755)

    manager = JobManager(jobs_dir=jobs_root, python_path=fake_python)
    output_path = manager.output_path(str(output_dir), ".fasta")
    submitted = manager.submit_job(
        script_path=str(PROJECT_ROOT / "scripts" / "rna_structure_to_sequence_no_ss.py"),
        args={"output": output_path},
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


def test_missing_model_interpreter_is_reported_in_job_log(tmp_path):
    from jobs.manager import JobManager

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


def test_submit_batch_rejects_invalid_enum_and_empty_inputs():
    from server import submit_batch_rna_prediction

    result = submit_batch_rna_prediction.fn(
        input_files=[],
        prediction_type="bogus",
        ss_files=[],
    )
    assert result["status"] == "error"
    assert "prediction_type" in result["error"] or "input_files" in result["error"]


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

    result = predict_rna_sequence_no_ss.fn("examples/data/2zh6_B.pdb", device=-1)
    assert result["status"] == "error"
    assert "CPU" in result["error"] or "CUDA" in result["error"] or "torch" in result["error"].lower()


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


def test_quick_setup_provisions_upstream_and_model_env(tmp_path):
    clone = tmp_path / "rhodesign_mcp"
    shutil.copytree(
        PROJECT_ROOT,
        clone,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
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
