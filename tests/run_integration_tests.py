#!/usr/bin/env python3
"""
Automated integration test runner for RhoDesign MCP server.

This script systematically tests the MCP server functionality including:
- Server startup and tool discovery
- Sync tool execution
- Submit API workflow
- Job management operations
- Batch processing
- Utility tools
- Error handling

Usage:
    python tests/run_integration_tests.py
    python tests/run_integration_tests.py --quick  # Run only essential tests
    python tests/run_integration_tests.py --tool predict_rna_sequence_with_ss  # Test specific tool
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import argparse

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import server
    from jobs.manager import job_manager

    # Import the actual tool functions directly to avoid async issues
    from server import (
        get_example_data, get_available_configs, validate_rna_structure,
        list_jobs, get_job_status, cancel_job, get_job_log, get_job_result,
        predict_rna_sequence_with_ss, predict_rna_sequence_no_ss,
        submit_rna_sequence_prediction_with_ss, submit_rna_sequence_prediction_no_ss,
        submit_batch_rna_prediction
    )
except ImportError as e:
    print(f"❌ Failed to import MCP server modules: {e}")
    print("Make sure you're running from the project root directory")
    sys.exit(1)


def tool_fn(tool):
    """Unwrap a FastMCP FunctionTool for direct in-process tests."""
    return getattr(tool, "fn", tool)


def default_report_path() -> Path:
    """Return a per-run report path outside the tracked repository."""
    return (
        Path(tempfile.gettempdir())
        / f"rhodesign_integration_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    )


class MCPTestRunner:
    """Comprehensive test runner for MCP server integration."""

    def __init__(self):
        self.results = {
            "test_date": datetime.now().isoformat(),
            "server_path": str(Path("src/server.py").resolve()),
            "tests": {},
            "issues": [],
            "summary": {}
        }
        self.test_data_dir = Path("examples/data")
        self.job_ids = []  # Track created jobs for cleanup
        self.issues = []  # Initialize issues list

    def log(self, message: str, level: str = "INFO"):
        """Log test progress."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {level}: {message}")

    def record_test(self, test_name: str, status: str, result: Any = None, error: str = None):
        """Record test result."""
        self.results["tests"][test_name] = {
            "status": status,
            "timestamp": datetime.now().isoformat(),
            "result": result,
            "error": error
        }

    def record_issue(self, issue: str, severity: str = "medium"):
        """Record an issue found during testing."""
        self.issues.append({
            "issue": issue,
            "severity": severity,
            "timestamp": datetime.now().isoformat()
        })

    def wait_for_job(self, job_id: str, timeout: float = 180.0) -> Dict[str, Any]:
        """Poll a submitted job until it reaches a terminal state."""
        deadline = time.monotonic() + timeout
        status = {}
        while time.monotonic() < deadline:
            status = tool_fn(get_job_status)(job_id)
            state = status.get("status")
            if state in {"completed", "failed", "cancelled"}:
                return status
            if state == "error":
                return status
            time.sleep(0.5)
        status = dict(status)
        status["timeout"] = True
        return status

    def test_server_startup(self) -> bool:
        """Test that MCP server starts and imports correctly."""
        self.log("Testing server startup...")

        try:
            # Test basic import
            from server import mcp

            # Test job manager
            from jobs.manager import job_manager

            self.record_test("server_startup", "passed", {"import": "success"})
            return True

        except Exception as e:
            self.record_test("server_startup", "failed", error=str(e))
            self.record_issue(f"Server startup failed: {e}", "critical")
            return False

    def test_example_data_availability(self) -> bool:
        """Test that example data files exist and are accessible."""
        self.log("Testing example data availability...")

        try:
            if not self.test_data_dir.exists():
                raise FileNotFoundError(f"Example data directory not found: {self.test_data_dir}")

            pdb_file = self.test_data_dir / "2zh6_B.pdb"
            ss_file = self.test_data_dir / "2zh6_B.npy"

            missing_files = []
            if not pdb_file.exists():
                missing_files.append(str(pdb_file))
            if not ss_file.exists():
                missing_files.append(str(ss_file))

            if missing_files:
                raise FileNotFoundError(f"Missing test files: {missing_files}")

            self.record_test("example_data", "passed", {
                "pdb_file": str(pdb_file),
                "ss_file": str(ss_file),
                "pdb_size": pdb_file.stat().st_size,
                "ss_size": ss_file.stat().st_size
            })
            return True

        except Exception as e:
            self.record_test("example_data", "failed", error=str(e))
            return False

    def test_utility_tools(self) -> bool:
        """Test utility tools that should work regardless of dependencies."""
        self.log("Testing utility tools...")

        success_count = 0
        total_tests = 0

        # Test get_example_data
        total_tests += 1
        try:
            result = tool_fn(get_example_data)()
            if isinstance(result, dict) and result.get("status") == "success":
                self.record_test("get_example_data", "passed", result)
                success_count += 1
            else:
                self.record_test("get_example_data", "failed", result)
        except Exception as e:
            self.record_test("get_example_data", "failed", error=str(e))

        # Test get_available_configs
        total_tests += 1
        try:
            result = tool_fn(get_available_configs)()
            if isinstance(result, dict) and result.get("status") == "success":
                self.record_test("get_available_configs", "passed", result)
                success_count += 1
            else:
                self.record_test("get_available_configs", "failed", result)
        except Exception as e:
            self.record_test("get_available_configs", "failed", error=str(e))

        # Test validate_rna_structure with valid file
        total_tests += 1
        try:
            pdb_file = str(self.test_data_dir / "2zh6_B.pdb")
            result = tool_fn(validate_rna_structure)(pdb_file)
            if result.get("status") == "success" and result.get("valid") is True:
                self.record_test("validate_rna_structure_valid", "passed", result)
                success_count += 1
            else:
                self.record_test("validate_rna_structure_valid", "blocked", result)
        except Exception as e:
            self.record_test("validate_rna_structure_valid", "failed", error=str(e))

        # Test validate_rna_structure with invalid file (should handle gracefully)
        total_tests += 1
        try:
            result = tool_fn(validate_rna_structure)("/nonexistent.pdb")
            if isinstance(result, dict) and result.get("status") == "error":
                self.record_test("validate_rna_structure_invalid", "passed", result)
                success_count += 1
            else:
                self.record_test("validate_rna_structure_invalid", "failed",
                                {"expected_error": True, "got": result})
        except Exception as e:
            self.record_test("validate_rna_structure_invalid", "failed", error=str(e))

        return success_count == total_tests

    def test_job_management(self) -> bool:
        """Test job management functionality."""
        self.log("Testing job management...")

        success_count = 0
        total_tests = 0

        # Test list_jobs (should work even if empty)
        total_tests += 1
        try:
            result = tool_fn(list_jobs)()
            if isinstance(result, dict) and "jobs" in result:
                self.record_test("list_jobs_empty", "passed", result)
                success_count += 1
            else:
                self.record_test("list_jobs_empty", "failed", result)
        except Exception as e:
            self.record_test("list_jobs_empty", "failed", error=str(e))

        # Test get_job_status with invalid job ID (should handle gracefully)
        total_tests += 1
        try:
            result = tool_fn(get_job_status)("invalid_job_123")
            if isinstance(result, dict) and result.get("status") == "error":
                self.record_test("get_job_status_invalid", "passed", result)
                success_count += 1
            else:
                self.record_test("get_job_status_invalid", "failed", result)
        except Exception as e:
            self.record_test("get_job_status_invalid", "failed", error=str(e))

        return success_count == total_tests

    def test_sync_tools(self) -> bool:
        """Test synchronous tools (may fail due to dependencies, but should handle gracefully)."""
        self.log("Testing sync tools...")

        success_count = 0
        total_tests = 0

        pdb_file = str(self.test_data_dir / "2zh6_B.pdb")
        ss_file = str(self.test_data_dir / "2zh6_B.npy")

        # Test predict_rna_sequence_with_ss
        total_tests += 1
        try:
            result = tool_fn(predict_rna_sequence_with_ss)(
                pdb_file=pdb_file,
                ss_file=ss_file
            )

            if isinstance(result, dict):
                if result.get("status") == "success":
                    self.record_test("predict_rna_sequence_with_ss", "passed", result)
                    success_count += 1
                elif result.get("status") == "error":
                    self.record_test("predict_rna_sequence_with_ss", "failed", result)
                else:
                    self.record_test("predict_rna_sequence_with_ss", "failed", result)
            else:
                self.record_test("predict_rna_sequence_with_ss", "failed", result)
        except Exception as e:
            self.record_test("predict_rna_sequence_with_ss", "failed", error=str(e))

        # Test predict_rna_sequence_no_ss
        total_tests += 1
        try:
            result = tool_fn(predict_rna_sequence_no_ss)(pdb_file=pdb_file)

            if isinstance(result, dict):
                if result.get("status") == "success":
                    self.record_test("predict_rna_sequence_no_ss", "passed", result)
                    success_count += 1
                elif result.get("status") == "error":
                    self.record_test("predict_rna_sequence_no_ss", "failed", result)
                else:
                    self.record_test("predict_rna_sequence_no_ss", "failed", result)
            else:
                self.record_test("predict_rna_sequence_no_ss", "failed", result)
        except Exception as e:
            self.record_test("predict_rna_sequence_no_ss", "failed", error=str(e))

        # Test with invalid file (should handle gracefully)
        total_tests += 1
        try:
            result = tool_fn(predict_rna_sequence_with_ss)(
                pdb_file="/nonexistent.pdb",
                ss_file=ss_file
            )

            if isinstance(result, dict) and result.get("status") == "error":
                self.record_test("predict_with_invalid_file", "passed", result)
                success_count += 1
            else:
                self.record_test("predict_with_invalid_file", "failed", result)
        except Exception as e:
            self.record_test("predict_with_invalid_file", "failed", error=str(e))

        return success_count == total_tests

    def test_submit_api_workflow(self) -> bool:
        """Test complete submit API workflow: submit -> status -> result."""
        self.log("Testing submit API workflow...")

        pdb_file = str(self.test_data_dir / "2zh6_B.pdb")
        ss_file = str(self.test_data_dir / "2zh6_B.npy")

        try:
            # 1. Submit job
            self.log("  Submitting job...")
            result = tool_fn(submit_rna_sequence_prediction_with_ss)(
                pdb_file=pdb_file,
                ss_file=ss_file,
                job_name="integration_test"
            )

            if not isinstance(result, dict) or result.get("status") != "submitted":
                self.record_test("submit_workflow", "failed",
                                {"step": "submit", "result": result})
                return False

            job_id = result.get("job_id")
            if not job_id:
                self.record_test("submit_workflow", "failed",
                                {"step": "submit", "error": "No job_id returned"})
                return False

            self.job_ids.append(job_id)
            self.log(f"  Job submitted with ID: {job_id}")

            # 2. Check status
            self.log("  Checking job status...")
            time.sleep(1)  # Give job a moment to start

            status_result = tool_fn(get_job_status)(job_id)

            if not isinstance(status_result, dict) or "status" not in status_result:
                self.record_test("submit_workflow", "failed",
                                {"step": "status", "result": status_result})
                return False

            job_status = status_result.get("status")
            self.log(f"  Job status: {job_status}")

            # 3. Wait for a terminal state; "running" is not a pass.
            final_status = self.wait_for_job(job_id)
            final_job_status = final_status.get("status")

            self.log(f"  Final job status: {final_job_status}")

            # 4. Test get_job_log regardless of status
            log_result = tool_fn(get_job_log)(job_id, tail=20)

            if final_job_status != "completed":
                self.record_test("submit_workflow", "failed", {
                    "submit": result,
                    "initial_status": status_result,
                    "final_status": final_status,
                    "log": log_result,
                })
                return False

            # 5. A completed job must expose a valid result artifact.
            result_data = tool_fn(get_job_result)(job_id)
            if result_data.get("status") != "success":
                self.record_test("submit_workflow", "failed", {
                    "submit": result,
                    "initial_status": status_result,
                    "final_status": final_status,
                    "log": log_result,
                    "result": result_data,
                })
                return False

            self.record_test("submit_workflow", "passed", {
                "submit": result,
                "initial_status": status_result,
                "final_status": final_status,
                "log": log_result,
                "result": result_data
            })

            return True

        except Exception as e:
            self.record_test("submit_workflow", "failed", error=str(e))
            return False

    def test_batch_processing(self) -> bool:
        """Test batch processing functionality."""
        self.log("Testing batch processing...")

        try:
            pdb_file = str(self.test_data_dir / "2zh6_B.pdb")
            ss_file = str(self.test_data_dir / "2zh6_B.npy")

            # Test batch submission
            result = tool_fn(submit_batch_rna_prediction)(
                input_files=[pdb_file],
                prediction_type="with_ss",
                ss_files=[ss_file],
                job_name="integration_test_batch"
            )

            if isinstance(result, dict) and result.get("status") == "submitted":
                job_id = result.get("job_id")
                if job_id:
                    self.job_ids.append(job_id)
                    final_status = self.wait_for_job(job_id)
                    if final_status.get("status") != "completed":
                        self.record_test("batch_processing", "failed", {
                            "submit": result,
                            "final_status": final_status,
                            "log": tool_fn(get_job_log)(job_id, tail=100),
                        })
                        return False
                    result_data = tool_fn(get_job_result)(job_id)
                    if result_data.get("status") != "success":
                        self.record_test("batch_processing", "failed", {
                            "submit": result,
                            "final_status": final_status,
                            "result": result_data,
                        })
                        return False
                    self.record_test("batch_processing", "passed", {
                        "submit": result,
                        "final_status": final_status,
                        "result": result_data,
                    })
                    return True

                self.record_test("batch_processing", "failed", result)
                return False
            else:
                self.record_test("batch_processing", "failed", result)
                return False

        except Exception as e:
            self.record_test("batch_processing", "failed", error=str(e))
            return False

    def cleanup_jobs(self):
        """Clean up any jobs created during testing."""
        self.log(f"Cleaning up {len(self.job_ids)} test jobs...")

        for job_id in self.job_ids:
            try:
                status = tool_fn(get_job_status)(job_id)
                if status.get("status") in {"completed", "failed", "cancelled"}:
                    self.log(f"  Cleanup job {job_id}: already {status['status']}")
                    continue
                cancel_result = tool_fn(cancel_job)(job_id)
                if cancel_result.get("status") != "success":
                    raise RuntimeError(cancel_result.get("error", cancel_result))
                self.log(f"  Cleanup job {job_id}: cancelled")
            except Exception as e:
                self.log(f"  Failed to cleanup job {job_id}: {e}")
                self.record_issue(f"Failed to cleanup job {job_id}: {e}", "critical")

    def generate_report(self) -> str:
        """Generate comprehensive test report."""
        total = len(self.results["tests"])
        passed = sum(1 for t in self.results["tests"].values()
                    if t.get("status") == "passed")
        failed = total - passed

        self.results["summary"] = {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": f"{passed/total*100:.1f}%" if total > 0 else "0%",
            "issues_found": len(self.issues),
            "test_scope_passed": failed == 0 and len([i for i in self.issues if i.get("severity") == "critical"]) == 0,
            "production_ready": False,
            "production_ready_reason": "limited quick/integration scope; real model and full acceptance are separate"
        }

        self.results["issues"] = self.issues

        return json.dumps(self.results, indent=2)

    def run_all_tests(self, quick: bool = False, specific_tool: str = None):
        """Run all integration tests."""
        self.log("Starting MCP Integration Tests")
        self.log("=" * 50)

        try:
            # Essential tests (always run)
            if not self.test_server_startup():
                self.log("❌ Server startup failed - aborting tests")
                return

            if not self.test_example_data_availability():
                self.log("⚠️  Example data issues detected")

            # Core functionality tests
            self.test_utility_tools()
            self.test_job_management()

            if not quick and specific_tool is None:
                # More comprehensive tests
                self.test_sync_tools()
                self.test_submit_api_workflow()
                self.test_batch_processing()

            if specific_tool:
                self.test_specific_tool(specific_tool)

        except KeyboardInterrupt:
            self.log("Tests interrupted by user")
        except Exception as e:
            self.log(f"Unexpected error during testing: {e}")
            self.record_issue(f"Test framework error: {e}", "critical")
        finally:
            # Always cleanup
            self.cleanup_jobs()

        # Generate and save report
        report = self.generate_report()

        # Save to file
        report_file = Path(
            os.environ.get(
                "RHO_DESIGN_TEST_REPORT",
                str(default_report_path()),
            )
        )
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(report)

        # Print summary
        self.log("\n" + "=" * 50)
        self.log("Test Summary:")
        summary = self.results["summary"]
        self.log(f"  Total Tests: {summary['total_tests']}")
        self.log(f"  Passed: {summary['passed']}")
        self.log(f"  Failed: {summary['failed']}")
        self.log(f"  Pass Rate: {summary['pass_rate']}")
        self.log(f"  Issues Found: {summary['issues_found']}")
        self.log(f"  Test Scope Passed: {'✅ Yes' if summary['test_scope_passed'] else '❌ No'}")
        self.log(f"\nDetailed report saved to: {report_file}")

        return summary['test_scope_passed']

    def test_specific_tool(self, tool_name: str):
        """Test a specific tool."""
        self.log(f"Testing specific tool: {tool_name}")

        try:
            tools = {
                "predict_rna_sequence_with_ss": predict_rna_sequence_with_ss,
                "predict_rna_sequence_no_ss": predict_rna_sequence_no_ss,
                "get_example_data": get_example_data,
                "list_jobs": list_jobs,
            }
            tool = tools.get(tool_name)
            if tool is None:
                result = {"status": "error", "error": f"Unknown tool: {tool_name}"}
            elif tool_name == "predict_rna_sequence_with_ss":
                pdb_file = str(self.test_data_dir / "2zh6_B.pdb")
                ss_file = str(self.test_data_dir / "2zh6_B.npy")
                result = tool_fn(tool)(pdb_file=pdb_file, ss_file=ss_file)
            elif tool_name == "predict_rna_sequence_no_ss":
                pdb_file = str(self.test_data_dir / "2zh6_B.pdb")
                result = tool_fn(tool)(pdb_file=pdb_file)
            else:
                result = tool_fn(tool)()

            if result.get("status") == "error":
                self.record_test(f"specific_tool_{tool_name}", "failed", result)
            else:
                self.record_test(f"specific_tool_{tool_name}", "passed", result)
            self.log(f"Result: {json.dumps(result, indent=2, default=str)}")

        except Exception as e:
            self.record_test(f"specific_tool_{tool_name}", "failed", error=str(e))
            self.log(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Run MCP integration tests")
    parser.add_argument("--quick", action="store_true",
                       help="Run only essential tests")
    parser.add_argument("--tool", type=str,
                       help="Test specific tool only")

    args = parser.parse_args()

    runner = MCPTestRunner()
    success = runner.run_all_tests(quick=args.quick, specific_tool=args.tool)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
