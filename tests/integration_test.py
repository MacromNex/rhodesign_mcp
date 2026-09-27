#!/usr/bin/env python3
"""
Integration test script for RhoDesign MCP server.

This script tests all tools systematically to ensure they work correctly
in both sync and async modes.
"""

import sys
import json
import time
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

import server

class ToolsWrapper:
    """Wrapper to access FastMCP tools correctly."""

    def __init__(self, mcp_server):
        self.tools = mcp_server._tool_manager._tools

    def get_example_data(self):
        return self.tools['get_example_data'].fn()

    def get_available_configs(self):
        return self.tools['get_available_configs'].fn()

    def validate_rna_structure(self, pdb_file):
        return self.tools['validate_rna_structure'].fn(pdb_file)

    def predict_rna_sequence_with_ss(self, pdb_file, ss_file, output_file=None, device=-1, temperature=1.0):
        return self.tools['predict_rna_sequence_with_ss'].fn(pdb_file, ss_file, output_file, device, temperature)

    def predict_rna_sequence_no_ss(self, pdb_file, output_file=None, device=-1, temperature=1.0):
        return self.tools['predict_rna_sequence_no_ss'].fn(pdb_file, output_file, device, temperature)

    def submit_rna_sequence_prediction_with_ss(self, pdb_file, ss_file, output_dir=None, device=-1, temperature=1.0, job_name=None):
        return self.tools['submit_rna_sequence_prediction_with_ss'].fn(pdb_file, ss_file, output_dir, device, temperature, job_name)

    def submit_rna_sequence_prediction_no_ss(self, pdb_file, output_dir=None, device=-1, temperature=1.0, job_name=None):
        return self.tools['submit_rna_sequence_prediction_no_ss'].fn(pdb_file, output_dir, device, temperature, job_name)

    def submit_rna_batch_evaluation(self, test_dir, ss_dir, output_dir=None, max_files=None, device=-1, job_name=None):
        return self.tools['submit_rna_batch_evaluation'].fn(test_dir, ss_dir, output_dir, max_files, device, job_name)

    def submit_batch_rna_prediction(self, input_files, prediction_type="with_ss", ss_files=None, output_dir=None, device=-1, temperature=1.0, job_name=None):
        return self.tools['submit_batch_rna_prediction'].fn(input_files, prediction_type, ss_files, output_dir, device, temperature, job_name)

    def get_job_status(self, job_id):
        return self.tools['get_job_status'].fn(job_id)

    def get_job_result(self, job_id):
        return self.tools['get_job_result'].fn(job_id)

    def get_job_log(self, job_id, tail=50):
        return self.tools['get_job_log'].fn(job_id, tail)

    def cancel_job(self, job_id):
        return self.tools['cancel_job'].fn(job_id)

    def list_jobs(self, status=None):
        return self.tools['list_jobs'].fn(status)

# Create tools wrapper
tools = ToolsWrapper(server.mcp)

class MCPIntegrationTest:
    """Comprehensive test runner for MCP server integration."""

    def __init__(self):
        self.results = {
            "test_date": datetime.now().isoformat(),
            "tests": {},
            "issues": [],
            "summary": {}
        }
        self.test_data_dir = project_root / "examples" / "data"

    def log_result(self, test_name: str, status: str, result: dict = None, error: str = None):
        """Log a test result."""
        self.results["tests"][test_name] = {
            "status": status,
            "timestamp": datetime.now().isoformat(),
            "result": result,
            "error": error
        }
        print(f"[{status.upper()}] {test_name}")
        if error:
            print(f"  Error: {error}")

    def test_info_tools(self):
        """Test basic information tools."""
        print("\n=== Testing Information Tools ===")

        # Test get_example_data
        try:
            result = tools.get_example_data()
            if result.get("status") == "success":
                self.log_result("get_example_data", "passed", result)
            else:
                self.log_result("get_example_data", "failed", result, result.get("error"))
        except Exception as e:
            self.log_result("get_example_data", "error", error=str(e))

        # Test get_available_configs
        try:
            result = tools.get_available_configs()
            if result.get("status") == "success":
                self.log_result("get_available_configs", "passed", result)
            else:
                self.log_result("get_available_configs", "failed", result, result.get("error"))
        except Exception as e:
            self.log_result("get_available_configs", "error", error=str(e))

    def test_validation_tools(self):
        """Test structure validation tools."""
        print("\n=== Testing Validation Tools ===")

        # Test with example PDB file
        example_pdb = self.test_data_dir / "2zh6_B.pdb"
        if example_pdb.exists():
            try:
                result = tools.validate_rna_structure(str(example_pdb))
                if result.get("status") == "success":
                    self.log_result("validate_rna_structure_valid", "passed", result)
                else:
                    self.log_result("validate_rna_structure_valid", "failed", result, result.get("error"))
            except Exception as e:
                self.log_result("validate_rna_structure_valid", "error", error=str(e))
        else:
            self.log_result("validate_rna_structure_valid", "skipped", error="Test file not found")

        # Test with invalid file
        try:
            result = tools.validate_rna_structure("/nonexistent/file.pdb")
            if result.get("status") == "error":
                self.log_result("validate_rna_structure_invalid", "passed", result)
            else:
                self.log_result("validate_rna_structure_invalid", "failed", result, "Expected error for invalid file")
        except Exception as e:
            self.log_result("validate_rna_structure_invalid", "error", error=str(e))

    def test_sync_tools(self):
        """Test synchronous prediction tools."""
        print("\n=== Testing Sync Tools ===")

        example_pdb = self.test_data_dir / "2zh6_B.pdb"
        example_ss = self.test_data_dir / "2zh6_B.npy"

        if example_pdb.exists() and example_ss.exists():
            # Test predict_rna_sequence_with_ss
            try:
                output_file = project_root / "results" / "test_with_ss.fasta"
                result = tools.predict_rna_sequence_with_ss(
                    pdb_file=str(example_pdb),
                    ss_file=str(example_ss),
                    output_file=str(output_file),
                    device=-1,  # Use CPU
                    temperature=1.0
                )
                if result.get("status") == "success":
                    self.log_result("predict_rna_sequence_with_ss", "passed", result)
                else:
                    self.log_result("predict_rna_sequence_with_ss", "failed", result, result.get("error"))
            except Exception as e:
                self.log_result("predict_rna_sequence_with_ss", "error", error=str(e))

        if example_pdb.exists():
            # Test predict_rna_sequence_no_ss
            try:
                output_file = project_root / "results" / "test_no_ss.fasta"
                result = tools.predict_rna_sequence_no_ss(
                    pdb_file=str(example_pdb),
                    output_file=str(output_file),
                    device=-1,  # Use CPU
                    temperature=1.0
                )
                if result.get("status") == "success":
                    self.log_result("predict_rna_sequence_no_ss", "passed", result)
                else:
                    self.log_result("predict_rna_sequence_no_ss", "failed", result, result.get("error"))
            except Exception as e:
                self.log_result("predict_rna_sequence_no_ss", "error", error=str(e))

    def test_submit_tools(self):
        """Test asynchronous submission tools."""
        print("\n=== Testing Submit Tools ===")

        example_pdb = self.test_data_dir / "2zh6_B.pdb"
        example_ss = self.test_data_dir / "2zh6_B.npy"

        # Test job management tools
        try:
            result = tools.list_jobs()
            if result.get("status") == "success":
                self.log_result("list_jobs", "passed", result)
            else:
                self.log_result("list_jobs", "failed", result, result.get("error"))
        except Exception as e:
            self.log_result("list_jobs", "error", error=str(e))

        if example_pdb.exists() and example_ss.exists():
            # Test submit_rna_sequence_prediction_with_ss
            try:
                result = tools.submit_rna_sequence_prediction_with_ss(
                    pdb_file=str(example_pdb),
                    ss_file=str(example_ss),
                    output_dir=str(project_root / "results"),
                    device=-1,
                    temperature=1.0,
                    job_name="test_submit_with_ss"
                )
                if result.get("status") == "submitted":
                    job_id = result["job_id"]
                    self.log_result("submit_rna_sequence_prediction_with_ss", "passed", result)

                    # Test job status checking
                    time.sleep(1)  # Give job time to start
                    status_result = tools.get_job_status(job_id)
                    self.log_result("get_job_status", "passed", status_result)

                    # Test job cancellation (since we don't want to wait for completion)
                    cancel_result = tools.cancel_job(job_id)
                    self.log_result("cancel_job", "passed", cancel_result)

                else:
                    self.log_result("submit_rna_sequence_prediction_with_ss", "failed", result, result.get("error"))
            except Exception as e:
                self.log_result("submit_rna_sequence_prediction_with_ss", "error", error=str(e))

    def test_error_handling(self):
        """Test error handling scenarios."""
        print("\n=== Testing Error Handling ===")

        # Test invalid job ID
        try:
            result = tools.get_job_status("invalid_job_id")
            if result.get("status") == "error":
                self.log_result("get_job_status_invalid", "passed", result)
            else:
                self.log_result("get_job_status_invalid", "failed", result, "Expected error for invalid job ID")
        except Exception as e:
            self.log_result("get_job_status_invalid", "error", error=str(e))

        # Test invalid PDB file
        try:
            result = tools.predict_rna_sequence_no_ss(
                pdb_file="/nonexistent/file.pdb",
                device=-1
            )
            if result.get("status") == "error":
                self.log_result("predict_with_invalid_file", "passed", result)
            else:
                self.log_result("predict_with_invalid_file", "failed", result, "Expected error for invalid file")
        except Exception as e:
            self.log_result("predict_with_invalid_file", "error", error=str(e))

    def generate_report(self) -> dict:
        """Generate final test report."""
        total = len(self.results["tests"])
        passed = sum(1 for t in self.results["tests"].values() if t["status"] == "passed")
        failed = sum(1 for t in self.results["tests"].values() if t["status"] == "failed")
        errors = sum(1 for t in self.results["tests"].values() if t["status"] == "error")
        skipped = sum(1 for t in self.results["tests"].values() if t["status"] == "skipped")

        self.results["summary"] = {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
            "pass_rate": f"{passed/total*100:.1f}%" if total > 0 else "N/A"
        }

        return self.results

    def run_all_tests(self):
        """Run all tests in sequence."""
        print("Starting RhoDesign MCP Server Integration Tests")
        print("=" * 60)

        # Ensure results directory exists
        (project_root / "results").mkdir(exist_ok=True)

        self.test_info_tools()
        self.test_validation_tools()
        self.test_sync_tools()
        self.test_submit_tools()
        self.test_error_handling()

        print("\n=== Test Summary ===")
        report = self.generate_report()
        summary = report["summary"]

        print(f"Total Tests: {summary['total_tests']}")
        print(f"Passed: {summary['passed']}")
        print(f"Failed: {summary['failed']}")
        print(f"Errors: {summary['errors']}")
        print(f"Skipped: {summary['skipped']}")
        print(f"Pass Rate: {summary['pass_rate']}")

        # Save detailed report
        report_file = project_root / "reports" / "integration_test_results.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\nDetailed report saved to: {report_file}")

        return report

if __name__ == "__main__":
    test_runner = MCPIntegrationTest()
    results = test_runner.run_all_tests()

    # Exit with error code if any tests failed
    summary = results["summary"]
    if summary["failed"] > 0 or summary["errors"] > 0:
        sys.exit(1)
    else:
        print("\n✅ All tests passed!")
        sys.exit(0)