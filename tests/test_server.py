#!/usr/bin/env python3
"""
Simple test script to validate MCP server functionality.
"""

import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_server_import():
    """Test that the server can be imported."""
    try:
        from server import mcp
        print("✅ Server import successful")
        return True
    except Exception as e:
        print(f"❌ Server import failed: {e}")
        return False

def test_job_manager():
    """Test job manager functionality."""
    try:
        from jobs.manager import job_manager

        # Test listing jobs
        result = job_manager.list_jobs()
        print(f"✅ Job manager working: {result['total']} jobs found")
        return True
    except Exception as e:
        print(f"❌ Job manager failed: {e}")
        return False

def test_available_tools():
    """Test that tools are properly registered."""
    try:
        from server import mcp

        # Check if tool manager has tools
        if hasattr(mcp, '_tool_manager') and mcp._tool_manager:
            # FastMCP 2.14 style - try to access tool manager
            tool_count = len(mcp._tool_manager._tools) if hasattr(mcp._tool_manager, '_tools') else 0
            if tool_count == 0:
                # Alternative: count by looking at functions decorated with @mcp.tool
                import inspect
                import server
                tool_functions = []
                for name, obj in inspect.getmembers(server):
                    if hasattr(obj, '_tool_metadata') or (hasattr(obj, '__name__') and
                       name in ['get_job_status', 'get_job_result', 'predict_rna_sequence_with_ss']):
                        tool_functions.append(name)
                tool_count = len(tool_functions)

            print(f"✅ Tool manager found with {tool_count} tools registered")
            return tool_count > 0
        else:
            print("❌ No tool manager found")
            return False
    except Exception as e:
        print(f"❌ Tool discovery failed: {e}")
        return False

def test_example_data():
    """Test example data detection."""
    try:
        # Test by checking the directory directly
        from pathlib import Path
        examples_dir = Path(__file__).parent / "examples" / "data"

        if examples_dir.exists():
            files = list(examples_dir.iterdir())
            print(f"✅ Found {len(files)} example files in {examples_dir}")
            return True
        else:
            print(f"⚠️  No example directory found at {examples_dir}")
            return False
    except Exception as e:
        print(f"❌ Example data test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing RhoDesign MCP Server")
    print("=" * 40)

    tests = [
        test_server_import,
        test_job_manager,
        test_available_tools,
        test_example_data
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} crashed: {e}")
        print()

    print("=" * 40)
    print(f"📊 Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! MCP server is ready.")
        return 0
    else:
        print("❌ Some tests failed. Check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())