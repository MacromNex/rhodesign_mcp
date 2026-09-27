#!/usr/bin/env python3
"""
Debug script to understand FastMCP tool registration.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from server import mcp

print("FastMCP object attributes:")
attrs = [attr for attr in dir(mcp) if not attr.startswith('_')]
for attr in sorted(attrs):
    print(f"  {attr}: {type(getattr(mcp, attr))}")

print("\nPrivate attributes (might contain tools):")
private_attrs = [attr for attr in dir(mcp) if attr.startswith('_') and 'tool' in attr.lower()]
for attr in sorted(private_attrs):
    print(f"  {attr}: {type(getattr(mcp, attr))}")

# Try to find tools in the FastMCP instance
print(f"\nFastMCP instance: {mcp}")
print(f"Type: {type(mcp)}")

# Check if it has a tools registry
if hasattr(mcp, 'list_tools'):
    try:
        tools = mcp.list_tools()
        print(f"\nTools via list_tools(): {tools}")
    except Exception as e:
        print(f"\nlist_tools() failed: {e}")

# Check __dict__ or other internal attributes
try:
    print(f"\n__dict__ keys: {list(mcp.__dict__.keys()) if hasattr(mcp, '__dict__') else 'No __dict__'}")
except Exception as e:
    print(f"\n__dict__ access failed: {e}")