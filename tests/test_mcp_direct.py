#!/usr/bin/env python3
"""Direct MCP server testing script."""

import sys
import json
import subprocess
from pathlib import Path

def test_mcp_with_claude():
    """Test MCP server using Claude CLI."""
    print("Testing MCP server with Claude CLI...")

    # Test 1: List available tools
    print("\n=== Test 1: List Tools ===")
    cmd = [
        "claude",
        "--print",
        "What MCP tools are available from RNAformer? List each tool with its description."
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        print("Status:", "PASSED" if result.returncode == 0 else "FAILED")
        print("Output:", result.stdout[:500] + "..." if len(result.stdout) > 500 else result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    except Exception as e:
        print("ERROR:", e)

    # Test 2: Simple prediction
    print("\n=== Test 2: Simple RNA Prediction ===")
    cmd = [
        "claude",
        "--print",
        "Use the predict_rna_structure tool to predict the structure for this RNA sequence: GGGCACGCGGCCAGAUCCCCCGCGCGCGGGCUCUGGGGCCAACACCCUGUCCCGGGCCA"
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        print("Status:", "PASSED" if result.returncode == 0 else "FAILED")
        print("Output:", result.stdout[:500] + "..." if len(result.stdout) > 500 else result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    except Exception as e:
        print("ERROR:", e)

    # Test 3: List models
    print("\n=== Test 3: List Available Models ===")
    cmd = [
        "claude",
        "--print",
        "Use manage_rna_models with action='list_models' to show what models are available."
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        print("Status:", "PASSED" if result.returncode == 0 else "FAILED")
        print("Output:", result.stdout[:500] + "..." if len(result.stdout) > 500 else result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    except Exception as e:
        print("ERROR:", e)

if __name__ == "__main__":
    test_mcp_with_claude()