#!/usr/bin/env python3
"""Test MCP server with permission bypass."""

import subprocess
import json
import time

def run_claude_test(prompt, test_name, timeout=180):
    """Run a Claude test with permission bypass."""
    print(f"\n=== {test_name} ===")
    cmd = [
        "claude",
        "--print",
        "--dangerously-skip-permissions",
        prompt
    ]

    start_time = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        duration = time.time() - start_time

        success = result.returncode == 0
        print(f"Status: {'PASSED' if success else 'FAILED'} ({duration:.1f}s)")

        if success:
            # Truncate very long output
            output = result.stdout
            if len(output) > 1000:
                output = output[:500] + "\n... [output truncated] ...\n" + output[-300:]
            print(f"Output:\n{output}")
        else:
            print(f"Stdout: {result.stdout}")
            print(f"Stderr: {result.stderr}")

        return success, result.stdout, result.stderr, duration
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {timeout}s")
        return False, "", "Timeout", timeout
    except Exception as e:
        print(f"ERROR: {e}")
        return False, "", str(e), 0

def main():
    """Main test function."""
    print("🧪 Testing RNAformer MCP Server with Permission Bypass")

    tests = []

    # Test 1: Tool Discovery
    success, output, error, duration = run_claude_test(
        "What MCP tools are available from RNAformer? List the tool names only.",
        "Tool Discovery",
        60
    )
    tests.append(("Tool Discovery", success, duration))

    # Test 2: Simple RNA Structure Prediction
    success, output, error, duration = run_claude_test(
        "Use predict_rna_structure to predict the structure for RNA sequence 'GGGCACGCGGCCAGAUCCCCCGCGCGCGGGCUCUGGGGCCAACACCCUGUCCCGGGCCA'. Show the predicted base pairs.",
        "Simple RNA Prediction",
        300
    )
    tests.append(("RNA Prediction", success, duration))

    # Test 3: Model Status Check
    success, output, error, duration = run_claude_test(
        "Use manage_rna_models with action='status' to check the status of RNAformer models.",
        "Model Status Check",
        120
    )
    tests.append(("Model Status", success, duration))

    # Test 4: Job Submission
    success, output, error, duration = run_claude_test(
        "Submit a model evaluation job using submit_model_evaluation with dataset='synthetic' and show me the job_id.",
        "Job Submission",
        120
    )
    tests.append(("Job Submission", success, duration))

    # Extract job_id if available
    job_id = None
    if success and "job_id" in output:
        # Try to extract job_id from output
        lines = output.split('\n')
        for line in lines:
            if 'job_id' in line.lower():
                # Look for patterns like job_id: "abc123" or "job_id": "abc123"
                import re
                match = re.search(r'(?:job_id["\']?\s*[:=]\s*["\']?)([a-f0-9-]+)', line, re.IGNORECASE)
                if match:
                    job_id = match.group(1)
                    print(f"🆔 Extracted job_id: {job_id}")
                    break

    # Test 5: Job Status Check (if we have a job_id)
    if job_id:
        success, output, error, duration = run_claude_test(
            f"Check the status of job '{job_id}' using get_job_status.",
            "Job Status Check",
            60
        )
        tests.append(("Job Status", success, duration))

        # Test 6: List Jobs
        success, output, error, duration = run_claude_test(
            "Use list_jobs to show all submitted jobs.",
            "List Jobs",
            60
        )
        tests.append(("List Jobs", success, duration))

    # Test 7: Error Handling
    success, output, error, duration = run_claude_test(
        "Try to predict RNA structure for an invalid sequence 'XXXXX' to test error handling.",
        "Error Handling Test",
        120
    )
    tests.append(("Error Handling", success, duration))

    # Summary
    print("\n" + "="*60)
    print("🏁 TEST SUMMARY")
    print("="*60)

    passed = sum(1 for _, success, _ in tests if success)
    total = len(tests)

    for test_name, success, duration in tests:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{status} {test_name:<20} ({duration:.1f}s)")

    print(f"\n📊 Results: {passed}/{total} tests passed ({passed/total*100:.1f}%)")

    if passed >= total * 0.8:  # 80% pass rate
        print("🎉 MCP Server is working well!")
        return 0
    else:
        print("⚠️  Some tests failed - check the outputs above.")
        return 1

if __name__ == "__main__":
    exit(main())