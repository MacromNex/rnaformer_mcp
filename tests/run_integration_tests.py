#!/usr/bin/env python3
"""Automated integration test runner for MCP server."""

import json
import subprocess
import asyncio
import time
from datetime import datetime
from pathlib import Path
import tempfile
import sys

class MCPTestRunner:
    def __init__(self, server_path: str):
        self.server_path = Path(server_path)
        self.results = {
            "test_date": datetime.now().isoformat(),
            "server_path": str(server_path),
            "tests": {},
            "issues": [],
            "summary": {}
        }
        self.test_count = 0
        self.passed_count = 0

    def log_result(self, test_name: str, success: bool, output: str = "", error: str = "", duration: float = 0):
        """Log test result."""
        self.test_count += 1
        if success:
            self.passed_count += 1

        self.results["tests"][test_name] = {
            "status": "passed" if success else "failed",
            "output": output,
            "error": error,
            "duration": duration
        }

        status_emoji = "✅" if success else "❌"
        print(f"{status_emoji} {test_name}: {'PASSED' if success else 'FAILED'} ({duration:.2f}s)")
        if error:
            print(f"   Error: {error}")

    def log_issue(self, issue: str):
        """Log an issue found during testing."""
        self.results["issues"].append(issue)
        print(f"⚠️  Issue: {issue}")

    def test_server_startup(self) -> bool:
        """Test that server starts without errors."""
        print("\n=== Testing Server Startup ===")
        start_time = time.time()

        try:
            result = subprocess.run(
                [sys.executable, "-c", "from src.server import mcp; print('Server imported successfully')"],
                capture_output=True, text=True, timeout=30, cwd=self.server_path.parent
            )

            duration = time.time() - start_time
            success = result.returncode == 0

            self.log_result(
                "server_startup",
                success,
                result.stdout,
                result.stderr,
                duration
            )

            return success

        except Exception as e:
            duration = time.time() - start_time
            self.log_result("server_startup", False, "", str(e), duration)
            return False

    def test_tool_import(self) -> bool:
        """Test that all tools are importable."""
        print("\n=== Testing Tool Import ===")
        start_time = time.time()

        try:
            # Test importing the scripts
            test_script = '''
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "scripts"))

try:
    from rna_structure_predict import run_rna_structure_predict
    print("✓ rna_structure_predict imported")
except ImportError as e:
    print(f"✗ rna_structure_predict import failed: {e}")

try:
    from rna_model_manager import run_rna_model_manager
    print("✓ rna_model_manager imported")
except ImportError as e:
    print(f"✗ rna_model_manager import failed: {e}")

try:
    from rna_model_evaluate import run_rna_model_evaluate
    print("✓ rna_model_evaluate imported")
except ImportError as e:
    print(f"✗ rna_model_evaluate import failed: {e}")
'''

            result = subprocess.run(
                [sys.executable, "-c", test_script],
                capture_output=True, text=True, timeout=30, cwd=self.server_path.parent
            )

            duration = time.time() - start_time
            success = "✗" not in result.stdout and result.returncode == 0

            self.log_result(
                "tool_import",
                success,
                result.stdout,
                result.stderr,
                duration
            )

            return success

        except Exception as e:
            duration = time.time() - start_time
            self.log_result("tool_import", False, "", str(e), duration)
            return False

    def test_job_manager(self) -> bool:
        """Test job manager functionality."""
        print("\n=== Testing Job Manager ===")
        start_time = time.time()

        try:
            test_script = '''
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "src"))
from jobs.manager import job_manager

# Test job manager initialization
print("✓ Job manager imported successfully")

# Test jobs directory creation
print(f"✓ Jobs directory: {job_manager.jobs_dir}")

# Test listing jobs (should be empty initially)
jobs = job_manager.list_jobs()
print(f"✓ List jobs works: {jobs['total']} jobs found")
'''

            result = subprocess.run(
                [sys.executable, "-c", test_script],
                capture_output=True, text=True, timeout=30, cwd=self.server_path.parent
            )

            duration = time.time() - start_time
            success = "✓" in result.stdout and "✗" not in result.stdout and result.returncode == 0

            self.log_result(
                "job_manager",
                success,
                result.stdout,
                result.stderr,
                duration
            )

            return success

        except Exception as e:
            duration = time.time() - start_time
            self.log_result("job_manager", False, "", str(e), duration)
            return False

    def test_claude_mcp_connection(self) -> bool:
        """Test Claude MCP connection."""
        print("\n=== Testing Claude MCP Connection ===")
        start_time = time.time()

        try:
            # Test if MCP server is registered
            result = subprocess.run(
                ["claude", "mcp", "list"],
                capture_output=True, text=True, timeout=30
            )

            duration = time.time() - start_time
            success = "RNAformer" in result.stdout and "Connected" in result.stdout

            if not success and "RNAformer" not in result.stdout:
                self.log_issue("RNAformer MCP server not found in claude mcp list")
            elif not success:
                self.log_issue("RNAformer MCP server not connected")

            self.log_result(
                "claude_mcp_connection",
                success,
                result.stdout,
                result.stderr,
                duration
            )

            return success

        except FileNotFoundError:
            duration = time.time() - start_time
            self.log_result("claude_mcp_connection", False, "", "Claude CLI not found", duration)
            self.log_issue("Claude CLI not installed or not in PATH")
            return False
        except Exception as e:
            duration = time.time() - start_time
            self.log_result("claude_mcp_connection", False, "", str(e), duration)
            return False

    def test_sample_data_availability(self) -> bool:
        """Test if sample data is available for testing."""
        print("\n=== Testing Sample Data Availability ===")
        start_time = time.time()

        try:
            sample_file = self.server_path.parent / "examples" / "data" / "sample_sequences.txt"

            if sample_file.exists():
                with open(sample_file) as f:
                    content = f.read()

                sequences = [line for line in content.split('\n') if line and not line.startswith('>')]
                success = len(sequences) > 0

                output = f"Found {len(sequences)} RNA sequences in sample data"
                if success:
                    output += f"\nFirst sequence: {sequences[0][:50]}..."

            else:
                success = False
                output = f"Sample file not found: {sample_file}"
                self.log_issue("Sample data file missing - may need to create test sequences")

            duration = time.time() - start_time
            self.log_result(
                "sample_data_availability",
                success,
                output,
                "",
                duration
            )

            return success

        except Exception as e:
            duration = time.time() - start_time
            self.log_result("sample_data_availability", False, "", str(e), duration)
            return False

    def generate_report(self) -> str:
        """Generate final test report."""
        # Calculate summary
        self.results["summary"] = {
            "total_tests": self.test_count,
            "passed": self.passed_count,
            "failed": self.test_count - self.passed_count,
            "pass_rate": f"{self.passed_count/self.test_count*100:.1f}%" if self.test_count > 0 else "N/A",
            "total_issues": len(self.results["issues"]),
            "ready_for_claude_testing": self.passed_count >= self.test_count * 0.8  # 80% pass rate
        }

        # Generate markdown report
        report = f"""# Integration Test Results - {self.results['test_date']}

## Summary
- **Total Tests**: {self.results['summary']['total_tests']}
- **Passed**: {self.results['summary']['passed']} ✅
- **Failed**: {self.results['summary']['failed']} ❌
- **Pass Rate**: {self.results['summary']['pass_rate']}
- **Issues Found**: {self.results['summary']['total_issues']}
- **Ready for Claude Testing**: {'✅ YES' if self.results['summary']['ready_for_claude_testing'] else '❌ NO'}

## Test Details

"""

        for test_name, test_result in self.results["tests"].items():
            status_emoji = "✅" if test_result["status"] == "passed" else "❌"
            report += f"### {test_name} {status_emoji}\n"
            report += f"- **Status**: {test_result['status'].upper()}\n"
            report += f"- **Duration**: {test_result['duration']:.2f}s\n"

            if test_result.get("output"):
                report += f"- **Output**: \n```\n{test_result['output']}\n```\n"

            if test_result.get("error"):
                report += f"- **Error**: \n```\n{test_result['error']}\n```\n"

            report += "\n"

        if self.results["issues"]:
            report += "## Issues Found\n\n"
            for i, issue in enumerate(self.results["issues"], 1):
                report += f"{i}. {issue}\n"
            report += "\n"

        report += f"""## Next Steps

{'✅ **Ready to proceed with Claude Code testing**' if self.results['summary']['ready_for_claude_testing'] else '❌ **Fix issues before proceeding with Claude Code testing**'}

### Recommended Claude Code Test Sequence:
1. Test tool discovery: "What MCP tools are available from RNAformer?"
2. Test sync tools: Use predict_rna_structure with sample sequences
3. Test async tools: Submit model evaluation jobs
4. Test job management: Status checking, log viewing, result retrieval
5. Test batch operations: Multiple sequence prediction
6. Test error handling: Invalid inputs and error recovery

### Test Data Available:
- Sample RNA sequences in examples/data/sample_sequences.txt
- Use these sequences for initial testing

"""

        return report

    def run_all_tests(self):
        """Run all integration tests."""
        print("🧪 Starting MCP Integration Tests...")
        print(f"📁 Server path: {self.server_path}")
        print(f"📅 Test date: {self.results['test_date']}")

        # Run tests
        self.test_server_startup()
        self.test_tool_import()
        self.test_job_manager()
        self.test_claude_mcp_connection()
        self.test_sample_data_availability()

        # Generate report
        print(f"\n📊 Test Summary: {self.passed_count}/{self.test_count} passed ({self.passed_count/self.test_count*100:.1f}%)")

        if self.results["issues"]:
            print(f"⚠️  {len(self.results['issues'])} issues found:")
            for issue in self.results["issues"]:
                print(f"   - {issue}")

        return self.generate_report()

def main():
    """Main test runner."""
    server_path = Path("src/server.py")

    if not server_path.exists():
        print("❌ Server file not found: src/server.py")
        print("   Make sure you're running from the MCP project root directory")
        return 1

    runner = MCPTestRunner(str(server_path))
    report = runner.run_all_tests()

    # Save report
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    report_file = reports_dir / "step7_integration_pretest.md"

    with open(report_file, 'w') as f:
        f.write(report)

    print(f"\n📄 Report saved to: {report_file}")

    if runner.results["summary"]["ready_for_claude_testing"]:
        print("🎉 All systems ready for Claude Code testing!")
        return 0
    else:
        print("🔧 Please fix issues before proceeding with Claude Code testing.")
        return 1

if __name__ == "__main__":
    sys.exit(main())