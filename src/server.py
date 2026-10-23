"""MCP Server for RNAformer

Provides both synchronous and asynchronous (submit) APIs for all tools.
"""

from fastmcp import FastMCP
from pathlib import Path
from typing import Optional, List
import sys
import json

# Setup paths
SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import job_manager
from path_policy import PathPolicyError, resolve_output_path
from loguru import logger
from stdio_transport import run_stdio

# Create MCP server
mcp = FastMCP("RNAformer")

# ==============================================================================
# Job Management Tools (for async operations)
# ==============================================================================

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """
    Get the status of a submitted job.

    Args:
        job_id: The job ID returned from a submit_* function

    Returns:
        Dictionary with job status, timestamps, and any errors
    """
    return job_manager.get_job_status(job_id)

@mcp.tool()
def get_job_result(job_id: str) -> dict:
    """
    Get the results of a completed job.

    Args:
        job_id: The job ID of a completed job

    Returns:
        Dictionary with the job results or error if not completed
    """
    return job_manager.get_job_result(job_id)

@mcp.tool()
def get_job_log(job_id: str, tail: int = 50) -> dict:
    """
    Get log output from a running or completed job.

    Args:
        job_id: The job ID to get logs for
        tail: Number of lines from end (default: 50, use 0 for all)

    Returns:
        Dictionary with log lines and total line count
    """
    return job_manager.get_job_log(job_id, tail)

@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """
    Cancel a running job.

    Args:
        job_id: The job ID to cancel

    Returns:
        Success or error message
    """
    return job_manager.cancel_job(job_id)

@mcp.tool()
def list_jobs(status: Optional[str] = None) -> dict:
    """
    List all submitted jobs.

    Args:
        status: Filter by status (pending, running, completed, failed, cancelled)

    Returns:
        List of jobs with their status
    """
    return job_manager.list_jobs(status)

# ==============================================================================
# Synchronous Tools (for fast operations < 10 min)
# ==============================================================================

@mcp.tool()
def predict_rna_structure(
    sequence: str,
    output_file: Optional[str] = None,
    cycling_steps: int = 6,
    confidence_threshold: float = 0.5,
    device: str = "auto"
) -> dict:
    """
    Predict RNA secondary structure using RNAformer (synchronous).

    This operation typically completes in 10-60 seconds depending on sequence length.
    For batch processing of multiple sequences, use submit_batch_rna_prediction.

    Args:
        sequence: RNA sequence (A, C, G, U, N allowed)
        output_file: Optional path to save output
        cycling_steps: Number of recycling steps (default: 6)
        confidence_threshold: Confidence threshold for base pairs (default: 0.5)
        device: Device to use ('auto', 'cpu', 'cuda')

    Returns:
        Dictionary with prediction results including base pairs and confidence scores
    """
    from rna_structure_predict import run_rna_structure_predict

    try:
        result = run_rna_structure_predict(
            input_sequence=sequence,
            output_file=output_file,
            cycling_steps=cycling_steps,
            confidence_threshold=confidence_threshold,
            device=device
        )
        return {"status": "success", **result}
    except FileNotFoundError as e:
        return {"status": "error", "error": f"Required model file not found: {e}"}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid input: {e}"}
    except Exception as e:
        logger.error(f"RNA structure prediction failed: {e}")
        return {"status": "error", "error": str(e)}

@mcp.tool()
def manage_rna_models(
    action: str,
    model_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    output_file: Optional[str] = None
) -> dict:
    """
    Download and manage RNAformer models and datasets (synchronous).

    This tool handles model downloads, status checks, and file management.
    Download operations may take several minutes depending on file sizes.

    Args:
        action: Action to perform ('list_models', 'list_datasets', 'download', 'status', 'create_samples')
        model_name: Specific model to download ('intra_family', 'inter_family', 'biophysical', 'bprna')
        dataset_name: Dataset artifact to download ('test_sets'); evaluation
            selectors such as 'pdb_ts1' are used only when evaluating that artifact
        output_file: Optional path to save output

    Returns:
        Dictionary with action results and file information
    """
    from rna_model_manager import run_rna_model_manager

    try:
        result = run_rna_model_manager(
            action=action,
            model_name=model_name,
            dataset_name=dataset_name,
            output_file=output_file
        )
        return {"status": "success", **result}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid parameter: {e}"}
    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except Exception as e:
        logger.error(f"Model management failed: {e}")
        return {"status": "error", "error": str(e)}

# ==============================================================================
# Submit Tools (for long-running operations > 10 min)
# ==============================================================================

@mcp.tool()
def submit_model_evaluation(
    dataset: str = "synthetic",
    output_dir: Optional[str] = None,
    cycling_steps: int = 6,
    confidence_threshold: float = 0.5,
    device: str = "auto",
    job_name: Optional[str] = None
) -> dict:
    """
    Submit RNA model evaluation for background processing.

    This task evaluates the RNAformer model on test datasets and may take 10+ minutes.
    Use get_job_status() to monitor progress and get_job_result() to retrieve results.

    Args:
        dataset: Dataset to evaluate ('synthetic', 'bprna', 'pdb_ts1', 'pdb_ts2', 'pdb_ts3', 'all')
        output_dir: Directory to save outputs
        cycling_steps: Number of recycling steps (default: 6)
        confidence_threshold: Confidence threshold for predictions (default: 0.5)
        device: Device to use ('auto', 'cpu', 'cuda')
        job_name: Optional name for the job (for easier tracking)

    Returns:
        Dictionary with job_id for tracking. Use:
        - get_job_status(job_id) to check progress
        - get_job_result(job_id) to get results when completed
        - get_job_log(job_id) to see execution logs
    """
    try:
        output_path = resolve_output_path(output_dir) if output_dir else None
    except PathPolicyError as exc:
        return {"status": "error", "error": f"Invalid output_dir: {exc}"}

    script_path = str(SCRIPTS_DIR / "rna_model_evaluate.py")

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input": dataset,
            "output_dir": str(output_path) if output_path else None,
            "cycling": cycling_steps,
            "threshold": confidence_threshold,
            "device": device
        },
        job_name=job_name or f"evaluate_{dataset}"
    )

@mcp.tool()
def submit_batch_rna_prediction(
    sequences: List[str],
    output_dir: Optional[str] = None,
    cycling_steps: int = 6,
    confidence_threshold: float = 0.5,
    device: str = "auto",
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch RNA structure prediction for multiple sequences.

    Processes multiple RNA sequences in a single job. Suitable for:
    - Processing many sequences at once
    - Large-scale structure prediction
    - Parallel processing of independent sequences

    Args:
        sequences: List of RNA sequences to predict
        output_dir: Directory to save all outputs
        cycling_steps: Number of recycling steps (default: 6)
        confidence_threshold: Confidence threshold for base pairs (default: 0.5)
        device: Device to use ('auto', 'cpu', 'cuda')
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch job
    """
    try:
        if output_dir:
            resolve_output_path(output_dir)
    except PathPolicyError as exc:
        return {"status": "error", "error": f"Invalid output_dir: {exc}"}

    # Create a temporary file with sequences for batch processing
    import tempfile
    import os

    temp_dir = Path(tempfile.mkdtemp(prefix="rna_batch_"))
    sequences_file = temp_dir / "sequences.txt"

    # Write sequences to temporary file
    with open(sequences_file, 'w') as f:
        for i, seq in enumerate(sequences):
            f.write(f">sequence_{i+1}\n{seq}\n")

    # Create a batch processing wrapper script
    batch_script = temp_dir / "batch_predict.py"
    batch_script_content = f'''#!/usr/bin/env python3
"""Batch processing wrapper for RNA structure prediction."""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
from rna_structure_predict import run_rna_structure_predict

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences_file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cycling", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # Read sequences
    sequences = []
    with open(args.sequences_file) as f:
        seq = ""
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if seq:
                    sequences.append(seq)
                seq = ""
            else:
                seq += line
        if seq:
            sequences.append(seq)

    # Process each sequence
    results = []
    for i, sequence in enumerate(sequences):
        try:
            result = run_rna_structure_predict(
                input_sequence=sequence,
                cycling_steps=args.cycling,
                confidence_threshold=args.threshold,
                device=args.device
            )
            results.append({{"sequence_id": i+1, "success": True, **result}})
        except Exception as e:
            results.append({{"sequence_id": i+1, "success": False, "error": str(e)}})

    # Save results
    with open(args.output, 'w') as f:
        json.dump({{"batch_results": results, "total_sequences": len(sequences)}}, f, indent=2)

if __name__ == "__main__":
    main()
'''

    with open(batch_script, 'w') as f:
        f.write(batch_script_content)

    return job_manager.submit_job(
        script_path=str(batch_script),
        args={
            "sequences_file": str(sequences_file),
            "cycling": cycling_steps,
            "threshold": confidence_threshold,
            "device": device
        },
        job_name=job_name or f"batch_{len(sequences)}_sequences"
    )

# ==============================================================================
# Entry Point
# ==============================================================================


def main() -> None:
    """Run the MCP server and tear down owned job process groups on exit."""
    run_stdio(mcp, shutdown=job_manager.shutdown)


if __name__ == "__main__":
    main()
