# Step 6: MCP Tools Documentation

## Server Information
- **Server Name**: RNAformer
- **Version**: 1.0.0
- **Created Date**: 2025-12-25
- **Server Path**: `src/server.py`
- **Dependencies**: fastmcp, loguru

## Job Management Tools

| Tool | Description | Parameters |
|------|-------------|------------|
| `get_job_status` | Check job progress | job_id |
| `get_job_result` | Get completed job results | job_id |
| `get_job_log` | View job execution logs | job_id, tail=50 |
| `cancel_job` | Cancel running job | job_id |
| `list_jobs` | List all jobs | status (optional) |

## Sync Tools (Fast Operations < 10 min)

| Tool | Description | Source Script | Est. Runtime |
|------|-------------|---------------|--------------|
| `predict_rna_structure` | RNA secondary structure prediction | `scripts/rna_structure_predict.py` | 10-60 sec |
| `manage_rna_models` | Model and dataset management | `scripts/rna_model_manager.py` | varies |

### Tool Details

#### predict_rna_structure
- **Description**: Predict RNA secondary structure using RNAformer for a single sequence
- **Source Script**: `scripts/rna_structure_predict.py`
- **Estimated Runtime**: 10-60 seconds depending on sequence length

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| sequence | str | Yes | - | RNA sequence (A, C, G, U, N allowed) |
| output_file | str | No | None | Optional path to save output |
| cycling_steps | int | No | 6 | Number of recycling steps |
| confidence_threshold | float | No | 0.5 | Confidence threshold for base pairs |
| device | str | No | "auto" | Device to use ('auto', 'cpu', 'cuda') |

**Example:**
```
Use predict_rna_structure with sequence "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA"
```

**Returns:**
- `status`: "success" or "error"
- `result`: Dictionary containing:
  - `sequence`: Input sequence
  - `base_pairs`: List of predicted base pairs [(i, j), ...]
  - `confidence_scores`: Confidence scores for each pair
  - `total_pairs`: Number of predicted pairs
  - `cycling_steps`: Number of recycling steps used
  - `device`: Device used for computation

#### manage_rna_models
- **Description**: Download and manage RNAformer models and datasets
- **Source Script**: `scripts/rna_model_manager.py`
- **Estimated Runtime**: Varies (seconds for listing, minutes for downloading)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| action | str | Yes | - | Action ('list_models', 'list_datasets', 'download', 'status', 'create_samples') |
| model_name | str | No | None | Model to download ('intra_family', 'inter_family', 'biophysical', 'bprna') |
| dataset_name | str | No | None | Dataset to download |
| output_file | str | No | None | Optional output file path |

**Examples:**
```
# List available models
Use manage_rna_models with action "list_models"

# Download a specific model
Use manage_rna_models with action "download" and model_name "intra_family"

# Check download status
Use manage_rna_models with action "status"
```

---

## Submit Tools (Long Operations > 10 min)

| Tool | Description | Source Script | Est. Runtime | Batch Support |
|------|-------------|---------------|--------------|---------------|
| `submit_model_evaluation` | Model evaluation on test datasets | `scripts/rna_model_evaluate.py` | 10+ min | ✅ Yes |
| `submit_batch_rna_prediction` | Batch structure prediction | Dynamic batch script | Varies | ✅ Yes |

### Tool Details

#### submit_model_evaluation
- **Description**: Evaluate RNAformer model performance on various test datasets
- **Source Script**: `scripts/rna_model_evaluate.py`
- **Estimated Runtime**: 10+ minutes for multiple datasets
- **Supports Batch**: ✅ Yes (multiple datasets)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| dataset | str | No | "synthetic" | Dataset to evaluate ('synthetic', 'bprna', 'pdb_ts1', 'pdb_ts2', 'pdb_ts3', 'all') |
| output_dir | str | No | None | Directory to save outputs |
| cycling_steps | int | No | 6 | Number of recycling steps |
| confidence_threshold | float | No | 0.5 | Confidence threshold for predictions |
| device | str | No | "auto" | Device to use |
| job_name | str | No | None | Custom job name |

**Example:**
```
Submit model evaluation for all datasets:
submit_model_evaluation with dataset "all" and job_name "full_evaluation"
```

#### submit_batch_rna_prediction
- **Description**: Batch RNA structure prediction for multiple sequences
- **Source Script**: Dynamic batch processing wrapper
- **Estimated Runtime**: Varies based on number of sequences
- **Supports Batch**: ✅ Yes (multiple sequences)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| sequences | List[str] | Yes | - | List of RNA sequences to predict |
| output_dir | str | No | None | Directory to save all outputs |
| cycling_steps | int | No | 6 | Number of recycling steps |
| confidence_threshold | float | No | 0.5 | Confidence threshold for base pairs |
| device | str | No | "auto" | Device to use |
| job_name | str | No | None | Custom job name |

**Example:**
```
Submit batch prediction for multiple sequences:
submit_batch_rna_prediction with sequences ["GCCCGCAU", "GGGCACGC", "CGCCAGGA"]
```

---

## Workflow Examples

### Quick Analysis (Sync)
```
1. Use predict_rna_structure with sequence "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA"
   → Returns results immediately with base pairs and confidence scores

2. Use manage_rna_models with action "status"
   → Returns download status of all models and datasets
```

### Long-Running Task (Submit API)
```
1. Submit: submit_model_evaluation with dataset "all" and job_name "comprehensive_eval"
   → Returns: {"job_id": "abc12345", "status": "submitted", "message": "..."}

2. Check: get_job_status with job_id "abc12345"
   → Returns: {"status": "success", "job_status": "running", "submitted_at": "...", "started_at": "..."}

3. Monitor: get_job_log with job_id "abc12345" and tail 20
   → Returns: {"log_lines": ["...", "..."], "total_lines": 150}

4. Result: get_job_result with job_id "abc12345"
   → Returns: {"status": "success", "result": {"dataset_results": {...}}}
```

### Batch Processing Workflow
```
1. Submit batch job:
   submit_batch_rna_prediction with sequences ["SEQ1", "SEQ2", "SEQ3"] and job_name "batch_prediction"
   → Returns: {"job_id": "feedface", "status": "submitted"}

2. Monitor progress:
   get_job_status with job_id "feedface"
   → Track completion status

3. Get results:
   get_job_result with job_id "feedface"
   → Returns batch results for all sequences
```

## Error Handling

All tools return structured error responses:

```json
{
  "status": "error",
  "error": "Description of the error"
}
```

A query for an existing job uses `status: "success"` plus `job_status`.
A job that itself failed therefore remains a successful API query:

```json
{
  "status": "success",
  "job_status": "failed",
  "error": "Job execution failed"
}
```

### Common Error Types:
- **FileNotFoundError**: Required model files not found
- **ValueError**: Invalid input parameters (e.g., invalid RNA sequence)
- **JobNotFound**: Invalid job_id provided
- **JobNotCompleted**: Attempting to get results from incomplete job

## Job Management Details

### Job States:
- `pending`: Job submitted but not started
- `running`: Job currently executing
- `completed`: Job finished successfully
- `failed`: Job failed with error
- `cancelled`: Job was cancelled by user

### Job Persistence:
- Jobs are stored in `jobs/<job_id>/` directory
- Metadata saved as `metadata.json`
- Logs saved as `job.log`
- Results saved as `output.json`

### Job Cleanup:
Jobs persist until manually cleaned up. Use `list_jobs` to see all jobs and their status.

## Performance Considerations

### Sync Tools:
- **predict_rna_structure**: GPU recommended for sequences >200 nucleotides
- **manage_rna_models**: Network-dependent for downloads

### Submit Tools:
- **submit_model_evaluation**: GPU highly recommended, can take 30+ minutes on CPU
- **submit_batch_rna_prediction**: Scales linearly with number of sequences

## Hardware Requirements

- **Minimum**: 8GB RAM, CPU-only
- **Recommended**: 16GB+ RAM, NVIDIA GPU with 6GB+ VRAM
- **Storage**: 2GB+ for models and datasets

## Installation Requirements

```bash
# Required packages
pip install fastmcp loguru

# Optional (for model execution)
pip install torch torchvision
pip install numpy yaml
```
