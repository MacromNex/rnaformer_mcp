# RNAformer MCP

A Model Context Protocol (MCP) server providing access to RNAformer, a deep learning model for RNA secondary structure prediction. This tool enables efficient prediction of RNA folding patterns using transformer-based architecture with recycling for iterative refinement.

## Quick Start with Docker

### Approach 1: Pull Pre-built Image from GitHub
```bash
docker pull ghcr.io/macromnex/rnaformer_mcp:latest
claude mcp add rnaformer -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` ghcr.io/macromnex/rnaformer_mcp:latest
```

### Approach 2: Build Docker Image Locally
```bash
git clone https://github.com/MacromNex/rnaformer_mcp.git
cd rnaformer_mcp
docker build -t rnaformer_mcp:latest .
claude mcp add rnaformer -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` rnaformer_mcp:latest
```

**Note:** Run from your project directory; `` `pwd` `` is mounted so the server can read your inputs and write outputs.
Use absolute paths under that directory for input and output files.

All four RNAformer 32M checkpoints (intra/inter-family fine-tuned, biophysical, bpRNA) are baked into
`/app/examples/models/`.

## Quick Start

### Prerequisites
- Python 3.10-3.11 with `uv`, `mamba`, `conda`, `virtualenv`, or `venv`
- CUDA-compatible GPU (optional, for accelerated inference)
- 8GB+ system RAM recommended
- 8GB+ free disk space for CUDA-enabled PyTorch and model dependencies

### Quick Setup

The easiest way to set up the environment is using the provided setup script:

```bash
cd rnaformer_mcp
bash quick_setup.sh
```

The script selects `uv`, `mamba`, `conda`, `virtualenv`, or `venv`
automatically and clones RNAformer at pinned upstream commit
`196e7dea01e5446cfbcb9e9b594cd10a8b537372`. A new environment is created
directly at its final absolute path, so venv shebangs and `activate` remain
valid. Installation is followed by a smoke test covering `python`,
`pip --version`, `fastmcp --help`, `pip check`, and MCP server import. venv-style
environments use their activated shell; conda/mamba prefixes use
`conda run -p <prefix>` or `mamba run -p <prefix>` without sourcing
`<prefix>/bin/activate`.

The setup also applies a two-line compatibility patch to the pinned upstream
checkout, replacing an fp16-unrepresentable attention mask value. The MCP
inference profile itself continues to run in fp32.

An existing environment is reused only if that complete smoke test passes; it
is never modified in place. Otherwise the old environment is moved to a
timestamped `<env>.backup.<timestamp>.<pid>` path, the final environment is
recreated and validated at `<env>`, and failures remove only the new environment
and restore the backup. Successful setup prints the retained backup path.

Override defaults when needed:

```bash
RNAFORMER_ENV_MANAGER=virtualenv RNAFORMER_ENV_DIR=/path/to/env bash quick_setup.sh
```

### Manual Installation (Alternative)

If you prefer manual installation:

```bash
# Create and activate an environment with any supported tool
virtualenv --python python3 ./env
source ./env/bin/activate

# Install the inference profile (development tools are optional)
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt

# Clone the audited upstream source at the pinned commit
git clone https://github.com/automl/RNAformer.git repo/RNAformer
git -C repo/RNAformer checkout --detach 196e7dea01e5446cfbcb9e9b594cd10a8b537372
git -C repo/RNAformer apply ../../patches/rnaformer_fp16_mask_bias.patch

# Verify the environment
python -m pip check
```

### Running the MCP Server

```bash
./env/bin/python src/server.py
```

### Using with Claude Desktop

Add to your Claude Desktop configuration:

```json
{
  "mcpServers": {
    "RNAformer": {
      "command": "/absolute/path/to/env/bin/python",
      "args": ["/absolute/path/to/src/server.py"],
      "env": {
        "PYTHONPATH": "/absolute/path/to/scripts"
      }
    }
  }
}
```

### Using with fastmcp CLI

```bash
# Generate client configuration without modifying client settings
./env/bin/fastmcp install mcp-json src/server.py \
    --name RNAformer --with-requirements requirements.txt --python 3.10

# Test the server
./env/bin/fastmcp dev src/server.py
```

FastMCP 2.14 generates a `uv run` configuration for the `mcp-json` target, so
`uv` must also be available when the client launches that configuration. If
`uv` is not installed, use the manual Claude Desktop configuration above.

## Verified Examples

These examples have been tested and verified to work:

### Example 1: RNA Sequence Prediction
```bash
# Test the script help and functionality
cd examples
../env/bin/python use_case_1_rna_prediction.py --help

# Run with default tRNA sequence (will show error for missing models)
../env/bin/python use_case_1_rna_prediction.py

# Expected output: Error message explaining model files need to be downloaded
# Error: Model file not found: examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth
```

### Example 2: Model Evaluation
```bash
# Test evaluation script
../env/bin/python use_case_2_model_evaluation.py --help

# Run evaluation (will show error for missing models)
../env/bin/python use_case_2_model_evaluation.py --eval_synthetic

# Expected output: Error message explaining model files need to be downloaded
```

The example delegates to `scripts/rna_model_evaluate.py`, which evaluates the
official `test_sets.plk` fixture. It does not generate synthetic ground truth.

All generated prediction, evaluation, and batch JSON artifacts include a
top-level `schema_version`. `create_samples` never overwrites existing sample
files; it reports them under `skipped_files`.

### Example 3: Model Management
```bash
# List available models (works without downloading)
../env/bin/python use_case_3_download_models.py --list_models

# Check download status
../env/bin/python use_case_3_download_models.py --status

# Create sample data files for testing
../env/bin/python use_case_3_download_models.py --create_samples
```

### Execution Results

All scripts successfully:
- ✅ Load all required dependencies
- ✅ Show proper help documentation
- ✅ Handle missing model files gracefully
- ✅ Validate input parameters
- ✅ Provide clear error messages and solutions

Prediction and evaluation JSON outputs default to the `outputs/` root. Set
`RNAFORMER_OUTPUT_ROOT=/path/to/outputs` to relocate it. Caller output paths
must be relative, must not contain `..`, and must stay inside that root;
downloaded model and dataset artifacts use their configured artifact directory.

## Installed Packages

`requirements.txt` is the minimal inference profile:

- MCP: `fastmcp==2.14.1`, `mcp==1.26.0`, `pydantic==2.11.7`, `loguru==0.7.3`
- Model runtime: `torch==2.1.0`, `numpy==1.26.4`, `PyYAML==6.0.3`,
  `setuptools==69.5.1`, `einops==0.8.2`, `loralib==0.1.2`,
  `rotary-embedding-torch==0.5.3`
- Evaluation and progress output: `pandas==2.0.2`, `tabulate==0.10.0`,
  `tqdm==4.70.1`

`requirements-dev.txt` adds `pytest`. The upstream training dependency
`deepspeed==0.9.5` is intentionally excluded: it requires Pydantic 1 and is
incompatible with this FastMCP/Pydantic 2 inference profile. Training is not
supported by this MCP setup.

## Directory Structure

```
./
├── README.md                      # This file
├── requirements.txt               # Inference dependencies
├── requirements-dev.txt           # Test dependencies
├── quick_setup.sh                 # Transactional pinned-commit installer
├── env/                           # Isolated Python environment
├── outputs/                       # Default output root (created on demand)
├── src/                          # MCP server source code
│   ├── server.py                 # Main MCP server entry point
│   ├── jobs/                     # Job management system
│   │   ├── __init__.py
│   │   └── manager.py            # Background job execution
│   └── tools/                    # MCP tool definitions
│       └── __init__.py
├── scripts/                      # Clean, standalone scripts
│   ├── rna_structure_predict.py  # RNA structure prediction
│   ├── rna_model_evaluate.py     # Model evaluation
│   └── rna_model_manager.py      # Model/dataset management
├── configs/                      # Configuration files
│   ├── default_config.json       # Default settings
│   ├── rna_structure_predict_config.json
│   ├── rna_model_evaluate_config.json
│   └── rna_model_manager_config.json
├── tests/                        # Test scripts
│   └── test_mcp.py              # MCP server tests
├── jobs/                         # Job execution directory (created automatically)
├── examples/                     # Use case scripts and demo data
│   ├── use_case_1_rna_prediction.py       # Single sequence prediction
│   ├── use_case_2_model_evaluation.py     # Model evaluation
│   ├── use_case_3_download_models.py      # Model management
│   ├── data/                     # Demo input data
│   │   └── sample_sequences.txt  # Example RNA sequences
│   ├── models/                   # Pre-trained models (download required)
│   │   └── sample_config.yml     # Sample configuration
│   └── README.md                 # Examples documentation
├── reports/                      # Setup reports and analysis
│   ├── step3_environment.md      # Environment setup report
│   ├── step3_use_cases.md        # Use cases analysis
│   └── step6_mcp_tools.md        # MCP tools documentation
└── repo/
    └── RNAformer/                # Pinned upstream checkout
```

## MCP Tools Available

### ⚡ Sync Tools (Immediate Response)

| Tool | Description | Runtime |
|------|-------------|---------|
| `predict_rna_structure` | Predict RNA secondary structure for single sequence | 10-60 sec |
| `manage_rna_models` | Download/manage models and datasets | varies |
| `get_job_status` | Check status of submitted job | instant |
| `get_job_result` | Get results of completed job | instant |
| `get_job_log` | View job execution logs | instant |
| `cancel_job` | Cancel running job | instant |
| `list_jobs` | List all submitted jobs | instant |

### 🔄 Submit Tools (Background Processing)

| Tool | Description | Runtime |
|------|-------------|---------|
| `submit_model_evaluation` | Evaluate model on test datasets | 10+ min |
| `submit_batch_rna_prediction` | Batch prediction for multiple sequences | varies |

### Usage Examples

**Quick Structure Prediction:**
```
Use predict_rna_structure with sequence "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA"
```

**Long-Running Evaluation:**
Job IDs are 8 lowercase hexadecimal characters.

`get_job_status` returns a stable envelope: top-level `status` is always
`success` or `error` for the API call, while `job_status` is the job state
(`pending`, `running`, `completed`, `failed`, or `cancelled`).

```json
{"status": "success", "job_id": "abc12345", "job_status": "running"}
{"status": "success", "job_id": "abc12345", "job_status": "failed", "error": "..."}
{"status": "error", "error": "Job abc12345 not found"}
```

```
1. Submit: submit_model_evaluation with dataset "all"
2. Check: get_job_status with job_id "abc12345"
3. Result: get_job_result with job_id "abc12345"
```

**Model Management:**
```
Use manage_rna_models with action "list_models"
Use manage_rna_models with action "download" and model_name "intra_family"
Use manage_rna_models with action "download" and dataset_name "test_sets"
```

Terminal job directories can be inspected without deleting them:

```bash
./env/bin/python scripts/cleanup_jobs.py --days 7
```

After reviewing the candidate list, deletion requires explicit `--apply`:

```bash
./env/bin/python scripts/cleanup_jobs.py --days 7 --apply
```

## Core Features

### 🧬 RNA Secondary Structure Prediction
- **Single Sequence Analysis**: Predict base pairing for individual RNA molecules
- **Batch Processing**: Evaluate multiple sequences efficiently
- **Confidence Scoring**: Get probability estimates for each predicted base pair
- **Multiple Model Support**: Choose from 4 pre-trained models optimized for different scenarios

### 🔄 Advanced Recycling
- **Iterative Refinement**: Use recycling for improved prediction accuracy
- **Configurable Cycles**: Adjust recycling steps (typically 6-10) based on accuracy requirements
- **Memory Efficient**: Optimized for both GPU and CPU inference

### 📊 Comprehensive Evaluation
- **Benchmark Datasets**: Test on PDB, BPRNA, and synthetic datasets
- **Multiple Metrics**: F1-score, MCC, precision, recall, solved rate
- **Confusion Matrix**: Detailed statistical analysis
- **Performance Reports**: JSON export for further analysis

### 🎯 Model Management
- **Pre-trained Models**: 4 specialized models (32M parameters each)
  - **Biophysical Model**: General-purpose RNA folding
  - **BPRNA Model**: Database-optimized structures
  - **Intra-family**: Fine-tuned for similar RNA families
  - **Inter-family**: Optimized for diverse RNA types
- **Automatic Downloads**: Streamlined model acquisition
- **Version Control**: Track model versions and configurations

## Available Models

| Model | Parameters | Specialization | Best For |
|-------|------------|----------------|----------|
| `biophysical` | 32M | Biophysical modeling | General RNA structure prediction |
| `bprna` | 32M | BPRNA database training | Known RNA database structures |
| `intra_family` | 32M | Intra-family fine-tuning | Similar RNA family members |
| `inter_family` | 32M | Inter-family fine-tuning | Diverse RNA types |

Each model includes:
- **State Dictionary** (.pth): Neural network weights
- **Configuration** (.yml): Model architecture and parameters

The download identifiers are exactly `biophysical`, `bprna`,
`intra_family`, and `inter_family`. There is one dataset download artifact,
`test_sets`; values such as `pdb_ts1`, `synthetic`, and `bprna` are evaluation
selectors within that fixture, not separate download names.

## Example Usage

### Quick RNA Prediction
```bash
# Predict structure for a tRNA sequence
./env/bin/python examples/use_case_1_rna_prediction.py

# Custom sequence with specific model
./env/bin/python examples/use_case_1_rna_prediction.py \
    --sequence "GGGGAAAAAAAACCCC" \
    --cycling 6 \
    --output my_prediction.json
```

### Model Evaluation
```bash
# Evaluate on all test sets
./env/bin/python examples/use_case_2_model_evaluation.py

# Quick synthetic dataset test
./env/bin/python examples/use_case_2_model_evaluation.py --eval_synthetic

# Save results (per-sample metrics are included)
./env/bin/python examples/use_case_2_model_evaluation.py --output evaluation.json
```

### Model Management
```bash
# List available models
./env/bin/python examples/use_case_3_download_models.py --list_models

# Check download status
./env/bin/python examples/use_case_3_download_models.py --status

# Download the single official test-set fixture
./env/bin/python examples/use_case_3_download_models.py --dataset test_sets

# Create test data
./env/bin/python examples/use_case_3_download_models.py --create_samples
```

## Performance Characteristics

### Prediction Performance

The following steady-state measurements used the `intra_family` model in fp32
on a Tesla T4 with six cycling steps. First-call latency additionally includes
model loading (typically a few seconds).

| Sequence length | Median steady-state time |
|---:|---:|
| 100 nt | 0.842 s |
| 200 nt | 3.468 s |
| 300 nt | 8.552 s |
| 400 nt | 16.434 s |
| 500 nt | 27.804 s |

The 500 nt measurement reserved approximately 7.0 GiB of GPU memory. The
performance curve used homogeneous `A` sequences to measure compute and memory
scaling; it is not an accuracy benchmark.

Measured full-fixture evaluation times on the same device were approximately
82.7 seconds for all four PDB subsets (153 samples), 2,277 seconds for the
3,344-sample synthetic set, and 3,521 seconds for the 1,305-sample BPRNA set.
The complete 4,802-sample benchmark took about 1 hour 38 minutes in aggregate.

### Hardware Requirements
- **Minimum**: CPU-only, 4GB RAM
- **Recommended**: CUDA GPU, 8GB+ VRAM, 16GB+ RAM
- **Storage**: 6GB+ for the environment and models
- **Precision**: RNAformer inference runs in fp32 on CPU and CUDA; there is no
  silent half-precision fallback.

### Measured Local Benchmark

The audited full benchmark used `intra_family`, fp32, a Tesla T4, six cycling
steps, and a confidence threshold of 0.5:

| Dataset | Samples | F1 | MCC | Solved rate |
|---|---:|---:|---:|---:|
| `pdb_ts1` | 67 | 0.6938 | 0.6952 | 0.0000 |
| `pdb_ts2` | 39 | 0.7713 | 0.7714 | 0.0256 |
| `pdb_ts3` | 19 | 0.7056 | 0.7064 | 0.0000 |
| `pdb_ts_hard` | 28 | 0.6171 | 0.6206 | 0.0000 |
| `bprna_ts0` | 1,305 | 0.5660 | 0.5775 | 0.0352 |
| `synthetic_test` | 3,344 | 0.5510 | 0.5546 | 0.0033 |

These are measured values for this packaged model and configuration, not a
general accuracy guarantee or a direct reproduction of every setting from the
upstream paper.

## Troubleshooting

### Environment Issues

**Missing models:**
```bash
Error: Model file not found: examples/models/...
```
**Solution**: Download models using:
```bash
# One or more model identifiers
./env/bin/python scripts/rna_model_manager.py --action download --model intra_family

# The single official evaluation fixture
./env/bin/python scripts/rna_model_manager.py --action download --dataset test_sets
```

**CUDA Memory Issues:**
```bash
RuntimeError: CUDA out of memory
```
**Solutions**:
1. Use CPU: `--device cpu`
2. Reduce sequence length
3. Lower recycling steps: `--cycling 3`
4. Close other GPU applications

**Import Errors:**
```bash
ImportError: No module named 'RNAformer'
```
**Solutions**:
1. Run `bash quick_setup.sh` again to reuse or rebuild the environment.
2. Run `./env/bin/python -m pip check`.
3. Start with `./env/bin/python src/server.py`.

### Performance Issues

**Slow Predictions:**
- Use GPU acceleration: `--device cuda`
- Reduce recycling: `--cycling 3`
- Keep fp32 precision; half precision is unsupported by the audited profile

**Large Memory Usage:**
- Process sequences individually
- Use CPU for very long sequences
- Monitor system resources

### Common Fixes

1. **Repair dependencies**: `./env/bin/python -m pip install -r requirements.txt`
2. **Check consistency**: `./env/bin/python -m pip check`
3. **Rebuild transactionally**: `bash quick_setup.sh`

## Technical Details

### Model Architecture
- **Base**: Transformer with axial attention
- **Latent Space**: 2D representation for RNA structure
- **Recycling**: Iterative refinement mechanism
- **Input**: RNA sequences (A, C, G, U, N)
- **Output**: Base pair probability matrix

### Data Formats

**Input Sequences:**
```
# Plain text RNA sequences
GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA
```

**Output Predictions (JSON):**
```json
{
  "schema_version": "1.0",
  "result": {
    "sequence": "GCCCGCAUGGUGAAAUCGGU...",
    "base_pairs": [[0, 75], [1, 74], [2, 73]],
    "confidence_scores": [0.95, 0.92, 0.88],
    "cycling_steps": 6,
    "device": "cuda"
  },
  "metadata": {
    "model_path": "examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth"
  }
}
```

**Evaluation Results (JSON):**
```json
{
  "schema_version": "1.0",
  "result": {
    "dataset_results": {
      "pdb_ts1": {
        "overall_metrics": {
          "f1_score": 0.785,
          "mcc": 0.623,
          "precision": 0.821,
          "recall": 0.752
        }
      }
    }
  },
  "metadata": {
    "source_file": "examples/data/test_sets.plk"
  }
}
```

## Development Notes

### Environment Strategy
- **Single inference environment**: Python 3.10-3.11 with the pinned requirements
- **Package managers**: `uv`, `mamba`, `conda`, `virtualenv`, or `venv`
- **Upstream source**: cloned only at `196e7dea01e5446cfbcb9e9b594cd10a8b537372`
- **Precision**: explicit fp32 for model parameters and inference on CPU/CUDA
- **Training**: unsupported; `deepspeed==0.9.5` is not installed because it
  conflicts with the Pydantic 2 MCP stack

### Installation Verification
The installation process includes automatic verification of:
- [x] Python 3.10-3.11 compatibility
- [x] Inference requirements and a passing `pip check`
- [x] FastMCP, MCP, Pydantic, Loguru, PyTorch, and RNAformer imports
- [x] MCP server module import

### Known Limitations
1. **Flash Attention**: Requires Ampere/Ada/Hopper GPUs (A100, RTX 3090+)
2. **Sequence Length**: Model-specific maximums are 500 nucleotides for
   intra-family/inter-family models, 490 for BPRNA, and 200 for biophysical
   (500/490/200)
3. **Model Size**: Large models require significant GPU memory
4. **Half Precision**: The pinned upstream checkout is patched during setup so
   its fp16 attention mask is representable on T4. The MCP inference profile
   deliberately continues to run fp32.
5. **Training**: DeepSpeed-based training is outside the MCP inference profile

## Citation

If you use this MCP server in your research, please cite the original RNAformer paper:

```bibtex
@article{rnaformer2024,
  title={RNAformer: A Simple Yet Effective Deep Learning Model for RNA Secondary Structure Prediction},
  author={Franke, Joerg K.H. and Koeksal, Ryan and others},
  journal={bioRxiv},
  year={2024},
  doi={10.1101/2024.02.12.579881}
}
```

## Support

- **Documentation**: See `examples/README.md` for detailed use cases
- **Issues**: Check `reports/` directory for setup diagnostics
- **Original Repository**: https://github.com/automl/RNAformer
- **Paper**: https://www.biorxiv.org/content/10.1101/2024.02.12.579881v1

## License

This MCP implementation follows the same license as the original RNAformer repository.
The RNAformer model and code are available under academic and research use terms.
