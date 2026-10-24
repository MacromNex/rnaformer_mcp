# MCP Scripts

Clean, self-contained scripts extracted from use cases for MCP tool wrapping.

## Design Principles

1. **Minimal Dependencies**: Only essential packages imported
2. **Self-Contained**: Functions inlined where possible to reduce repo dependencies
3. **Configurable**: Parameters in config files, not hardcoded
4. **MCP-Ready**: Each script has a main function ready for MCP wrapping
5. **Graceful Error Handling**: Clear error messages when models/data are missing

## Scripts

| Script | Description | Repo Dependent | Config | Status |
|--------|-------------|----------------|--------|--------|
| `rna_structure_predict.py` | Predict RNA secondary structure | Yes (model) | `configs/rna_structure_predict_config.json` | ✅ Ready |
| `rna_model_evaluate.py` | Evaluate models on datasets | Yes (model) | `configs/rna_model_evaluate_config.json` | ✅ Ready |
| `rna_model_manager.py` | Download and manage models | No | `configs/rna_model_manager_config.json` | ✅ Ready |
| `cleanup_jobs.py` | Dry-run or remove old terminal jobs | No | - | ✅ Ready |

## Usage

### Prerequisites

1. **Install and activate the inference environment**:
   ```bash
   bash quick_setup.sh
   source ./env/bin/activate
   ```

2. **Optional - Download a model and the evaluation fixture**:
   ```bash
   python scripts/rna_model_manager.py \
     --action download --model intra_family
   python scripts/rna_model_manager.py \
     --action download --dataset test_sets
   ```

### Script Usage Examples

#### 1. RNA Structure Prediction

```bash
# Basic usage
python scripts/rna_structure_predict.py \
  --input "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA" \
  --output predictions/prediction.json

# With custom parameters
python scripts/rna_structure_predict.py \
  --input "GCCCGCAU" \
  --output predictions/prediction.json \
  --cycling 10 \
  --threshold 0.6 \
  --verbose

# With custom config
python scripts/rna_structure_predict.py \
  --input "GCCCGCAU" \
  --output predictions/prediction.json \
  --config configs/custom_predict.json
```

#### 2. Model Evaluation

```bash
# All selectors read the single official test_sets fixture
# Evaluate on the synthetic selector
python scripts/rna_model_evaluate.py \
  --input synthetic \
  --output evaluations/synthetic.json

# Evaluate on all datasets
python scripts/rna_model_evaluate.py \
  --input all \
  --output evaluations/full.json \
  --verbose

# With custom model
python scripts/rna_model_evaluate.py \
  --input bprna \
  --model_path examples/models/custom_model.pth \
  --config_path examples/models/custom_config.yml
```

#### 3. Model Management

```bash
# List available models
python scripts/rna_model_manager.py --action list_models

# Check download status
python scripts/rna_model_manager.py --action status

# Download a specific model
python scripts/rna_model_manager.py \
  --action download \
  --model intra_family

# Download the only dataset artifact (contains all evaluation selectors)
python scripts/rna_model_manager.py \
  --action download \
  --dataset test_sets

# Create sample files for testing
python scripts/rna_model_manager.py --action create_samples

# List available datasets
python scripts/rna_model_manager.py --action list_datasets
```

### Job cleanup

The cleanup command defaults to dry-run. Review `candidates` first, then pass
`--apply` to delete only terminal jobs older than the retention window:

```bash
python scripts/cleanup_jobs.py --days 7
python scripts/cleanup_jobs.py --days 7 --apply
```

## Configuration

Each script can be configured using JSON configuration files in `configs/`:

- `configs/rna_structure_predict_config.json` - Prediction parameters
- `configs/rna_model_evaluate_config.json` - Evaluation settings
- `configs/rna_model_manager_config.json` - Download and management settings
- `configs/default_config.json` - Default settings for all scripts

### Custom Configuration Example

```json
{
  "model": {
    "path": "examples/models/custom_model.pth",
    "config_path": "examples/models/custom_config.yml",
    "device": "cuda"
  },
  "processing": {
    "cycling_steps": 10,
    "confidence_threshold": 0.7
  }
}
```

## For MCP Wrapping (Step 6)

Each script exports a main function that can be wrapped as an MCP tool:

### RNA Structure Prediction
```python
from scripts.rna_structure_predict import run_rna_structure_predict

@mcp.tool()
def predict_rna_structure(sequence: str, output_file: str = None, **kwargs):
    """Predict RNA secondary structure from sequence using RNAformer."""
    return run_rna_structure_predict(sequence, output_file, **kwargs)
```

### Model Evaluation
```python
from scripts.rna_model_evaluate import run_rna_model_evaluate

@mcp.tool()
def evaluate_rna_model(dataset: str, output_file: str = None, **kwargs):
    """Evaluate RNAformer model on benchmark datasets."""
    return run_rna_model_evaluate(dataset, output_file, **kwargs)
```

### Model Management
```python
from scripts.rna_model_manager import run_rna_model_manager

@mcp.tool()
def manage_rna_models(action: str, model_name: str = None, **kwargs):
    """Download and manage RNAformer models and datasets."""
    return run_rna_model_manager(action, model_name, **kwargs)
```

## Error Handling

All scripts handle common errors gracefully:

### Missing Models
```bash
❌ Error during prediction: Model file not found: examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth
To download models, run: python scripts/rna_model_manager.py --action download --model intra_family
```

### Invalid Input
```bash
❌ Error: Invalid characters in sequence. Only A, C, G, U, N are allowed.
```

### Missing Dependencies
```bash
❌ Error importing required modules: No module named 'torch'
Run `bash quick_setup.sh`, then use `./env/bin/python`.
```

## Dependencies

Install the pinned inference profile with `python -m pip install -r
requirements.txt`. It includes FastMCP/MCP, Pydantic, Loguru, PyTorch, NumPy,
PyYAML, setuptools, einops, LoRA, rotary embeddings, pandas, tabulate, and tqdm.
`requirements-dev.txt` adds pytest.

Training dependencies, including `deepspeed`, are unsupported in this
inference profile.

## Output Root and Precision

Relative output paths resolve under `outputs/` by default. Set
`RNAFORMER_OUTPUT_ROOT=/path/to/outputs` to move the root. Absolute paths and
`..` segments are rejected.

Inference loads all models and inputs in fp32 on CPU and CUDA. No silent
half-precision fallback is used.

## File Structure

```
scripts/
├── rna_structure_predict.py    # RNA secondary structure prediction
├── rna_model_evaluate.py       # Model evaluation on benchmarks
├── rna_model_manager.py        # Model and dataset management
└── README.md                   # This file

configs/
├── rna_structure_predict_config.json
├── rna_model_evaluate_config.json
├── rna_model_manager_config.json
└── default_config.json

# Created by model manager:
examples/
├── models/
│   └── sample_config.yml       # Sample model config
└── data/
    └── sample_sequences.txt    # Sample RNA sequences
```

## Performance Notes

- **Startup time**: ~2-3 seconds for scripts with model dependencies
- **Memory usage**: roughly 2GB system RAM; CUDA peak allocation ranges from
  about 300 MiB at 100 nt to 6.56 GiB at 500 nt for the default model
- **Device support**: Auto-detects CUDA availability, falls back to CPU
- **Precision**: fp32 on both CPU and CUDA
- **Lazy loading**: Repo dependencies are only loaded when needed

## Troubleshooting

### Environment Issues
```bash
# Reuse only after validation or rebuild transactionally
bash quick_setup.sh
source ./env/bin/activate
```

### Missing Models
```bash
# Download a model
python scripts/rna_model_manager.py --action download --model intra_family

# Download the official evaluation fixture
python scripts/rna_model_manager.py --action download --dataset test_sets

# Or create sample files for testing
python scripts/rna_model_manager.py --action create_samples
```

### Import Errors
```bash
# Check if environment is properly activated
./env/bin/python -c "import torch; print('PyTorch available')"

# Repair the pinned inference dependencies
./env/bin/python -m pip install -r requirements.txt
./env/bin/python -m pip check
```

---

**Note**: Scripts are designed to work with or without downloaded models. When models are missing, they provide clear error messages with instructions for downloading them. The model manager script works independently and can be used to download models as needed.
