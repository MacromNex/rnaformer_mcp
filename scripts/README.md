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

## Usage

### Prerequisites

1. **Activate Environment**:
   ```bash
   # Activate the conda environment
   eval "$(mamba shell hook --shell bash)"  # Initialize mamba if needed
   mamba activate ./env  # or: conda activate ./env
   ```

2. **Optional - Download Models** (for full functionality):
   ```bash
   bash repo/RNAformer/download_all_models.sh
   bash repo/RNAformer/download_all_datasets.sh
   ```

### Script Usage Examples

#### 1. RNA Structure Prediction

```bash
# Basic usage
python scripts/rna_structure_predict.py \
  --input "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA" \
  --output results/prediction.json

# With custom parameters
python scripts/rna_structure_predict.py \
  --input "GCCCGCAU" \
  --output results/prediction.json \
  --cycling 10 \
  --threshold 0.6 \
  --verbose

# With custom config
python scripts/rna_structure_predict.py \
  --input "GCCCGCAU" \
  --output results/prediction.json \
  --config configs/custom_predict.json
```

#### 2. Model Evaluation

```bash
# Evaluate on synthetic dataset
python scripts/rna_model_evaluate.py \
  --input synthetic \
  --output results/evaluation.json

# Evaluate on all datasets
python scripts/rna_model_evaluate.py \
  --input all \
  --output results/full_evaluation.json \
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

# Create sample files for testing
python scripts/rna_model_manager.py --action create_samples

# List available datasets
python scripts/rna_model_manager.py --action list_datasets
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
To download models, run: bash repo/RNAformer/download_all_models.sh
```

### Invalid Input
```bash
❌ Error: Invalid characters in sequence. Only A, C, G, U, N are allowed.
```

### Missing Dependencies
```bash
❌ Error importing required modules: No module named 'torch'
Please ensure the conda environment is activated and all dependencies are installed.
```

## Dependencies

### Essential (all scripts)
- `python>=3.8`
- `numpy`
- `pathlib` (standard library)
- `argparse` (standard library)
- `json` (standard library)

### ML-specific (prediction & evaluation)
- `torch>=2.0`
- `yaml`

### Optional
- `tabulate` (for table formatting in evaluation)
- `tqdm` (enhanced progress bars)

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
- **Memory usage**: ~2GB when models are loaded
- **Device support**: Auto-detects CUDA availability, falls back to CPU
- **Lazy loading**: Repo dependencies are only loaded when needed

## Troubleshooting

### Environment Issues
```bash
# Reinitialize mamba if needed
eval "$(mamba shell hook --shell bash)"
mamba activate ./env
```

### Missing Models
```bash
# Download all models (requires ~500MB disk space)
bash repo/RNAformer/download_all_models.sh

# Or create sample files for testing
python scripts/rna_model_manager.py --action create_samples
```

### Import Errors
```bash
# Check if environment is properly activated
python -c "import torch; print('PyTorch available')"

# Install missing dependencies
mamba install pytorch numpy pyyaml -c pytorch
```

---

**Note**: Scripts are designed to work with or without downloaded models. When models are missing, they provide clear error messages with instructions for downloading them. The model manager script works independently and can be used to download models as needed.