# RNAformer Use Cases and Examples

This directory contains standalone Python scripts demonstrating common RNAformer use cases. Each script is self-contained and can be run independently to showcase different aspects of RNA secondary structure prediction.

Install the pinned inference environment before running the examples:

```bash
bash ../quick_setup.sh
source ../env/bin/activate
```

Commands below assume that environment is active. Test dependencies are
available from `../requirements-dev.txt`.

## Available Use Cases

### 1. Single RNA Sequence Prediction
**Script**: `use_case_1_rna_prediction.py`

Predict the secondary structure of a single RNA sequence using a pre-trained RNAformer model.

**Example Usage**:
```bash
# Using default tRNA sequence
python use_case_1_rna_prediction.py

# Custom sequence with specific model
python use_case_1_rna_prediction.py \
    --sequence "GCCCGCAUGGUGAAAUCGGUAAACACAUCGCACUAAUGCGCCGCCUCUGGCUUGCCGGUUCAAGUCCGGCUGCGGGCACCA" \
    --state_dict examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth \
    --config examples/models/RNAformer_32M_config_intra_family_finetuned.yml \
    --cycling 6 \
    --output prediction_results.json
```

**Features**:
- Supports any RNA sequence (A, C, G, U)
- Configurable recycling steps for iterative refinement
- JSON output format
- GPU/CPU automatic detection
- Confidence scores for predicted base pairs

---

### 2. Model Evaluation on Test Datasets
**Script**: `use_case_2_model_evaluation.py`

Evaluate RNAformer models on the official benchmark fixture and compute
comprehensive metrics. This example delegates to the production evaluator in
`../scripts/rna_model_evaluate.py`; it does not fabricate ground truth.

**Example Usage**:
```bash
# Full evaluation on PDB test sets
python use_case_2_model_evaluation.py \
    --state_dict examples/models/RNAformer_32M_state_dict_intra_family_finetuned.pth \
    --config examples/models/RNAformer_32M_config_intra_family_finetuned.yml

# Evaluate on specific datasets
python use_case_2_model_evaluation.py --eval_synthetic  # Synthetic test set only
python use_case_2_model_evaluation.py --eval_bprna     # BPRNA test set only

# Save results (per-sample metrics are included)
python use_case_2_model_evaluation.py --output evaluation_results.json
```

**Features**:
- Multiple evaluation selectors (PDB, synthetic, BPRNA)
- Official `test_sets.plk` targets and provenance
- Comprehensive metrics (F1, MCC, precision, recall, solved rate)
- Per-sample and aggregate statistics
- Confusion matrix analysis
- JSON output format

---

### 3. Model and Dataset Management
**Script**: `use_case_3_download_models.py`

Download and manage pre-trained RNAformer models and datasets.

**Example Usage**:
```bash
# List available models and datasets
python use_case_3_download_models.py --list_models
python use_case_3_download_models.py --list_datasets

# Check download status
python use_case_3_download_models.py --status

# Create sample data for testing
python use_case_3_download_models.py --create_samples

# Download a specific model
python use_case_3_download_models.py --model intra_family

# Download the single official fixture through the production manager
python use_case_3_download_models.py --dataset test_sets
```

**Features**:
- Delegates URLs, hashes, retries, and artifact catalog to `scripts/rna_model_manager.py`
- Uses the single official `datasets/test_sets.plk` artifact
- Supports model availability checks, status, sample data, and integrity verification

---

## Directory Structure

```
examples/
├── README.md                           # This file
├── use_case_1_rna_prediction.py        # Single sequence prediction
├── use_case_2_model_evaluation.py      # Model evaluation
├── use_case_3_download_models.py       # Model/dataset management
├── data/                               # Sample input data
│   ├── sample_sequences.txt            # Example RNA sequences
│   └── ...                             # Additional test data
└── models/                             # Pre-trained models
    ├── *.pth                           # Model weights
    ├── *.yml                           # Model configurations
    └── ...                             # Additional model files
```

## Available Models

RNAformer provides several pre-trained models optimized for different scenarios:

| Model | Description | Use Case |
|-------|-------------|----------|
| `biophysical` | Trained on biophysical model data | General RNA structure prediction |
| `bprna` | Trained on BPRNA dataset | Database-style RNA structures |
| `intra_family` | Fine-tuned on intra-family data | Similar RNA families |
| `inter_family` | Fine-tuned on inter-family data | Diverse RNA families |

These four identifiers are model download names. Dataset download uses the
single `test_sets` artifact; names such as `synthetic`, `bprna`, `pdb_ts1`,
`pdb_ts2`, `pdb_ts3`, and `pdb_ts_hard` select subsets inside that fixture.

## Sample Data

The `data/` directory contains example RNA sequences for testing:

- **tRNA sequences**: Transfer RNA with known structures
- **rRNA fragments**: Ribosomal RNA segments
- **Short test sequences**: Minimal examples for quick testing

## Requirements

All scripts require:
- Python 3.10-3.11
- The pinned inference dependencies in `../requirements.txt`
- No training stack; `deepspeed` is unsupported in this profile

## Quick Start

1. **Set up the environment**:
   ```bash
   bash ../quick_setup.sh
   source ../env/bin/activate
   ```

2. **Create sample data**:
   ```bash
   python use_case_3_download_models.py --create_samples
   ```

3. **Run a basic prediction**:
   ```bash
   python use_case_1_rna_prediction.py
   ```

## Output Formats

Prediction and evaluation JSON paths are confined to the `outputs/` root by
default. Set `RNAFORMER_OUTPUT_ROOT=/path/to/outputs` to change the root;
absolute paths and `..` segments are rejected. Downloaded model and dataset
artifacts stay under the selected `--base_dir` instead of the output root.

### Prediction Output
```json
{
  "sequence": "GCCCGCAUGGUGAAAUCGGU...",
  "sequence_length": 76,
  "base_pairs": [[0, 75], [1, 74], [2, 73], ...],
  "confidence_scores": [0.95, 0.92, 0.88, ...],
  "cycling_steps": 6,
  "device": "cuda",
  "model_path": "examples/models/...",
  "config_path": "examples/models/..."
}
```

### Evaluation Output
```json
{
  "model_path": "examples/models/...",
  "cycling_steps": 6,
  "dataset_results": {
    "pdb_ts1": {
      "overall_metrics": {
        "f1_score": 0.785,
        "mcc": 0.623,
        "precision": 0.821,
        "recall": 0.752,
        "solved_rate": 0.15
      }
    }
  }
}
```

## Performance Notes

- **GPU Acceleration**: All scripts automatically detect and use CUDA if available
- **Precision**: Model weights and inference run in fp32 on CPU and CUDA, with
  no silent half-precision fallback
- **Memory Usage**: Large models require 8GB+ GPU memory for optimal performance
- **Cycling**: Higher cycling values (6-10) improve accuracy but increase computation time
- **Batch Size**: Evaluation scripts process samples individually for memory efficiency

## Troubleshooting

### Common Issues

1. **Missing models**:
   ```
   Error: Model file not found: examples/models/...
   ```
   **Solution**: Run the download script or check model paths

2. **CUDA out of memory**:
   ```
   RuntimeError: CUDA out of memory
   ```
   **Solution**: Use `--device cpu` or reduce sequence length

3. **Import errors**:
   ```
   ImportError: No module named 'RNAformer'
   ```
   **Solution**: Run `bash ../quick_setup.sh` and use `../env/bin/python`

### Getting Help

For additional support:
1. Check the main RNAformer repository: https://github.com/automl/RNAformer
2. Review the original paper: https://www.biorxiv.org/content/10.1101/2024.02.12.579881v1
3. Contact the maintainers (see main README)

## Citation

If you use these examples in your research, please cite the original RNAformer paper:

```bibtex
@article{rnaformer2024,
  title={RNAformer: A Simple Yet Effective Deep Learning Model for RNA Secondary Structure Prediction},
  author={Franke, Joerg K.H. and others},
  journal={bioRxiv},
  year={2024}
}
```
