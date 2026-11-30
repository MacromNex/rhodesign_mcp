# RhoDesign MCP

> AI-powered RNA sequence design from 3D structure using deep learning inverse folding

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Local Usage (Scripts)](#local-usage-scripts)
- [MCP Server Installation](#mcp-server-installation)
- [Using with Claude Code](#using-with-claude-code)
- [Using with Gemini CLI](#using-with-gemini-cli)
- [Available Tools](#available-tools)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)

## Overview

RhoDesign MCP provides AI-powered RNA sequence design from 3D structures using transformer-based inverse folding models. Given a PDB structure file (with optional secondary structure constraints), it generates RNA sequences that are likely to fold into the given 3D structure.

### Features
- **Dual Design Modes**: With or without secondary structure constraints
- **Measured Recovery**: 52.8% mean on the author-published, separately
  downloaded 279-structure Zenodo test set;
  upstream cross-fold notebooks report about 63-65% on their filtered subsets
- **Batch Processing**: Handle multiple structures efficiently
- **GPU Support**: CUDA is required by the pinned RhoDesign inference implementation
- **Job Management**: Background processing for large datasets
- **Multiple Interfaces**: Direct scripts, MCP server, or Claude Code integration

### Directory Structure
```
./
├── README.md               # This file
├── env/                    # Conda environment (Python 3.10 for MCP)
├── env_py39/              # Legacy environment (Python 3.9 for RhoDesign)
├── src/
│   └── server.py           # MCP server with 14 tools
├── scripts/
│   ├── rna_structure_to_sequence_with_ss.py    # RNA design with secondary structure
│   ├── rna_structure_to_sequence_no_ss.py      # RNA design (3D structure only)
│   ├── rna_batch_evaluation.py                 # Batch processing and benchmarking
│   └── lib/                                     # Shared utilities
├── examples/
│   └── data/               # Demo data (2zh6_B.pdb, 2zh6_B.npy, pred_seq.fasta)
├── configs/                # Configuration files
├── checkpoint/             # Model files (download required)
└── repo/                   # Original RhoDesign repository
```

---

## Installation

### Prerequisites
- Conda or Mamba (mamba recommended for faster installation)
- Python 3.9+ and 3.10+
- CUDA 11.3+ (required; CPU inference is not supported)
- 8GB+ RAM
- ~8 GB storage for environments, pinned source, and checkpoints; datasets add
  further space

### Quick Setup

The easiest way to set up the environment is using the provided setup script:

```bash
cd rhodesign_mcp
bash quick_setup.sh
```

This will automatically create both the MCP environment and the legacy RhoDesign environment.

### Manual Installation (Alternative)

If you prefer manual installation:

```bash
# Clone the exact upstream source used by the wrappers
mkdir -p repo
git clone https://github.com/ml4bio/RhoDesign.git repo/RhoDesign
git -C repo/RhoDesign checkout --detach 70b34f28ae8bb28afd46fc311988ea81dd509af1

# Create MCP environment
mamba create -p ./env python=3.10 pip -y
mamba activate ./env
pip install "fastmcp==2.14.1" "mcp==1.30.0" "loguru==0.7.3"

# Create the model environment without incompatible prebuilt PyG pins
grep -vE 'torch-(cluster|scatter|sparse|spline-conv)' \
  repo/RhoDesign/environment.yml > repo/RhoDesign/environment.mcp.yml
mamba env create -f repo/RhoDesign/environment.mcp.yml -p ./env_py39 -y
./env_py39/bin/python -m pip install \
  --find-links "https://data.pyg.org/whl/torch-1.12.1+cu113.html" \
  "torch-scatter==2.1.0" "torch-sparse==0.6.16" \
  "torch-cluster==1.6.0" "torch-spline-conv==1.2.1"
```

For non-standard layouts, set these absolute paths in the MCP server
environment:

```bash
export RHO_DESIGN_PYTHON=/absolute/path/to/env_py39/bin/python
export RHO_DESIGN_REPO=/absolute/path/to/RhoDesign
export RHO_DESIGN_CHECKPOINT_DIR=/absolute/path/to/checkpoints
```

`RHO_DESIGN_PYTHON` is used for both synchronous and asynchronous model jobs.
`RHO_DESIGN_CHECKPOINT_DIR` supplies the default checkpoint directory without
requiring a repository symlink.
All model outputs are written inside a fresh, server-owned job directory.
`output_file` accepts only a basename; `output_dir` accepts only a relative
hint. Returned artifact paths always point inside the job directory.

### Download Model Checkpoints (Required)
```bash
# Download the author-published archive from Zenodo:
# https://doi.org/10.5281/zenodo.13892413
# Extract RhoDesign-20241005T050305Z-001.zip and place these files:
# - checkpoint/ss_apexp_best.pth (148,609,227 bytes; SHA-256 76abc226...98bad)
# - checkpoint/no_ss_apexp_best.pth (147,377,679 bytes; SHA-256 2302a459...a16e)
```

The `ss_apexp_best.pth` file is inside `checkpoint.tar.gz` in that archive.
Neither the paper nor Zenodo publishes per-file SHA-256 values; verify the
published archive MD5 first, then compare these locally computed hashes.

---

## Local Usage (Scripts)

You can use the scripts directly without MCP for local processing.

### Available Scripts

| Script | Description | Example |
|--------|-------------|---------|
| `rna_structure_to_sequence_with_ss.py` | RNA sequence design with secondary structure constraints | See below |
| `rna_structure_to_sequence_no_ss.py` | RNA sequence design from 3D structure only | See below |
| `rna_batch_evaluation.py` | Batch processing and benchmarking | See below |

### Script Examples

#### RNA Design with Secondary Structure

```bash
# Activate environment
mamba activate ./env_py39

# Run script
python scripts/rna_structure_to_sequence_with_ss.py \
  --pdb examples/data/2zh6_B.pdb \
  --ss examples/data/2zh6_B.npy \
  --output results/with_ss.fasta \
  --device 0
```

**Parameters:**
- `--pdb, -p`: Input PDB file with 3D RNA structure (required)
- `--ss, -s`: Secondary structure contact map (.npy file) (required)
- `--output, -o`: Output FASTA file path (default: auto-generated)
- `--device, -d`: CUDA device ID (required; default: 0)
- `--temperature, -t`: Sampling temperature (default: 1.0)
- `--config, -c`: Configuration file (optional)

#### RNA Design (3D Structure Only)

```bash
python scripts/rna_structure_to_sequence_no_ss.py \
  --pdb examples/data/2zh6_B.pdb \
  --output results/no_ss.fasta \
  --device 0
```

**Parameters:**
- `--pdb, -p`: Input PDB file with 3D RNA structure (required)
- `--output, -o`: Output FASTA file path (default: auto-generated)
- `--device, -d`: CUDA device ID (required; default: 0)
- `--temperature, -t`: Sampling temperature (default: 1.0)
- `--config, -c`: Configuration file (optional)

#### Batch Evaluation

```bash
python scripts/rna_batch_evaluation.py \
  --test_dir /absolute/path/to/test \
  --ss_dir /absolute/path/to/test_ss \
  --output results/batch.json \
  --max_files 10
```

**Parameters:**
- `--test_dir`: Directory containing test PDB files (required)
- `--ss_dir`: Directory containing secondary structure files (required)
- `--output, -o`: Output JSON file path (default: auto-generated)
- `--max_files`: Maximum number of files to process (optional)
- `--device, -d`: CUDA device ID (default: 0; CPU inference is unsupported)

---

## MCP Server Installation

### Option 1: Using fastmcp (Recommended)

```bash
# Install MCP server for Claude Code
mamba activate ./env
fastmcp install claude-code src/server.py --name RhoDesign
```

### Option 2: Manual Installation for Claude Code

```bash
# Add MCP server to Claude Code
claude mcp add RhoDesign -- $(pwd)/env/bin/python $(pwd)/src/server.py

# Verify installation
claude mcp list
```

### Option 3: Configure in a client settings file

Some clients accept JSON configuration. The exact file location depends on the
client version; use absolute paths on your machine:

```json
{
  "mcpServers": {
    "RhoDesign": {
      "command": "/absolute/path/to/rhodesign_mcp/env/bin/python",
      "args": ["/absolute/path/to/rhodesign_mcp/src/server.py"]
    }
  }
}
```

---

## Using with Claude Code

After installing the MCP server, you can use it directly in Claude Code.

### Quick Start

```bash
# Start Claude Code
claude
```

### Example Prompts

#### Tool Discovery
```
What tools are available from RhoDesign?
```

#### Basic Usage
```
Use predict_rna_sequence_with_ss with pdb_file @examples/data/2zh6_B.pdb and ss_file @examples/data/2zh6_B.npy
```

#### Design without Secondary Structure
```
Run predict_rna_sequence_no_ss on @examples/data/2zh6_B.pdb and save to results/output.fasta
```

#### Long-Running Tasks (Submit API)
```
Submit RNA sequence prediction with secondary structure for @examples/data/2zh6_B.pdb
Then check the job status
```

#### Batch Processing
```
Process these files in batch:
- @examples/data/2zh6_B.pdb
- @/absolute/path/to/structure2.pdb
- @/absolute/path/to/structure3.pdb
```

### Using @ References

In Claude Code, use `@` to reference files and directories:

| Reference | Description |
|-----------|-------------|
| `@examples/data/2zh6_B.pdb` | Reference the demo PDB file |
| `@examples/data/2zh6_B.npy` | Reference the demo secondary structure |
| `@configs/default_config.json` | Reference a config file |
| `@results/` | Reference output directory |

---

## Using with Gemini CLI

### Configuration

Use the client-supported MCP configuration location and absolute paths:

```json
{
  "mcpServers": {
    "RhoDesign": {
      "command": "/absolute/path/to/rhodesign_mcp/env/bin/python",
      "args": ["/absolute/path/to/rhodesign_mcp/src/server.py"]
    }
  }
}
```

### Example Prompts

```bash
# Start Gemini CLI
gemini

# Example prompts (same as Claude Code)
> What tools are available?
> Use predict_rna_sequence_with_ss with file examples/data/2zh6_B.pdb
```

---

## Available Tools

### Quick Operations (Sync API)

These tools return results immediately (< 10 minutes):

| Tool | Description | Parameters |
|------|-------------|------------|
| `predict_rna_sequence_with_ss` | Generate RNA sequence from 3D structure with secondary structure | `pdb_file`, `ss_file`, `output_file`, `device`, `temperature` |
| `predict_rna_sequence_no_ss` | Generate RNA sequence from 3D structure only | `pdb_file`, `output_file`, `device`, `temperature` |
| `validate_rna_structure` | Validate RNA structure file format and content | `pdb_file` |
| `get_example_data` | Get information about available example datasets | (none) |
| `get_available_configs` | Get information about configuration files | (none) |

### Long-Running Tasks (Submit API)

These tools return a job_id for tracking (> 10 minutes):

| Tool | Description | Parameters |
|------|-------------|------------|
| `submit_rna_sequence_prediction_with_ss` | Submit RNA sequence generation with secondary structure | `pdb_file`, `ss_file`, `output_dir`, `device`, `temperature`, `job_name` |
| `submit_rna_sequence_prediction_no_ss` | Submit RNA sequence generation without secondary structure | `pdb_file`, `output_dir`, `device`, `temperature`, `job_name` |
| `submit_rna_batch_evaluation` | Submit batch processing and benchmarking | `test_dir`, `ss_dir`, `output_dir`, `max_files`, `device`, `job_name` |
| `submit_batch_rna_prediction` | Submit batch processing for multiple structures | `input_files`, `prediction_type`, `ss_files`, `output_dir`, `device`, `temperature`, `job_name` |

### Job Management Tools

| Tool | Description |
|------|-------------|
| `get_job_status` | Check job progress and status |
| `get_job_result` | Get results when completed |
| `get_job_log` | View execution logs |
| `cancel_job` | Cancel running job |
| `list_jobs` | List all jobs |

---

## Examples

### Example 1: Single RNA Structure Design

**Goal:** Design an RNA sequence from a 3D structure with secondary structure constraints

**Using Script:**
```bash
mamba activate ./env_py39
python scripts/rna_structure_to_sequence_with_ss.py \
  --pdb examples/data/2zh6_B.pdb \
  --ss examples/data/2zh6_B.npy \
  --output results/example1.fasta
```

**Using MCP (in Claude Code):**
```
Use predict_rna_sequence_with_ss to process @examples/data/2zh6_B.pdb with secondary structure @examples/data/2zh6_B.npy and save results to results/example1.fasta
```

**Expected Output:**
- FASTA file with predicted RNA sequence
- Recovery rate metric (similarity to original sequence)
- Processing metadata

### Example 2: Structure-Only Design

**Goal:** Design RNA sequence from 3D structure only (no secondary structure)

**Using Script:**
```bash
mamba activate ./env_py39
python scripts/rna_structure_to_sequence_no_ss.py \
  --pdb examples/data/2zh6_B.pdb \
  --output results/example2.fasta
```

**Using MCP (in Claude Code):**
```
Run predict_rna_sequence_no_ss on @examples/data/2zh6_B.pdb and save to results/example2.fasta
```

**Expected Output:**
- FASTA file with predicted sequence
- Recovery rate and confidence metrics

### Example 3: Batch Processing

**Goal:** Process multiple structures at once

**Using Script:**
```bash
for f in data/*.pdb; do
  name="$(basename "$f" .pdb)"
  python scripts/rna_structure_to_sequence_no_ss.py \
    --pdb "$f" --output "results/batch/${name}.fasta"
done
```

**Using MCP (in Claude Code):**
```
Submit batch RNA prediction for all PDB files in @data/ directory with prediction_type "no_ss"
```

**Expected Output:**
- Batch job ID for tracking
- Individual FASTA files for each structure
- Summary statistics

---

## Demo Data

The `examples/data/` directory contains sample data for testing:

| File | Description | Use With |
|------|-------------|----------|
| `2zh6_B.pdb` | Sample RNA 3D structure (58KB) | Both prediction tools |
| `2zh6_B.npy` | Secondary structure contact map (1.3KB) | With-SS prediction tool |
| `pred_seq.fasta` | Example prediction output (59B) | Reference output |

---

## Configuration Files

The `configs/` directory contains configuration templates:

| Config | Description | Parameters |
|--------|-------------|------------|
| `structure_to_sequence_with_ss_config.json` | For RNA design with secondary structure | model checkpoint, inference settings |
| `structure_to_sequence_no_ss_config.json` | For RNA design without secondary structure | model checkpoint, inference settings |
| `batch_evaluation_config.json` | For batch processing | evaluation settings, file limits |
| `default_config.json` | Default settings for all scripts | paths, model info, validation rules |

### Config Example

```json
{
  "model": {
    "checkpoint": "checkpoint/ss_apexp_best.pth",
    "type": "with_secondary_structure"
  },
  "inference": {
    "device": 0,
    "temperature": 1.0,
    "random_seed": 1
  },
  "output": {
    "format": "fasta",
    "include_metadata": true
  }
}
```

---

## Troubleshooting

### Environment Issues

**Problem:** Environment not found
```bash
# Recreate environments
bash quick_setup.sh
```

**Problem:** Import errors
```bash
# Verify installation
mamba activate ./env_py39
python -c "import torch; print('PyTorch version:', torch.__version__)"
python -c "import biotite; print('Biotite available')"
```

**Problem:** CUDA issues
```bash
# Check CUDA availability
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
# RhoDesign's pinned sample() implementation requires CUDA. If this is False,
# the model path fails explicitly; there is no silent CPU fallback.
```

### MCP Issues

**Problem:** Server not found in Claude Code
```bash
# Check MCP registration
claude mcp list

# Re-add if needed
claude mcp remove RhoDesign
claude mcp add RhoDesign -- $(pwd)/env/bin/python $(pwd)/src/server.py
```

**Problem:** Tools not working
```bash
# Test server directly
mamba activate ./env
python -c "import sys; sys.path.insert(0, 'src'); import server; print('RhoDesign server import OK')"
```

### Model Issues

**Problem:** Model checkpoints missing
```bash
# Download from the official Zenodo record:
# https://doi.org/10.5281/zenodo.13892413
# Extract the archive and place in checkpoint/ directory:
ls checkpoint/
# Should show: ss_apexp_best.pth, no_ss_apexp_best.pth
```

**Problem:** Out of memory errors
```bash
# Verify the selected CUDA device; CPU inference is not supported
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### Job Issues

**Problem:** Job stuck in pending
```bash
# Check job directory
ls -la jobs/

# View job log
cat jobs/<job_id>/job.log
```

**Problem:** Job failed
```
Use get_job_log with job_id "<job_id>" and tail 100 to see error details
```

---

## Claude Code Integration

### Installation

The RhoDesign MCP server integrates seamlessly with Claude Code for AI-powered RNA design workflows.

#### Prerequisites
```bash
# Ensure Claude Code CLI is installed
which claude  # Should show path to claude command
```

#### Register MCP Server
```bash
# Navigate to project directory
cd /path/to/rhodesign_mcp

# Add MCP server to Claude Code
claude mcp add RhoDesign -- $(pwd)/env/bin/python $(pwd)/src/server.py

# Verify registration
claude mcp list
# Should show: RhoDesign: /path/to/env/bin/python /path/to/src/server.py - ✓ Connected
```

#### Remove Server (if needed)
```bash
claude mcp remove RhoDesign
```

### Usage Examples

Once registered, you can use RhoDesign tools directly in Claude Code conversations:

#### Tool Discovery
```
"What tools are available from RhoDesign? Give me a brief description of each."
```

#### Quick Analysis
```
"Use predict_rna_sequence_with_ss with pdb_file 'examples/data/2zh6_B.pdb' and ss_file 'examples/data/2zh6_B.npy'"
```

#### Background Job Processing
```
"Submit a background RNA sequence prediction using submit_rna_sequence_prediction_with_ss for examples/data/2zh6_B.pdb"

"Check the status of job abc123"

"Show me the logs for job abc123"

"Get results from completed job abc123"
```

#### Batch Processing
```
"Submit batch RNA prediction for multiple files: ['file1.pdb', 'file2.pdb', 'file3.pdb'] with prediction_type 'with_ss'"
```

#### File Management
```
"What example data is available? Use get_example_data"

"What configuration files are available? Use get_available_configs"

"Validate the structure file examples/data/2zh6_B.pdb using validate_rna_structure"
```

### Integration Test Results

**Status**: Auditor-verified scope only

| Component | Status | Notes |
|-----------|--------|-------|
| MCP Server | Confirmed | All 14 tools registered and discovered over stdio |
| Job Management | Confirmed | Submit, status, log, result, cancellation, and artifact checks passed |
| Error Handling | Confirmed | Protocol, dependency, timeout, and traversal-shaped errors were checked |
| Batch Processing | Confirmed | Real GPU batch jobs completed with descriptor-bound result JSON and per-record FASTAs |
| Client Integration | Confirmed | Claude Code and Gemini CLI completed real scientific tool calls; configs were restored byte-for-byte |
| Five-fold reproduction | Confirmed | 8,126/8,126 official structures passed; published recovery and perplexity reproduced |

Tests distinguish passed, failed, skipped, and dependency-blocked outcomes. A
historical "100% pass" claim was not reproducible and has been removed.
Current 2026-11-01 audit evidence is stored outside the tracked repository.

### Testing Your Installation

```bash
# Run integration tests
python tests/run_integration_tests.py --quick

# Test specific functionality
python tests/run_integration_tests.py --tool get_example_data
```

---

## Development

### Running Tests

```bash
# Activate environment
mamba activate ./env_py39

# Test scripts directly
python scripts/rna_structure_to_sequence_with_ss.py --help
python scripts/rna_structure_to_sequence_no_ss.py --help
python scripts/rna_batch_evaluation.py --help
```

### Starting Dev Server

```bash
# Run MCP server in dev mode
mamba activate ./env
fastmcp dev src/server.py
```

---

## Performance Notes

- **Single Structure**: about 6-8 seconds including model load on the tested T4
- **Batch Throughput**: about 0.32 seconds per structure after model load
- **CPU Comparison**: unavailable because the pinned implementation rejects CPU inference
- **Memory Requirements**: about 2.2 GiB process RSS and about 1.1 GiB GPU allocation
- **Batch Processing**: jobs are intentionally serialized on the single GPU
- **Sequence Recovery**: 52.8% mean on the separately downloaded 279-structure
  Zenodo test set at `temperature=1e-5`; results vary by benchmark subset

---

## License

MIT License - Based on the original RhoDesign repository

## Credits

Based on [RhoDesign](https://github.com/ml4bio/RhoDesign): Deep Learning for RNA Structure-to-Sequence Design

**Citation:**
```
@article{wong2024deep,
  title={Deep generative design of RNA aptamers using structural predictions},
  author={Wong, Felix and He, Dongchen and Krishnan, Aarti and others},
  journal={Nature Computational Science},
  year={2024},
  doi={10.1038/s43588-024-00720-6}
}
```
