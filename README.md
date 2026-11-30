# RhoDesign MCP

**RNA sequence design from 3D structure (inverse folding) via Docker**

An MCP (Model Context Protocol) server wrapping RhoDesign, a transformer-based inverse folding model that proposes RNA sequences likely to fold into a given 3D structure. Both RhoDesign checkpoints are baked into the image:
- Design RNA sequences from a PDB structure, with or without secondary-structure constraints
- Batch design and evaluation across multiple structures
- Validate RNA PDB files and extract their sequence and backbone coordinates
- Browse bundled example data and configuration files
- Background job submission and tracking

> **Current status:** the structure validation and data/config browsing tools work. The sequence design tools currently fail inside this server (see [Troubleshooting](#troubleshooting)).

## Quick Start with Docker

### Approach 1: Pull Pre-built Image from GitHub
```bash
docker pull ghcr.io/macromnex/rhodesign_mcp:latest
claude mcp add rhodesign -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` ghcr.io/macromnex/rhodesign_mcp:latest
```

### Approach 2: Build Docker Image Locally
```bash
git clone https://github.com/MacromNex/rhodesign_mcp.git
cd rhodesign_mcp
docker build -t rhodesign_mcp:latest .
claude mcp add rhodesign -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` rhodesign_mcp:latest
```

**Note:** Run from your project directory; `` `pwd` `` is mounted so the server can read your inputs and write outputs.
Use absolute paths under that directory for input and output files.
The image bakes both RhoDesign checkpoints (`checkpoint/ss_apexp_best.pth`, `checkpoint/no_ss_apexp_best.pth`). Tools default to `device=-1` (CPU); pass `device=0` to use the GPU.

**Requirements:**
- Docker (NVIDIA runtime only needed if you want GPU acceleration)
- Claude Code installed

**About the Docker Flags:**
- `-i` — Interactive mode for Claude Code
- `--rm` — Automatically remove container after exit
- `` --user `id -u`:`id -g` `` — Runs the container as your current user, so output files are owned by you (not root)
- `--gpus all` — Grants access to all available GPUs
- `--ipc=host` — Uses host IPC namespace for better performance
- `-v` — Mounts your project directory so the container can access your data

---

## Verify Installation

After adding the MCP server, you can verify it's working:

```bash
# List registered MCP servers
claude mcp list

# You should see 'rhodesign' in the output
```

In Claude Code, you can now use all 14 RhoDesign tools:
- `predict_rna_sequence_with_ss` — Generate an RNA sequence from a 3D structure with secondary-structure constraints
- `predict_rna_sequence_no_ss` — Generate an RNA sequence from a 3D structure only
- `validate_rna_structure` — Validate RNA structure file format and content
- `get_example_data` — List available example datasets for testing
- `get_available_configs` — List available configuration files
- `submit_rna_sequence_prediction_with_ss` — Submit sequence generation with secondary structure as a background job
- `submit_rna_sequence_prediction_no_ss` — Submit sequence generation without secondary structure as a background job
- `submit_rna_batch_evaluation` — Submit batch RNA sequence evaluation as a background job
- `submit_batch_rna_prediction` — Submit batch sequence prediction for multiple structures
- `get_job_status` — Get the status of a submitted job
- `get_job_result` — Get the results of a completed job
- `get_job_log` — Get log output from a running or completed job
- `cancel_job` — Cancel a running job
- `list_jobs` — List all submitted jobs

---

## Next Steps

- **Detailed documentation**: See [detail.md](detail.md) for comprehensive guides on:
  - Local conda environment setup (alternative to Docker)
  - Standalone scripts for design with/without secondary structure and batch evaluation
  - Full tool reference and example prompts
  - Demo data and configuration files
  - Performance notes and development

---

## Usage Examples

Once registered, you can use the RhoDesign tools directly in Claude Code. Here are some common workflows:

### Example 1: Validate an RNA Structure

```
I have an RNA structure at /path/to/rna.pdb. Use validate_rna_structure to check that it parses as RNA and report its sequence, length, and coordinate shape.
```

### Example 2: Explore the Bundled Example Data

```
Use get_example_data to list the example files bundled with the server, then run validate_rna_structure on the example PDB and show me its sequence.
```

### Example 3: Check Available Configurations

```
Use get_available_configs to show which configuration files are available, with their descriptions and model types.
```

---

## Troubleshooting

**Docker not found?**
```bash
docker --version  # Install Docker if missing
```

**GPU not accessible?**
- Ensure NVIDIA Docker runtime is installed
- Check with `docker run --gpus all ubuntu nvidia-smi`
- Tools default to CPU (`device=-1`); GPU is optional

**Claude Code not found?**
```bash
# Install Claude Code
npm install -g @anthropic-ai/claude-code
```

**Sequence design tools fail with `'ModelArgs' object has no attribute 'decoder_embed_dim'`?**
- Known limitation: the MCP's wrapper scripts build an incomplete model configuration, so every model tool fails: `predict_rna_sequence_with_ss`, `predict_rna_sequence_no_ss`, and all `submit_*` jobs. The model and checkpoints in the image are fine (upstream RhoDesign inference reproduces ~0.94 recovery on the bundled 2zh6_B example); only this server's wrappers are broken.

**Background job shows "completed" but the result is an error?**
- The scripts catch the error above and exit normally, so `get_job_status` reports `completed`. Check `get_job_result` or `get_job_log` for the actual error.

---

## License

Based on [RhoDesign](https://github.com/ml4bio/RhoDesign) — MIT
