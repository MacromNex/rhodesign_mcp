#!/usr/bin/env python3
"""
Script: rna_structure_to_sequence_with_ss.py
Description: RNA structure-to-sequence design with secondary structure constraints

Original Use Case: examples/use_case_1_structure_to_sequence_with_ss.py
Dependencies Removed: Hardcoded paths, complex argument parsing
Dependencies Maintained: RhoDesign model (repo dependency), biotite (structure parsing)

Usage:
    python scripts/rna_structure_to_sequence_with_ss.py --pdb FILE --ss FILE --output FILE

Example:
    python scripts/rna_structure_to_sequence_with_ss.py \
        --pdb examples/data/2zh6_B.pdb \
        --ss examples/data/2zh6_B.npy \
        --output results/output.fasta
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import sys
import os
import numpy as np
import torch
from pathlib import Path
from typing import Union, Optional, Dict, Any

# Local utilities
try:
    from lib.io import save_fasta, load_numpy, save_json
    from lib.utils import set_random_seeds, seq_recovery_rate, SimpleAlphabet
    from lib.structure import load_structure_and_coords, load_secondary_structure, validate_structure_data
    from lib.model_contract import build_model_args, default_checkpoint_path, load_checkpoint, resolve_cuda_device, run_model_sample, upstream_source_path
    from lib.config import build_effective_config
except ImportError:
    # Fallback for running directly
    sys.path.insert(0, str(Path(__file__).parent / "lib"))
    import lib.io as rna_io
    save_fasta, load_numpy, save_json = rna_io.save_fasta, rna_io.load_numpy, rna_io.save_json
    from utils import set_random_seeds, seq_recovery_rate, SimpleAlphabet
    from structure import load_structure_and_coords, load_secondary_structure, validate_structure_data
    from model_contract import build_model_args, default_checkpoint_path, load_checkpoint, resolve_cuda_device, run_model_sample, upstream_source_path
    from config import build_effective_config

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_checkpoint": default_checkpoint_path("ss_apexp_best.pth"),
    "device": 0,  # RhoDesign requires CUDA; 0+ selects the device
    "temperature": 1.0,
    "random_seed": 1,
    "max_sequence_length": 1000,
    "model_args": {}
}

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_structure_to_sequence_with_ss(
    pdb_file: Union[str, Path],
    ss_file: Union[str, Path],
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    metadata_output: Optional[Union[str, Path]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Generate RNA sequence from 3D structure with secondary structure constraints.

    Args:
        pdb_file: Path to PDB file containing 3D structure
        ss_file: Path to .npy file containing secondary structure contact map
        output_file: Path to save output FASTA file (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - predicted_sequence: Generated RNA sequence
            - original_sequence: Original sequence from PDB
            - recovery_rate: Sequence recovery rate (similarity to original)
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_structure_to_sequence_with_ss(
        ...     "examples/data/2zh6_B.pdb",
        ...     "examples/data/2zh6_B.npy",
        ...     "output/result.fasta"
        ... )
        >>> print(f"Recovery rate: {result['recovery_rate']:.3f}")
    """
    # Setup configuration
    pdb_file = Path(pdb_file)
    ss_file = Path(ss_file)
    config = build_effective_config(
        defaults=DEFAULT_CONFIG,
        file_config=config,
        explicit_overrides=kwargs,
    )

    # Set random seeds for reproducibility
    set_random_seeds(config["random_seed"])

    # Validate input files
    if not pdb_file.exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
    if not ss_file.exists():
        raise FileNotFoundError(f"Secondary structure file not found: {ss_file}")

    # Setup device
    device_id = int(config["device"])
    device = resolve_cuda_device(
        device_id,
        cuda_available=torch.cuda.is_available(),
        device_count=torch.cuda.device_count(),
    )
    print(f"Using GPU: {device}")

    try:
        # Import RhoDesign modules (lazy loading)
        repo_path = upstream_source_path(Path(__file__).parent.parent)
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        from RhoDesign import RhoDesignModel
        from alphabet import Alphabet

        print("RhoDesign: RNA Structure-to-Sequence Design with Secondary Structure")
        print("=" * 70)

        # Initialize model components
        model_args = build_model_args(config.get("model_args"))
        alphabet = Alphabet(['A', 'G', 'C', 'U', 'X'])

        # Load model
        print("Loading RhoDesign model...")
        model = RhoDesignModel(model_args, alphabet)
        model = model.cuda(device=device_id)

        # Load checkpoint
        checkpoint_path = Path(config["model_checkpoint"])
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}. "
                f"Please download the official archive from "
                f"https://doi.org/10.5281/zenodo.13892413"
            )

        load_checkpoint(model, checkpoint_path, device)
        model.eval()
        print(f"Model loaded from: {checkpoint_path}")

        # Load input data
        print("Loading input structure and secondary structure...")
        coords, original_seq = load_structure_and_coords(pdb_file)
        ss_contact_map = load_secondary_structure(ss_file)

        # Validate data
        if not validate_structure_data(coords, original_seq):
            raise ValueError("Invalid structure data")

        print(f"Structure loaded: {len(original_seq)} residues")
        print(f"Original sequence: {original_seq}")

        # Run inference
        print("Generating sequence...")
        with torch.no_grad():
            predicted_seq = run_model_sample(
                model,
                coords,
                device_id,
                ss_contact_map=ss_contact_map,
                temperature=config["temperature"],
            )

        # Calculate recovery rate
        recovery_rate = seq_recovery_rate(original_seq, predicted_seq)

        print(f"Predicted sequence: {predicted_seq}")
        print(f"Recovery rate: {recovery_rate:.3f}")

        # Prepare results
        result = {
            "predicted_sequence": predicted_seq,
            "original_sequence": original_seq,
            "recovery_rate": recovery_rate,
            "output_file": None,
            "metadata": {
                "pdb_file": str(pdb_file),
                "ss_file": str(ss_file),
                "config": config,
                "sequence_length": len(predicted_seq),
                "device": device
            }
        }

        # Save output if requested
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save FASTA
            header = f"RhoDesign_prediction_with_SS_recovery_{recovery_rate:.3f}"
            save_fasta(predicted_seq, header, output_path)

            result["output_file"] = str(output_path)
            metadata_path = (
                Path(metadata_output)
                if metadata_output is not None
                else output_path.with_suffix('.json')
            )
            save_json(result, metadata_path)

            print(f"Results saved to: {output_path}")

        return result

    except Exception as e:
        print(f"Error during execution: {e}")
        print("Make sure you're running in the env_py39 environment with RhoDesign dependencies installed.")
        raise


# ==============================================================================
# CLI Interface
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--pdb', '-p', required=True,
                      help='Path to PDB file containing 3D structure')
    parser.add_argument('--ss', '-s', required=True,
                      help='Path to .npy file containing secondary structure contact map')
    parser.add_argument('--output', '-o',
                      help='Path to save output FASTA file')
    parser.add_argument('--metadata-output',
                      help='Path to save result JSON metadata')
    parser.add_argument('--config', '-c',
                      help='Path to configuration JSON file')
    parser.add_argument('--device', type=int, default=None,
                      help='CUDA device ID (default: 0; CPU inference is unsupported)')
    parser.add_argument('--temperature', type=float, default=None,
                      help='Sampling temperature (default: 1.0)')
    parser.add_argument('--checkpoint', default=None,
                      help='Path to model checkpoint file')

    args = parser.parse_args()

    # Load config if provided
    config = None
    if args.config:
        from lib.io import load_json
        config = load_json(args.config)

    # Override with CLI arguments
    config_overrides = {
        key: value
        for key, value in {
            "device": args.device,
            "temperature": args.temperature,
            "model_checkpoint": args.checkpoint,
        }.items()
        if value is not None
    }

    # Run
    try:
        result = run_structure_to_sequence_with_ss(
            pdb_file=args.pdb,
            ss_file=args.ss,
            output_file=args.output,
            metadata_output=args.metadata_output,
            config=config,
            **config_overrides
        )

        print("\n✅ Success!")
        print(f"   Predicted sequence length: {len(result['predicted_sequence'])}")
        print(f"   Recovery rate: {result['recovery_rate']:.3f}")
        if result['output_file']:
            print(f"   Output saved to: {result['output_file']}")

        return 0

    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
