#!/usr/bin/env python3
"""Serial batch adapter for the RhoDesign MCP submit_batch_rna_prediction tool."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from lib.io import save_json
from lib.config import build_effective_config
from lib.model_contract import resolve_cuda_device
from rna_structure_to_sequence_no_ss import (
    DEFAULT_CONFIG as NO_SS_DEFAULTS,
    run_structure_to_sequence_no_ss,
)
from rna_structure_to_sequence_with_ss import (
    DEFAULT_CONFIG as WITH_SS_DEFAULTS,
    run_structure_to_sequence_with_ss,
)


def _parse_list(value: str) -> list[Path]:
    if not value:
        return []
    return [Path(item) for item in value.split(",") if item]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb-list", required=True)
    parser.add_argument("--ss-list")
    parser.add_argument("--prediction-type", choices=["with_ss", "no_ss"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--record-output",
        action="append",
        default=[],
        help="Explicit FASTA output path; repeat once per PDB file",
    )
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    args = parser.parse_args()

    pdb_files = _parse_list(args.pdb_list)
    ss_files = _parse_list(args.ss_list or "")
    if not pdb_files:
        print("No PDB files supplied", file=sys.stderr)
        return 2
    if args.prediction_type == "with_ss" and len(pdb_files) != len(ss_files):
        print("PDB and secondary-structure counts differ", file=sys.stderr)
        return 2
    missing = [str(path) for path in pdb_files if not path.is_file()]
    missing += [str(path) for path in ss_files if not path.is_file()]
    if missing:
        print(f"Missing inputs: {missing}", file=sys.stderr)
        return 2
    if args.record_output and len(args.record_output) != len(pdb_files):
        print("PDB and record-output counts differ", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record_outputs = (
        [Path(path) for path in args.record_output]
        if args.record_output
        else [
            output_dir / f"{index:04d}_{path.stem}.fasta"
            for index, path in enumerate(pdb_files)
        ]
    )
    defaults = WITH_SS_DEFAULTS if args.prediction_type == "with_ss" else NO_SS_DEFAULTS
    config = build_effective_config(
        defaults=defaults,
        explicit_overrides={
            "device": args.device,
            "temperature": args.temperature,
        },
    )
    result = {
        "prediction_type": args.prediction_type,
        "records": [],
        "statistics": {},
        "metadata": {
            "device": resolve_cuda_device(
                args.device,
                cuda_available=__import__("torch").cuda.is_available(),
                device_count=__import__("torch").cuda.device_count(),
            ),
            "output_dir": str(output_dir),
        },
    }
    started = time.time()
    for index, pdb_file in enumerate(pdb_files):
        fasta_path = record_outputs[index]
        fasta_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if args.prediction_type == "with_ss":
                item = run_structure_to_sequence_with_ss(
                    pdb_file=pdb_file,
                    ss_file=ss_files[index],
                    output_file=fasta_path,
                    config=config,
                    metadata_output=os.devnull,
                )
            else:
                item = run_structure_to_sequence_no_ss(
                    pdb_file=pdb_file,
                    output_file=fasta_path,
                    config=config,
                    metadata_output=os.devnull,
                )
            result["records"].append(
                {
                    "pdb_file": str(pdb_file),
                    "success": True,
                    "predicted_sequence": item["predicted_sequence"],
                    "recovery_rate": item["recovery_rate"],
                    "output_file": str(fasta_path),
                }
            )
        except Exception as exc:
            result["records"].append(
                {"pdb_file": str(pdb_file), "success": False, "error": str(exc)}
            )
    successful = sum(1 for record in result["records"] if record["success"])
    result["statistics"] = {
        "total_files": len(result["records"]),
        "successful_files": successful,
        "failed_files": len(result["records"]) - successful,
        "elapsed_seconds": time.time() - started,
    }
    save_json(result, args.output)
    if successful != len(result["records"]):
        print("One or more batch records failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
