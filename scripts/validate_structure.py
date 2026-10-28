#!/usr/bin/env python3
"""Validate an RNA PDB in the model environment and emit JSON."""

from __future__ import annotations

import argparse
import json
import sys

from lib.structure import load_structure_and_coords, validate_structure_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", required=True)
    args = parser.parse_args()
    try:
        coords, sequence = load_structure_and_coords(args.pdb)
        valid = validate_structure_data(coords, sequence)
        payload = {
            "valid": bool(valid),
            "sequence_length": len(sequence),
            "structure_shape": list(coords.shape) if coords is not None else None,
            "sequence": sequence[:50] + "..." if len(sequence) > 50 else sequence,
        }
        print(json.dumps(payload))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "valid": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
