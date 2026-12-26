"""Sequence ingestion and optional local protein-language-model embeddings."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = set("ACFILMVWY")


def parse_fasta(text):
    records = []
    name = None
    parts = []
    for line_number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(parts)))
            name = line[1:].strip()
            if not name:
                raise ValueError(f"empty FASTA identifier on line {line_number}")
            parts = []
        else:
            if name is None:
                if records or parts:
                    raise ValueError("sequence data before a FASTA identifier")
                name = "sequence"
            if not line.isascii() or not line.isalpha():
                raise ValueError(f"invalid sequence characters on line {line_number}")
            parts.append(line.upper())
    if name is not None:
        records.append((name, "".join(parts)))
    if not records:
        raise ValueError("no sequence found")
    return [(name, validate_sequence(sequence)) for name, sequence in records]


def validate_sequence(sequence):
    sequence = sequence.strip().upper()
    if not sequence or not set(sequence) <= RESIDUES:
        invalid = sorted(set(sequence) - RESIDUES)
        raise ValueError(f"sequence must use canonical amino acids only; invalid: {invalid}")
    return sequence


def load_sequence(value):
    records = read_records(value)
    if len(records) != 1:
        raise ValueError("simulation inputs require exactly one sequence")
    return records[0][1]


def read_records(value):
    if value.startswith(">") or "\n" in value:
        return parse_fasta(value)
    path = Path(value)
    if path.suffix.lower() in {".fasta", ".fa", ".faa", ".fas", ".fna", ".ffn"} or "/" in value:
        if not path.is_file():
            raise ValueError(f"sequence file not found: {value}; provide a FASTA file or an inline amino-acid sequence")
        return parse_fasta(path.read_text(encoding="utf-8"))
    if len(value) < 255 and path.is_file():
        return parse_fasta(path.read_text(encoding="utf-8"))
    return [("sequence", validate_sequence(value))]


def net_charge(sequence, ph=7.4):
    if not math.isfinite(ph) or not 0 <= ph <= 14:
        raise ValueError("pH must be finite and between 0 and 14")
    sequence = validate_sequence(sequence)
    acidic = {"D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1}
    basic = {"H": 6.0, "K": 10.5, "R": 12.5}
    charge = 1 / (1 + 10 ** (ph - 8.0)) - 1 / (1 + 10 ** (3.5 - ph))
    for residue in sequence:
        if residue in acidic:
            charge -= 1 / (1 + 10 ** (acidic[residue] - ph))
        if residue in basic:
            charge += 1 / (1 + 10 ** (ph - basic[residue]))
    return charge


def features(records, ph=7.4):
    return [{"id": name, "sequence": sequence, "length": len(sequence),
             "net_charge_estimate": net_charge(sequence, ph),
             "hydrophobic_fraction": sum(residue in HYDROPHOBIC for residue in sequence) / len(sequence)}
            for name, sequence in records]


def embeddings(records, model_name="facebook/esm2_t6_8M_UR50D", device="cpu"):
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as error:
        raise ValueError("protein-LM support requires: python -m pip install -e '.[protein-lm]'") from error
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=False).to(device)
    model.eval()
    limit = 1024
    for value in (getattr(tokenizer, "model_max_length", None),
                  getattr(model.config, "max_position_embeddings", None)):
        if isinstance(value, int) and 2 < value < limit:
            limit = value
    output = {}
    with torch.inference_mode():
        for index, (name, sequence) in enumerate(records):
            if len(sequence) > limit - 2:
                raise ValueError(f"{name}: sequence length {len(sequence)} exceeds model limit {limit - 2}")
            encoded = tokenizer(sequence, return_tensors="pt", add_special_tokens=True)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            hidden = model.base_model(**encoded).last_hidden_state[0, 1:-1].detach().cpu().numpy()
            if len(hidden) != len(sequence):
                raise ValueError(f"{name}: model output length does not match sequence length")
            output[f"residue_{index}"] = hidden
            output[f"pooled_{index}"] = hidden.mean(axis=0)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect sequences and optionally compute local ESM2 embeddings.")
    parser.add_argument("input", help="FASTA file or inline canonical amino-acid sequence")
    parser.add_argument("--ph", type=float, default=7.4, help="pH for approximate charge (default: 7.4)")
    parser.add_argument("--embeddings", action="store_true", help="run a local protein LM (downloads public model weights)")
    parser.add_argument("--model", default="facebook/esm2_t6_8M_UR50D", help="ESM2-compatible Hugging Face model")
    parser.add_argument("--device", default="cpu", help="PyTorch device (default: cpu)")
    parser.add_argument("--output", help="output NPZ path for residue and pooled embeddings")
    args = parser.parse_args(argv)
    try:
        records = read_records(args.input)
        result = {"records": features(records, args.ph), "ph": args.ph, "embeddings": args.embeddings,
                  "model": args.model if args.embeddings else None}
        if args.embeddings:
            if not args.output:
                raise ValueError("--embeddings requires --output")
            values = embeddings(records, args.model, args.device)
            with open(args.output, "wb") as handle:
                np.savez_compressed(handle, ids=np.array([name for name, _ in records]),
                                    sequences=np.array([sequence for _, sequence in records]), model=args.model, **values)
        elif args.output:
            raise ValueError("--output requires --embeddings")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
