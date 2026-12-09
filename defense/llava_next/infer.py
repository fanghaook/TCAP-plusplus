#!/usr/bin/env python3
"""Run screening and evaluation for this model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tcappp.swift_vqa import main


if __name__ == "__main__":
    main("llama3_llava_next_hf", "pretrained/llama3-llava-next-8b-hf")
