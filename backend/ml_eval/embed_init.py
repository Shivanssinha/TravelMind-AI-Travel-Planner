"""Builds the semantic-embedding index once, so semantic scores are real."""
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from rag import embedder

with open(BACKEND / "data" / "destinations.json", encoding="utf-8") as f:
    _data = json.load(f)

if isinstance(_data, list):
    _destinations = _data
elif isinstance(_data, dict) and "destinations" in _data:
    _destinations = _data["destinations"]
else:
    _destinations = list(_data.values())

embedder.build_index(_destinations)
print("[embed_init] semantic index built for", len(_destinations), "destinations")