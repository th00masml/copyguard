"""What a benchmark run ran on: package versions and the exact model revisions.

The committed results files (results_*.json up to 2026-10-27) were written before this
existed, so their package versions and model revisions are not recorded anywhere. Run this
on the machine that produced them, before its HuggingFace cache is updated, and it recovers
the best evidence still available: the snapshot each model id currently resolves to in the
local cache, plus the installed package versions.

    python benchmarks/provenance.py                         # every model bench_extraction knows
    python benchmarks/provenance.py --models mlx-community/Qwen2.5-0.5B-Instruct-bf16

bench_extraction.py calls collect() itself and stores the result in each new results file.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from importlib import metadata

PACKAGES = ("mlx", "mlx-lm", "transformers", "torch", "tokenizers", "huggingface_hub",
            "numpy", "datasets", "llguidance")


def package_versions(names=PACKAGES) -> dict[str, str | None]:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def model_revision(model_id: str, revision: str | None = None, cache_dir: str | None = None) -> str | None:
    """Commit hash the id resolves to in the local HF cache, without touching the network.

    A local path, or a model that was never downloaded, gives None.
    """
    if os.path.isdir(model_id):
        return None
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(model_id, revision=revision, local_files_only=True, cache_dir=cache_dir)
    except Exception:
        return None
    parent, sha = os.path.split(os.path.normpath(path))
    return sha if os.path.basename(parent) == "snapshots" else None


def collect(models, revisions: dict | None = None) -> dict:
    revisions = revisions or {}
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "packages": package_versions(),
        "models": {m: model_revision(m, revisions.get(m)) for m in models},
    }


def main() -> int:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bench_extraction import FAMILIES

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+",
                    help="model ids (default: every model in bench_extraction.FAMILIES)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "PROVENANCE.json"))
    args = ap.parse_args()
    models = args.models or [m for ladder in FAMILIES.values() for m in ladder]
    prov = collect(models)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)
        f.write("\n")
    print(json.dumps(prov, indent=2))
    missing = [m for m, sha in prov["models"].items() if sha is None]
    if missing:
        print(f"\nnot in the local cache ({len(missing)}): revision unknown", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
