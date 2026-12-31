"""Stream the split graphs and compare their SHA-256 hashes with the manifest."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "model_artifacts" / "onnx"
PREFIXES = {"A.onnx": "A", "B.onnx": "B", "C.onnx": "C", "D.onnx": "model"}


def verify(folder=ROOT):
    manifest = {}
    for line in (folder / "ensemble-models.sha256").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        manifest[filename.strip()] = digest
    if set(manifest) != set(PREFIXES):
        raise ValueError("Manifest must contain exactly the four ensemble model files.")
    for filename, prefix in PREFIXES.items():
        parts = sorted(folder.glob(f"{prefix}.onnx.part-*"))
        if not parts:
            raise ValueError(f"No parts found for {filename}")
        expected = [f"{prefix}.onnx.part-{i:02d}" for i in range(len(parts))]
        if [p.name for p in parts] != expected:
            raise ValueError(f"Non-contiguous chunks for {filename}")
        digest = hashlib.sha256()
        for part in parts:
            with part.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
        if digest.hexdigest() != manifest[filename]:
            raise ValueError(f"Checksum mismatch: {filename}")
        print(f"OK {filename} ({len(parts)} parts)")


if __name__ == "__main__":
    try:
        verify()
    except (OSError, ValueError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        sys.exit(1)
