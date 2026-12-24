"""Record or verify exact sources used for validation."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    paths = sorted([root / "CMakeLists.txt", *root.joinpath("src").rglob("*"),
                    *root.joinpath("tests").glob("*.py")])
    sources = {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in paths if p.is_file()}
    manifest = root / "SOURCE_MANIFEST.json"
    result = {"baseline_commit": "e3761dc4d7ab77c9e2f860b07133d0c1bd8d7756",
              "baseline_directory": "paco-mixed-only", "sha256": sources}
    if args.check:
        assert json.loads(manifest.read_text()) == result, "source manifest mismatch"
        print(f"PASS {len(sources)} source hashes")
    else:
        manifest.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Wrote {len(sources)} source hashes")


if __name__ == "__main__":
    main()
