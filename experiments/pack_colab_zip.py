"""Build a Colab-ready RepDistiller.zip with POSIX forward-slash paths."""

import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "experiments/common/study.py",
    "experiments/common/checks.py",
    "train_nlp_crd.py",
    "crd/criterion.py",
    "crd/memory.py",
)
INCLUDE_PATHS = ("experiments", "crd", "train_nlp_crd.py")
SKIP_DIR_NAMES = {"__pycache__", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def build_zip(output_path: Path) -> int:
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for rel in INCLUDE_PATHS:
        target = ROOT / rel
        if not target.exists():
            raise FileNotFoundError(f"Missing required source path: {target}")
        if target.is_file():
            entries.append(target)
        else:
            for path in sorted(target.rglob("*")):
                if not path.is_file():
                    continue
                if any(part in SKIP_DIR_NAMES for part in path.parts):
                    continue
                if path.suffix in SKIP_SUFFIXES:
                    continue
                entries.append(path)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in entries:
            arcname = path.relative_to(ROOT).as_posix()
            archive.write(path, arcname)

    with zipfile.ZipFile(output_path, "r") as archive:
        names = set(archive.namelist())
        if any("\\" in name for name in names):
            raise RuntimeError("Archive contains backslash separators")
        missing = [req for req in REQUIRED_FILES if req not in names]
        if missing:
            raise RuntimeError(f"Archive missing required entries: {missing}")
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description="Package RepDistiller for Google Colab.")
    parser.add_argument(
        "-o", "--output", type=Path, default=ROOT / "RepDistiller.zip",
        help="Destination path for the ZIP archive (default: ./RepDistiller.zip)",
    )
    args = parser.parse_args()
    count = build_zip(args.output)
    print(f"Wrote {count} files to {args.output}")


if __name__ == "__main__":
    main()
