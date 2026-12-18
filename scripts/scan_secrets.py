# ==========================================================
# scan_secrets.py : stop a commit or ZIP that contains a key
# ----------------------------------------------------------
# Defines:
#   - scan(root)          : files and line numbers with a key-like string
#   - secret_files(root)  : secrets.toml or .env files on disk, which git skips but a ZIP keeps
# Before every push: python scripts/scan_secrets.py
# Before a ZIP:      python scripts/scan_secrets.py --zip
# ==========================================================
import re
import subprocess
import sys
from pathlib import Path

KEY = re.compile(r"sk-[A-Za-z0-9_\-]{20,}")
ROOT = Path(__file__).resolve().parent.parent


def tracked_files(root: Path) -> list[Path]:
    """Files git tracks or would add; falls back to every file outside .git."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                             cwd=root, capture_output=True, text=True, check=True).stdout
        return [root / p for p in out.splitlines()]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]


def scan(root: Path) -> list[str]:
    hits = []
    for path in tracked_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if KEY.search(line):
                hits.append(f"{path.relative_to(root)}:{n}")
    return hits


def secret_files(root: Path) -> list[str]:
    names = {"secrets.toml", ".env"}
    return [str(p.relative_to(root)) for p in root.rglob("*")
            if p.is_file() and p.name in names and ".git" not in p.parts]


if __name__ == "__main__":
    found = scan(ROOT)
    if "--zip" in sys.argv:
        found += [f"{name} (remove it before zipping)" for name in secret_files(ROOT)]
    sys.stdout.write("\n".join(found) + "\n" if found else "CLEAN\n")
    sys.exit(1 if found else 0)
