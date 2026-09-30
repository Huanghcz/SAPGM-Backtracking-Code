"""Check allowlisted release sources and wheel/source-archive contents."""

from __future__ import annotations

import argparse
import io
from pathlib import Path, PurePosixPath
import re
import tarfile
import tokenize
import zipfile

TOP_FILES = {
    "README.md",
    "README.zh-CN.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "MANIFEST.in",
    ".gitignore",
    ".gitattributes",
    "requirements-tested.txt",
}
TOP_DIRS = {"src", "tests", "examples", "docs", "tools", ".github"}
EXCLUDED = {
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
    "runs",
    "results",
    "outputs",
    "data",
}
SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".txt", ".in"}
PATTERNS = [
    ("absolute Windows path", re.compile(r"(?i)(?<![A-Za-z0-9])[a-z]:[\\/][A-Za-z\u4e00-\u9fff]")),
    ("absolute user path", re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+/")),
    ("private key", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----")),
    ("GitHub credential", re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}")),
    ("access token", re.compile(r"AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9]{32,}")),
    ("email address", re.compile(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
]


def check_text(name, data, errors):
    try:
        value = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        errors.append(f"{name}: unexpected non-text content")
        return
    for label, pattern in PATTERNS:
        searched = value
        if label == "email address" and name.endswith(".py"):
            searched = "\n".join(
                t.string
                for t in tokenize.generate_tokens(io.StringIO(value).readline)
                if t.type in (tokenize.STRING, tokenize.COMMENT)
            )
        if pattern.search(searched):
            errors.append(f"{name}: {label}")


def release_files(root):
    for p in sorted(root.rglob("*")):
        parts = p.relative_to(root).parts
        if not p.is_file() or any(v in EXCLUDED or v.endswith(".egg-info") for v in parts):
            continue
        yield p


def scan(root):
    errors, count = [], 0
    for p in release_files(root):
        relative = p.relative_to(root)
        if relative.parts[0] not in TOP_FILES | TOP_DIRS:
            errors.append(f"{relative}: unexpected release path")
        if p.name not in TOP_FILES and p.suffix not in SUFFIXES:
            errors.append(f"{relative}: unexpected release extension")
        check_text(str(relative), p.read_bytes(), errors)
        count += 1
    return count, errors


def scan_archives(folder):
    errors, count = [], 0
    archives = sorted(folder.glob("*.whl")) + sorted(folder.glob("*.tar.gz"))
    if not archives:
        return 0, ["No wheel or source archive found"]
    for archive in archives:
        if archive.suffix == ".whl":
            with zipfile.ZipFile(archive) as z:
                entries = [(n, z.read(n)) for n in z.namelist() if not n.endswith("/")]
        else:
            with tarfile.open(archive) as t:
                entries = [(m.name, t.extractfile(m).read()) for m in t.getmembers() if m.isfile()]
        for name, data in entries:
            path = PurePosixPath(name)
            if ".." in path.parts or path.is_absolute():
                errors.append(f"{archive.name}:{name}: unsafe archive path")
            if any(p in EXCLUDED or p in {".env", ".codex", ".agents"} for p in path.parts):
                errors.append(f"{archive.name}:{name}: excluded path")
            allowed_metadata = path.name in {
                "LICENSE",
                "METADATA",
                "WHEEL",
                "RECORD",
                "PKG-INFO",
                "SOURCES.txt",
                "dependency_links.txt",
                "entry_points.txt",
                "requires.txt",
                "top_level.txt",
                "setup.cfg",
            }
            if path.name not in TOP_FILES and path.suffix not in SUFFIXES and not allowed_metadata:
                errors.append(f"{archive.name}:{name}: unexpected archive extension")
            check_text(f"{archive.name}:{name}", data, errors)
            count += 1
    return count, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    count, errors = (
        scan_archives(args.archives) if args.archives else scan(Path(__file__).resolve().parents[1])
    )
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Release scan passed: {count} text files checked.")


if __name__ == "__main__":
    main()
