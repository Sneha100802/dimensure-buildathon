"""Check the Git worktree and reachable history without printing credentials."""

from io import BytesIO
import os
from pathlib import Path
import re
import subprocess

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[1]
PROVIDER_KEY = re.compile(rb"(?<![A-Za-z0-9_-])(?:AIza[A-Za-z0-9_-]{35}|sk-[A-Za-z0-9_-]{24,}|AKIA[0-9A-Z]{16})")
KEY_ASSIGNMENT = re.compile(
    rb"""(?im)^[ \t]*(?:export[ \t]+)?(?:GEMINI|GOOGLE|OPENAI)_API_KEY[ \t]*=[ \t]*"""
    rb"""(['"]?)[A-Za-z0-9._-]{12,}\1[ \t]*(?:\#[^\r\n]*)?\r?$"""
)


def git(*args: str, stdin: bytes | None = None) -> bytes:
    """Run a read-only Git query with its inputs in memory."""
    return subprocess.run(["git", *args], cwd=ROOT, input=stdin, capture_output=True, check=True).stdout


def test_git_files_and_reachable_history_contain_no_api_keys() -> None:
    configured = os.environ.get("GEMINI_API_KEY") or dotenv_values(ROOT / ".env", interpolate=False).get("GEMINI_API_KEY")
    configured_key = configured.strip().encode() if configured and len(configured.strip()) >= 20 else b""

    def check(label: str, content: bytes) -> None:
        if PROVIDER_KEY.search(content) or KEY_ASSIGNMENT.search(content) or (configured_key and configured_key in content):
            raise AssertionError(f"A credential-like token was detected in {label}. The value was omitted.")

    names = git("ls-files", "--cached", "--others", "--exclude-standard", "-z").split(b"\0")
    for filename in set(names) - {b""}:
        name = os.fsdecode(filename)
        path = ROOT / name
        if path.is_file():
            assert path.name != ".env" and (not path.name.startswith(".env.") or path.name == ".env.example")
            assert name.replace("\\", "/") != ".streamlit/secrets.toml"
            check(name, path.read_bytes())

    objects = {line.split(b" ", 1)[0] for line in git("rev-list", "--objects", "--all").splitlines()}
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if entry:
            mode, digest, _ = entry.split(b"\t", 1)[0].split()
            if mode != b"160000":
                objects.add(digest)
    if objects:
        history = BytesIO(git("cat-file", "--batch", stdin=b"\n".join(objects) + b"\n"))
        for _ in objects:
            digest, kind, size = history.readline().split()
            content = history.read(int(size))
            assert history.read(1) == b"\n"
            if kind in {b"blob", b"commit", b"tag"}:
                check(f"Git {kind.decode()} {digest.decode()}", content)
