#!/usr/bin/env python3
"""Look for secrets and private files in a project's whole Git history before publishing it.
Usage: python3 scripts/check_before_push.py .
A clean result lowers the risk but is not a guarantee, so look through the files too."""
import re, subprocess, sys
from pathlib import Path

SECRETS = {
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "GitHub token": r"\b(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
    "API key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "AWS key": r"\bAKIA[0-9A-Z]{16}\b",
    "Google key": r"\bAIza[0-9A-Za-z_-]{35}",
    "password or key in code": r"(?i)\w*(api_?key|secret|password|token)\w*[\"']?\s*[:=]\s*[\"'][^\"'\s]{12,}[\"']",
}
PRIVATE = re.compile(r"(^|/)(\.env(?!\.example$)[^/]*|kaggle\.json|id_rsa|id_ed25519|[^/]*\.(pem|key|p12|docx?|pdf)|[^/]*\bcv\b[^/]*)$", re.I)


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, errors="replace")
    if r.returncode:
        sys.exit("git failed: " + r.stderr.strip())
    return r.stdout


def main(repo):
    if not (repo / ".git").exists():
        sys.exit(f"{repo} is not its own Git repository.")
    found = set()
    if git(repo, "status", "--porcelain"):
        found.add("There are uncommitted changes. Commit them first.")
    for name in git(repo, "log", "--all", "--name-only", "--format=").splitlines():
        if PRIVATE.search(name):
            found.add(f"Private-looking file in history: {name}")
    for name in git(repo, "ls-files").splitlines():
        path = repo / name
        if path.is_file() and path.stat().st_size > 50_000_000:
            found.add(f"Over 50 MB, too big for a normal GitHub push: {name}")
    current = "?"
    for line in git(repo, "log", "--all", "-p", "--no-color", "--format=").splitlines():
        if line.startswith("+++ "):
            current = line[4:].removeprefix("b/")
        elif line.startswith("+"):
            for label, pattern in SECRETS.items():
                if re.search(pattern, line):
                    found.add(f"Possible {label} in {current} (value hidden)")
    if found:
        print("STOP. Do not publish yet:", *sorted(found), sep="\n- ")
        sys.exit(1)
    print("No problems found. Files to publish:", *git(repo, "ls-files").splitlines(), sep="\n  ")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
