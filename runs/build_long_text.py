#!/usr/bin/env python3
"""Build runs/long_text.txt (~32K Inkling tokens) from repo-local material only:
Ollama's docs/ markdown first, then Go sources, each with a file header.

Python stdlib only. Run from the repository root:

    python3 -I runs/build_long_text.py [--chars 100000] [--out runs/long_text.txt]

Mixed docs and code tokenize at about 3 characters per token with Inkling's
tokenizer (runs/eval_text.txt: 4,525 chars, 1,528 tokens), so 100,000 chars
are roughly 32K tokens. inkling-kld prints the exact token count.
"""
import argparse
import os
import sys

DOC_EXT = (".md", ".mdx")
GO_FILES = [
    "mlxrunner/cache/cache.go",
    "mlxrunner/cache/kvcache.go",
    "mlxrunner/cache/memory.go",
    "mlxrunner/cache/rotating.go",
    "mlxrunner/cache/recurrent.go",
    "mlxrunner/prefix_cache.go",
    "mlxrunner/speculate.go",
    "mlxrunner/pipeline.go",
    "mlxrunner/model/inkling2/attention.go",
    "mlxrunner/model/inkling2/model.go",
    "mlxrunner/model/inkling2/config.go",
    "mlxrunner/model/inkling2/experts.go",
]


def doc_files(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(os.path.join(root, "docs")):
        dirnames.sort()
        for name in sorted(filenames):
            if name.endswith(DOC_EXT):
                out.append(os.path.relpath(os.path.join(dirpath, name), root))
    # Top-level pages first, then the sub-directories.
    out.sort(key=lambda p: (p.count(os.sep), p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--chars", type=int, default=100_000, help="target size in characters")
    ap.add_argument("--code-share", type=float, default=0.3, help="share of the target taken by Go source")
    ap.add_argument("--out", default="runs/long_text.txt")
    a = ap.parse_args()

    parts, size = [], 0
    budgets = [("doc", doc_files(a.root), int(a.chars * (1 - a.code_share))), ("go", GO_FILES, a.chars)]
    for kind, files, limit in budgets:
        for rel in files:
            if size >= limit:
                break
            with open(os.path.join(a.root, rel), encoding="utf-8", errors="replace") as f:
                text = f.read().replace("\r\n", "\n").strip("\n")
            # inkling-kld splits documents at a line holding only %%%.
            text = "\n".join(l for l in text.split("\n") if l.strip() != "%%%")
            room = limit - size
            if len(text) > room:
                cut = text.rfind("\n\n", 0, room)
                text = text[: cut if cut > room // 2 else room]
            chunk = f"===== FILE: {rel} =====\n\n{text}\n\n"
            parts.append(chunk)
            size += len(chunk)
    data = "".join(parts)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(data)
    print(f"wrote {a.out}: {len(data)} chars, {len(parts)} files (~{len(data) // 3} tokens at 3 chars/token)", file=sys.stderr)


if __name__ == "__main__":
    main()
