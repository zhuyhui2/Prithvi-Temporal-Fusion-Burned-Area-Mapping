#!/usr/bin/env python3
"""Generate a complete SHA-256 manifest for a release directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path


CHUNK_SIZE = 16 * 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", default="MANIFEST_SHA256.csv")
    args = parser.parse_args()

    root = args.root.resolve()
    output = root / args.output
    partial = output.with_suffix(output.suffix + ".partial")
    inventory_path = root / "PACKAGE_INVENTORY.csv"
    excluded = {output.resolve(), partial.resolve(), inventory_path.resolve()}
    inventory_files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.resolve() not in excluded
    )
    with inventory_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["relative_path", "bytes"])
        writer.writeheader()
        for path in inventory_files:
            writer.writerow(
                {
                    "relative_path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                }
            )

    excluded = {output.resolve(), partial.resolve()}
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.resolve() not in excluded
    )

    partial.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with partial.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["relative_path", "bytes", "sha256"]
        )
        writer.writeheader()
        for index, path in enumerate(files, start=1):
            relative = path.relative_to(root).as_posix()
            before = path.stat()
            # Always hash file contents. Path and size alone cannot identify a file:
            # generated metadata can change while retaining exactly the same size.
            digest = sha256(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (
                after.st_size,
                after.st_mtime_ns,
            ):
                raise RuntimeError(f"File changed while hashing: {relative}")
            writer.writerow(
                {"relative_path": relative, "bytes": before.st_size, "sha256": digest}
            )
            stream.flush()
            total_bytes += before.st_size
            if index % 100 == 0 or index == len(files):
                print(
                    f"hashed={index}/{len(files)} "
                    f"logical_gib={total_bytes / 1024**3:.2f}"
                )

    os.replace(partial, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
