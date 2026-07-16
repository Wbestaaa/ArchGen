#!/usr/bin/env python3
"""Verify the Java runtime contract required by the pinned ENRE JAR."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

_VERSION = re.compile(r'version\s+"(?P<version>[0-9][^"\s]*)"')


def parse_java_major(output: str) -> int:
    match = _VERSION.search(output)
    if match is None:
        raise ValueError("unrecognized java -version output")
    components = match.group("version").split(".")
    if components[0] == "1" and len(components) > 1:
        return int(components[1])
    return int(components[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default=os.environ.get("ARCHGEN_JAVA_BIN", "java"))
    parser.add_argument("--jar", type=Path, required=True)
    args = parser.parse_args()

    jar = args.jar.resolve()
    if args.jar.is_symlink() or not jar.is_file():
        print("Java ENRE JAR must be a regular non-symlink file", file=sys.stderr)
        return 1
    try:
        version = subprocess.run(
            [args.java, "-XX:+PerfDisableSharedMem", "-version"],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Java runtime check failed: {type(error).__name__}", file=sys.stderr)
        return 1
    if version.returncode != 0:
        print(f"java -version failed with exit code {version.returncode}", file=sys.stderr)
        return 1
    try:
        major = parse_java_major(version.stdout)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1
    if major < 17:
        print(f"Java runtime 17 or newer is required; observed major version {major}", file=sys.stderr)
        return 1

    try:
        launch = subprocess.run(
            [args.java, "-XX:+PerfDisableSharedMem", "-jar", os.fspath(jar)],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Java ENRE launch check failed: {type(error).__name__}", file=sys.stderr)
        return 1
    # The locked ENRE 2.0.1 CLI deliberately returns 1 after loading its main
    # class with no project arguments.  Its stable diagnostic proves that the
    # JAR bytecode is executable without starting an analysis.
    if launch.returncode != 1 or "Not enough parameters!" not in launch.stdout:
        print("the pinned Java ENRE JAR could not load under this runtime", file=sys.stderr)
        return 1
    print(f"Java runtime contract is valid (major={major})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
