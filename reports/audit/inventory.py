"""Inventory a tracked Git tree without importing project modules or altering the checkout."""

import argparse
import ast
import collections
import hashlib
import importlib.util
import io
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import struct
import subprocess
import tarfile
import tempfile
import tomllib
import zlib
from html.parser import HTMLParser


BASELINE = "95cc11cef8a041f4264f504c3d0f81fe663bea04"
OUTPUT = Path(__file__).with_name("inventory.jsonl")


class Template(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = collections.Counter()
        self.external_assets = set()

    def handle_starttag(self, tag, attrs):
        self.tags[tag] += 1
        for key, value in attrs:
            if key in {"src", "href"} and value and value.startswith("http"):
                self.external_assets.add(value)


def module_name(path):
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def python_facts(path, data, modules, roots):
    tree = ast.parse(data, path)
    compile(tree, path, "exec")
    mod = module_name(path)
    package = mod if path.endswith("/__init__.py") else mod.rpartition(".")[0]
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = "." * node.level + (node.module or "")
            absolute = importlib.util.resolve_name(target, package)
            imports.add(absolute)
            imports.update(f"{absolute}.{a.name}" for a in node.names
                           if f"{absolute}.{a.name}" in modules)
    local = sorted(name for name in imports if name.partition(".")[0] in roots)
    return {
        "check": "AST + compile + static imports",
        "symbols": {n.name: n.lineno for n in tree.body
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))},
        "local_imports": local,
        "absent_local_modules": [name for name in local if name not in modules],
        "other_import_roots": sorted({name.partition(".")[0] for name in imports
                                      if name.partition(".")[0] not in roots}),
    }


def png_facts(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("PNG signature mismatch")
    offset = 8
    compressed = bytearray()
    width = height = None
    while offset < len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        kind = data[offset + 4:offset + 8]
        payload = data[offset + 8:offset + 8 + length]
        crc = struct.unpack_from(">I", data, offset + 8 + length)[0]
        if zlib.crc32(kind + payload) != crc:
            raise ValueError("PNG CRC mismatch")
        if kind == b"IHDR":
            width, height = struct.unpack_from(">II", payload)
        elif kind == b"IDAT":
            compressed.extend(payload)
        offset += 12 + length
        if kind == b"IEND":
            break
    if kind != b"IEND" or offset != len(data) or not zlib.decompress(compressed):
        raise ValueError("Incomplete PNG")
    return {"check": "signature, dimensions, chunk CRCs, raster decompression",
            "dimensions": [width, height]}


def db_facts(data):
    with tempfile.TemporaryDirectory() as directory:
        image = Path(directory) / "archive.db"
        image.write_bytes(data)
        conn = sqlite3.connect(image.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            tables = [t for (t,) in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
            counts = {}
            for table in tables:
                quoted = '"' + table.replace('"', '""') + '"'
                counts[table] = conn.execute("SELECT count(*) FROM " + quoted).fetchone()[0]
            return {
                "check": "SQLite immutable snapshot, integrity, counts and experiment groups",
                "integrity_check": conn.execute("PRAGMA integrity_check").fetchone()[0],
                "foreign_key_errors": len(conn.execute("PRAGMA foreign_key_check").fetchall()),
                "rows": counts,
                "groups_model_phase_runs": conn.execute(
                    "SELECT model_name, phase, count(*) FROM experiments "
                    "GROUP BY model_name, phase ORDER BY model_name, phase").fetchall(),
                "metric_names": [v for (v,) in conn.execute(
                    "SELECT DISTINCT metric_name FROM metrics ORDER BY metric_name")],
            }
        finally:
            conn.close()


def inspect(path, data, modules, roots):
    ext = PurePosixPath(path).suffix
    if ext == ".png":
        return png_facts(data)
    if ext == ".db":
        return db_facts(data)
    source = data.decode("utf-8-sig")
    result = {"lines": len(source.splitlines())}
    if ext == ".py":
        result.update(python_facts(path, data, modules, roots))
    elif ext == ".md":
        result.update(check="Markdown heading and link inventory",
                      headings=re.findall(r"^#{1,3} (.+)$", source, re.M),
                      links=re.findall(r"\]\(([^()]+)\)", source))
    elif ext == ".html":
        page = Template()
        page.feed(source)
        page.close()
        result.update(check="HTML parser and external asset references",
                      tags=dict(sorted(page.tags.items())), external_assets=sorted(page.external_assets))
    elif ext == ".toml":
        metadata = tomllib.loads(source)["project"]
        result.update(check="TOML parse and distribution metadata",
                      dependencies=metadata.get("dependencies", []),
                      extras=metadata.get("optional-dependencies", {}), scripts=metadata.get("scripts", {}))
    else:
        result["check"] = "UTF-8 text and non-comment records"
        result["records"] = [line for line in source.splitlines() if line and not line.startswith("#")]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default=BASELINE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    commit = subprocess.check_output(["git", "rev-parse", "--verify", args.commit + "^{commit}"],
                                     cwd=root, text=True).strip()
    raw = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=root)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        files = sorted((m for m in archive if m.isfile()), key=lambda m: m.name)
        modules = {module_name(m.name) for m in files if m.name.endswith(".py")}
        roots = {name.partition(".")[0] for name in modules}
        with args.out.open("w", encoding="utf-8", newline="\n") as output:
            for member in files:
                data = archive.extractfile(member).read()
                row = {"commit": commit, "path": member.name, "bytes": len(data),
                       "sha256": hashlib.sha256(data).hexdigest()}
                row.update(inspect(member.name, data, modules, roots))
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Inspected {len(files)} files at {commit}, including {len(modules)} Python modules")


if __name__ == "__main__":
    main()
