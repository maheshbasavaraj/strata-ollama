#!/usr/bin/env python3
"""List and extract GGUF model files that Ollama already stores on this machine.

Ollama stores every model as content-addressed blobs under OLLAMA_MODELS (default
`~/.ollama/models`). The weights blob is a plain GGUF file; the manifest is a small JSON
that names the blob. Strata reads GGUF, so nothing has to be re-encoded: the only things
missing are (1) the blob has no `.gguf` name, and (2) nothing tells the user which blob is
the weights, which is the projector (vision) and which are template/license/params text.

This tool does exactly that: resolve the manifest, pick the layers, and expose the weights
blob under a `name-tag-quant.gguf` name - hardlinked when possible, so no bytes are copied.

Usage:
    python ollama_to_strata.py --list
    python ollama_to_strata.py deepseek-r1:32b --out F:/strata-models
    python ollama_to_strata.py --all --out F:/strata-models --plan
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

# --- Ollama store ------------------------------------------------------------------------

DEFAULT_STORE = "~/.ollama/models"
LAYER_KINDS = {
    "application/vnd.ollama.image.model": "weights",
    "application/vnd.ollama.image.projector": "projector",
    "application/vnd.ollama.image.adapter": "adapter",
    "application/vnd.ollama.image.template": "template",
    "application/vnd.ollama.image.params": "params",
    "application/vnd.ollama.image.license": "license",
    "application/vnd.ollama.image.system": "system",
}


def ollama_store(explicit: str | None = None) -> Path:
    """Where Ollama keeps blobs: the flag, then OLLAMA_MODELS, then the default folder."""
    candidates = [explicit, os.environ.get("OLLAMA_MODELS"), _windows_env("OLLAMA_MODELS"), DEFAULT_STORE]
    for cand in candidates:
        if not cand:
            continue
        path = Path(cand).expanduser()
        if (path / "blobs").is_dir():
            return path
    raise SystemExit("No Ollama model store found (set OLLAMA_MODELS or pass --store PATH)")


def _windows_env(name: str) -> str | None:
    """A user or machine environment variable on Windows. The desktop app sets OLLAMA_MODELS there, and a
    shell started before that change never sees it, so the registry is read as well."""
    if os.name != "nt":
        return None
    try:
        import winreg                                       # noqa: PLC0415 - Windows only
    except ImportError:
        return None
    for hive, key in ((winreg.HKEY_CURRENT_USER, r"Environment"),
                      (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
        try:
            with winreg.OpenKey(hive, key) as handle:
                value, _ = winreg.QueryValueEx(handle, name)
                if value:
                    return str(value)
        except OSError:
            continue
    return None


def blob_path(store: Path, digest: str) -> Path:
    """`sha256:<hex>` -> the blob file Ollama keeps for it."""
    algo, _, hexdigest = digest.partition(":")
    return store / "blobs" / f"{algo}-{hexdigest}"


def read_manifests(store: Path) -> list[dict]:
    """Every stored manifest, newest first. Ollama keeps them under manifests/<registry>/<namespace>/<name>/<tag>;
    newer releases also have a manifests-v2 tree, so this walks both and keeps whatever parses."""
    found: list[dict] = []
    for root_name in ("manifests", "manifests-v2"):
        root = store / root_name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            layers = doc.get("layers") if isinstance(doc, dict) else None
            if not isinstance(layers, list):
                continue
            rel = path.relative_to(root).parts
            # manifests-v2 may add segments; the last three are always <namespace>/<name>/<tag>
            name, tag = (rel[-2], rel[-1]) if len(rel) >= 2 else (path.stem, "latest")
            found.append({
                "path": path,
                "name": name,
                "tag": tag,
                "model": f"{name}:{tag}",
                "layers": layers,
                "mtime": path.stat().st_mtime,
            })
    found.sort(key=lambda m: m["mtime"], reverse=True)
    return found


def layers_of(manifest: dict) -> dict[str, list[dict]]:
    """The manifest's layers, grouped by what they are."""
    out: dict[str, list[dict]] = {}
    for layer in manifest["layers"]:
        kind = LAYER_KINDS.get(str(layer.get("mediaType")), "other")
        out.setdefault(kind, []).append(layer)
    return out


# --- GGUF header (bounded, read-only) ----------------------------------------------------

#: Largest metadata array accepted here. Ollama-written tokenizers go past 500k entries
#: (Gemma 4's `tokenizer.ggml.merges` is 514,906), so this only guards against nonsense.
MAX_ARRAY_ITEMS = 8_000_000
SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGUF_FILE_TYPES = {
    0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1", 7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0", 9: "MOSTLY_Q5_1", 10: "MOSTLY_Q2_K", 11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M", 13: "MOSTLY_Q3_K_L", 14: "MOSTLY_Q4_K_S", 15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S", 17: "MOSTLY_Q5_K_M", 18: "MOSTLY_Q6_K", 19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS", 21: "MOSTLY_Q2_K_S", 22: "MOSTLY_IQ3_XS", 23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S", 25: "MOSTLY_IQ4_NL", 26: "MOSTLY_IQ3_S", 27: "MOSTLY_IQ3_M",
}


def gguf_header(path: Path) -> dict:
    """Architecture, file type and tensor count of a GGUF file, from its header only."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = struct.unpack("<I", f.read(4))[0]
        if version < 2:
            raise ValueError(f"unsupported GGUF version {version}")
        tensor_count = struct.unpack("<Q", f.read(8))[0]
        kv_count = struct.unpack("<Q", f.read(8))[0]

        def skip_string() -> None:
            length = struct.unpack("<Q", f.read(8))[0]
            f.seek(length, os.SEEK_CUR)

        kv: dict[str, object] = {}
        wanted = {"general.architecture", "general.file_type", "general.parameter_count",
                  "general.size_label", "general.basename", "general.quantization_version"}
        for _ in range(min(kv_count, 4096)):
            key_len = struct.unpack("<Q", f.read(8))[0]
            key = f.read(key_len).decode("utf-8", "replace")
            kind = struct.unpack("<I", f.read(4))[0]
            if kind == 8:                                   # string
                pos = f.tell()
                skip_string()
                if key in wanted:
                    f.seek(pos)
                    n = struct.unpack("<Q", f.read(8))[0]
                    kv[key] = f.read(n).decode("utf-8", "replace")
            elif kind == 9:                                 # array
                element_type, count = struct.unpack("<IQ", f.read(12))
                if element_type == 8:
                    for _ in range(count):
                        skip_string()
                elif element_type in SCALAR_BYTES:
                    f.seek(count * SCALAR_BYTES[element_type], os.SEEK_CUR)
                else:
                    raise ValueError(f"unknown GGUF array element type {element_type}")
                if key.endswith("head_count_kv"):
                    kv[key] = f"array[{count}]"
            elif kind in SCALAR_BYTES:
                size = SCALAR_BYTES[kind]
                raw = f.read(size)
                if key in wanted:
                    fmt = {4: "<I", 5: "<i", 10: "<Q", 12: "<d", 6: "<f"}.get(kind)
                    if fmt:
                        kv[key] = struct.unpack(fmt, raw[:struct.calcsize(fmt)])[0]
                    else:
                        kv[key] = raw[0]
            else:
                raise ValueError(f"unknown GGUF value type {kind}")
    file_type = kv.get("general.file_type")
    bucketed = GGUF_FILE_TYPES.get(file_type if isinstance(file_type, int) else -1)
    return {
        "architecture": kv.get("general.architecture"),
        "file_type": bucketed or file_type,
        "size_label": kv.get("general.size_label"),
        "tensor_count": tensor_count,
        "kv_count": kv_count,
    }


# --- What Strata can read ----------------------------------------------------------------

#: Architectures `strata models import` accepts (terminal/strata_control/models.py). Everything else
#: gets the engine's own answer: "add it as a Custom model API (llama-server) instead".
STRATA_ARCHITECTURES = {
    "qwen4exp": "Qwen4-35B-A3B",
    "qwen35moe": "Qwen3.6-35B-A3B",
    "hy_v4_flash": "Tencent Hy4-Flash",
    "inkling2": "Inkling-2-Mini",
    "inkling2_loop": "Inkling-2-Mini",
}


# --- Extraction --------------------------------------------------------------------------

def plan(manifest: dict, store: Path) -> dict:
    grouped = layers_of(manifest)
    weights = grouped.get("weights", [])
    if not weights:
        raise SystemExit(f"{manifest['model']}: the manifest has no weights layer")
    if len(weights) > 1:
        raise SystemExit(f"{manifest['model']}: {len(weights)} weights layers; split GGUFs are not handled here")
    weights_blob = blob_path(store, str(weights[0]["digest"]))
    if not weights_blob.is_file():
        raise SystemExit(f"{manifest['model']}: blob missing for {weights[0]['digest']}")
    header = gguf_header(weights_blob)
    projector = None
    for layer in grouped.get("projector", []):
        candidate = blob_path(store, str(layer["digest"]))
        if candidate.is_file():
            projector = candidate
    return {"weights": weights_blob, "projector": projector, "header": header,
            "adapter": bool(grouped.get("adapter"))}


def link_or_copy(source: Path, target: Path, mode: str) -> str:
    """Place `source` at `target` without duplicating bytes when the filesystem allows it."""
    if target.exists():
        if target.stat().st_ino == source.stat().st_ino and target.stat().st_dev == source.stat().st_dev:
            return "already there"
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, target)
        return "copied"
    if mode == "symlink":
        try:
            target.symlink_to(source)
            return "symlinked"
        except OSError:
            pass
    try:
        os.link(source, target)
        return "hardlinked"
    except OSError:
        shutil.copy2(source, target)
        return "copied (link refused)"


def quant_of(header: dict) -> str:
    name = str(header.get("file_type") or "")
    return name.replace("MOSTLY_", "") or "unknown"


def extract(manifest: dict, store: Path, out_dir: Path, mode: str) -> dict:
    item = plan(manifest, store)
    header = item["header"]
    stem = f"{manifest['name']}-{manifest['tag']}-{quant_of(header)}".replace("/", "_")
    # one folder per model: `strata models import <folder>` reads a folder as one model set
    target_dir = out_dir / f"{manifest['name']}-{manifest['tag']}".replace(":", "-").replace("/", "_")
    target_dir.mkdir(parents=True, exist_ok=True)
    weights_target = target_dir / f"{stem}.gguf"
    how = link_or_copy(item["weights"], weights_target, mode)
    projector_target = None
    if item["projector"] is not None:
        projector_target = target_dir / f"mmproj-{stem}.gguf"
        link_or_copy(item["projector"], projector_target, mode)
    arch = str(header.get("architecture") or "")
    return {
        "model": manifest["model"],
        "folder": str(target_dir),
        "weights": str(weights_target),
        "projector": str(projector_target) if projector_target else None,
        "how": how,
        "architecture": arch,
        "strata_family": STRATA_ARCHITECTURES.get(arch),
        "size_gb": round(weights_target.stat().st_size / 1e9, 2),
        "adapter_dropped": item["adapter"],
    }


def strata_plan(folder: Path) -> dict | None:
    """Ask a Strata checkout (or the installed Terminal) what it would make of the files."""
    try:
        from strata_control import models as strata_models        # noqa: PLC0415 - optional, repo on sys.path
    except Exception:                                            # noqa: BLE001
        return None
    return strata_models.plan_import(str(folder))


# --- CLI ---------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Expose Ollama's stored GGUF models as .gguf files Strata can import")
    ap.add_argument("model", nargs="?", help="an Ollama model, like deepseek-r1:32b")
    ap.add_argument("--all", action="store_true", help="every stored model")
    ap.add_argument("--list", action="store_true", help="show what is stored and stop")
    ap.add_argument("--out", help="folder for the .gguf files (default: alongside the store, ollama-gguf/)")
    ap.add_argument("--store", help="the Ollama model store (default: OLLAMA_MODELS, then ~/.ollama/models)")
    ap.add_argument("--copy", action="store_true", help="copy the bytes instead of hardlinking")
    ap.add_argument("--symlink", action="store_true", help="make symlinks (Windows may need Developer Mode)")
    ap.add_argument("--plan", action="store_true", help="also run Strata's own import preview on the result")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    store = ollama_store(args.store)
    manifests = read_manifests(store)
    if not manifests:
        raise SystemExit(f"no manifests in {store}")

    if args.list or not (args.model or args.all):
        rows = []
        for manifest in manifests:
            try:
                item = plan(manifest, store)
            except (SystemExit, ValueError) as exc:
                rows.append({"model": manifest["model"], "error": str(exc)})
                continue
            arch = str(item["header"].get("architecture") or "")
            rows.append({
                "model": manifest["model"],
                "architecture": arch,
                "file_type": item["header"].get("file_type"),
                "tensors": item["header"].get("tensor_count"),
                "size_gb": round(item["weights"].stat().st_size / 1e9, 2),
                "strata_family": STRATA_ARCHITECTURES.get(arch),
                "projector": bool(item["projector"]),
            })
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(f"store: {store}\n")
            for row in rows:
                if "error" in row:
                    print(f"  {row['model']:32s} {row['error']}")
                    continue
                verdict = f"Strata can try it as {row['strata_family']}" if row["strata_family"] else "not a model family Strata runs"
                print(f"  {row['model']:32s} {row['architecture']:12s} {str(row['file_type']):14s} "
                      f"{row['size_gb']:6.2f} GB  {'+projector' if row['projector'] else '':11s} {verdict}")
            print("\nPick one with: ollama_to_strata.py <model> --out <folder>")
        return 0

    if args.model:
        chosen = [m for m in manifests if m["model"] == args.model or m["name"] == args.model]
        if not chosen:
            raise SystemExit(f"{args.model} is not in {store}")
        chosen = chosen[:1]
    else:
        chosen = manifests

    out_dir = Path(args.out).expanduser() if args.out else store.parent / "ollama-gguf"
    mode = "copy" if args.copy else "symlink" if args.symlink else "link"
    results = []
    for manifest in chosen:
        result = extract(manifest, store, out_dir, mode)
        if args.plan:
            verdict = strata_plan(Path(result["folder"]))
            if verdict is not None:
                result["strata"] = {
                    "issues": verdict.get("issues"),
                    "messages": verdict.get("messages"),
                    "candidate": verdict.get("candidate_selection"),
                }
        results.append(result)
        if not args.json:
            print(f"{result['model']}: {result['architecture']} {result['size_gb']} GB, {result['how']}")
            print(f"  {result['weights']}")
            if result["projector"]:
                print(f"  {result['projector']}  (vision reader)")
            if result["adapter_dropped"]:
                print("  note: the manifest has a LoRA adapter; Strata cannot load it (the base weights are fine)")
            if result["strata_family"]:
                print(f"  Strata runs this family: {result['strata_family']}")
            else:
                print(f"  Strata does not run the {result['architecture']} architecture: it will answer "
                      "\"add it as a Custom model API (llama-server) instead\"")
            if "strata" in result:
                print(f"  Strata import preview: issues={result['strata']['issues']}")
                for line in result["strata"]["messages"]:
                    print(f"    {line}")
    if args.json:
        print(json.dumps(results, indent=2))
    elif not args.plan:
        print("\nNext: strata models import \"<the folder>\" --plan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
