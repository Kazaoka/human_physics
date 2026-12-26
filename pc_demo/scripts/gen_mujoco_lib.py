"""Generate an x64 MSVC import library (.lib) from MuJoCo's mujoco.dll."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys


def find_msvc_tool(name: str) -> Path:
    vs_root = Path(r"C:\Program Files\Microsoft Visual Studio\2022")
    matches = sorted(vs_root.rglob(f"Hostx64/x64/{name}"), reverse=True)
    if not matches:
        raise FileNotFoundError(f"Could not find MSVC tool {name} under {vs_root}")
    return matches[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", type=Path, required=True)
    ap.add_argument("--out-def", type=Path, required=True)
    ap.add_argument("--out-lib", type=Path, required=True)
    args = ap.parse_args()

    dumpbin = find_msvc_tool("dumpbin.exe")
    lib_exe = find_msvc_tool("lib.exe")

    res = subprocess.run(
        [str(dumpbin), "/NOLOGO", "/EXPORTS", str(args.dll)],
        capture_output=True,
        text=True,
        check=True,
    )

    exports: list[str] = []
    in_table = False
    for line in res.stdout.splitlines():
        if re.match(r"^\s*ordinal\s+hint\s+RVA\s+name\s*$", line):
            in_table = True
            continue
        if in_table:
            s = line.strip()
            if not s:
                if exports:
                    break
                continue
            parts = s.split()
            if len(parts) >= 4 and parts[0].isdigit():
                sym = parts[3]
                if sym and sym != "[NONAME]":
                    exports.append(sym)

    if len(exports) < 50:
        print(f"Unexpectedly few exports ({len(exports)}) from {args.dll}", file=sys.stderr)
        return 1

    args.out_def.parent.mkdir(parents=True, exist_ok=True)
    def_lines = [f"LIBRARY {args.dll.name}", "EXPORTS"] + [f"    {s}" for s in exports]
    args.out_def.write_text("\n".join(def_lines) + "\n", encoding="ascii")

    subprocess.run(
        [str(lib_exe), "/NOLOGO", "/MACHINE:X64", f"/DEF:{args.out_def}", f"/OUT:{args.out_lib}"],
        check=True,
    )
    print(f"Generated {args.out_lib} ({len(exports)} exports from {args.dll.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
