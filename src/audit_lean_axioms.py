#!/usr/bin/env python3
"""
Layer 3 Axiom Auditor for TrotterCohomology.CoreAlgebra.
Runs Lean 4.36.0 #print axioms on every public theorem and enforces the strict
pure-Init whitelist {'propext', 'Quot.sound'} with 0 sorry and 0 native_decide.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = ROOT / "lean"
CORE_FILE = LEAN_DIR / "TrotterCohomology" / "CoreAlgebra.lean"
ALLOWED_AXIOMS = {"propext", "Quot.sound"}


def main() -> int:
    src = CORE_FILE.read_text(encoding="utf-8")
    # Strip block comments /- ... -/ and line comments -- ... before scanning code
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    if re.search(r"\bsorry\b", code_only):
        raise RuntimeError("Found forbidden 'sorry' in CoreAlgebra.lean")
    if re.search(r"\bnative_decide\b", code_only):
        raise RuntimeError("Found forbidden 'native_decide' in CoreAlgebra.lean")

    theorems = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", src, flags=re.MULTILINE)
    if len(theorems) < 20:
        raise RuntimeError(f"Expected >= 20 theorems, found {len(theorems)}")

    lines = ["import TrotterCohomology.CoreAlgebra", "open TrotterCohomology"]
    for thm in theorems:
        lines.append(f"#print axioms {thm}")

    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=str(LEAN_DIR), delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(lines) + "\n")
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            ["lake", "env", "lean", tmp_path.name],
            cwd=str(LEAN_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    output = proc.stdout + "\n" + proc.stderr
    seen_axioms: set[str] = set()
    checked = 0
    for ln in output.splitlines():
        m = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]", ln.strip())
        if m:
            checked += 1
            axs = {a.strip() for a in m.group(2).split(",") if a.strip()}
            disallowed = axs - ALLOWED_AXIOMS
            if disallowed:
                raise RuntimeError(f"Theorem {m.group(1)} uses disallowed axioms: {disallowed}")
            seen_axioms |= axs
        elif "does not depend on any axioms" in ln:
            checked += 1

    if checked != len(theorems):
        raise RuntimeError(f"Checked {checked} != {len(theorems)} theorems.\nOutput:\n{output}")

    print(
        f"LEAN_AXIOM_AUDIT: {checked}/{len(theorems)} THEOREMS CLEAN | "
        f"AXIOMS={sorted(seen_axioms)} | 0 sorry | 0 native_decide"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
