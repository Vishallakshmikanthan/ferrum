#!/usr/bin/env python3
"""
Reproducible dependency, license, provenance, and `#![forbid(unsafe_code)]`
audit script for FERRUM (Phase P11-T02).

Inspects `cargo metadata --locked` across both the stable root workspace and
`experiments/distributed/`, verifies:
  1. 100% of external dependencies come from `crates.io-index` with pinned
     checksums in `Cargo.lock` (no unpinned git/local external dependencies).
  2. Zero strong-copyleft (GPL/AGPL) or UNSPECIFIED licenses.
  3. `#![forbid(unsafe_code)]` is present on all 8 non-CUDA stable crates
     plus `experiments/distributed`.
  4. Runs `cargo audit` if installed; otherwise honestly marks local RustSec
     CLI execution as `BLOCKED` (CI runs `rustsec/audit-check` on GitHub).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent

FORBIDDEN_LICENSE_TOKENS = ("GPL-2.0", "GPL-3.0", "AGPL-", "UNSPECIFIED")
NON_CUDA_SAFE_CRATES = [
    "crates/ferrum-core/src/lib.rs",
    "crates/ferrum-tensor/src/lib.rs",
    "crates/ferrum-kv/src/lib.rs",
    "crates/ferrum-model/src/lib.rs",
    "crates/ferrum-engine/src/lib.rs",
    "crates/ferrum-scheduler/src/lib.rs",
    "crates/ferrum-server/src/lib.rs",
    "crates/ferrum-cli/src/main.rs",
    "experiments/distributed/src/lib.rs",
]


def cargo_env() -> dict[str, str]:
    env = os.environ.copy()
    cargo_bin = str(pathlib.Path.home() / ".cargo" / "bin")
    if os.path.isdir(cargo_bin) and cargo_bin not in env.get("PATH", ""):
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    return env


def audit_workspace(manifest_path: pathlib.Path, label: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--manifest-path", str(manifest_path)],
        capture_output=True,
        text=True,
        env=cargo_env(),
        check=True,
    )
    meta = json.loads(proc.stdout)
    ws_ids = set(meta["workspace_members"])
    ext_pkgs = [p for p in meta["packages"] if p["id"] not in ws_ids]

    sources = collections.Counter()
    licenses = collections.Counter()
    versions_by_name: dict[str, set[str]] = collections.defaultdict(set)
    non_crates_io: list[dict[str, str]] = []
    forbidden_licenses: list[dict[str, str]] = []
    weak_copyleft_disclosures: list[dict[str, str]] = []

    for pkg in ext_pkgs:
        name = pkg["name"]
        ver = pkg["version"]
        src = pkg.get("source") or "LOCAL_PATH"
        lic = pkg.get("license") or "UNSPECIFIED"

        # Local FERRUM path dependencies inside experiments/distributed are expected
        is_ferrum_path = src == "LOCAL_PATH" and name.startswith("ferrum-")
        if not is_ferrum_path:
            sources[src] += 1
            licenses[lic] += 1
            versions_by_name[name].add(ver)
            if src != "registry+https://github.com/rust-lang/crates.io-index":
                non_crates_io.append({"name": name, "version": ver, "source": src})

            # Disjunctive `OR` licenses offering MIT or Apache-2.0 are permissive;
            # flag only strictly copyleft or unspecified licenses.
            has_permissive_or = " OR " in lic and ("MIT" in lic or "Apache-2.0" in lic)
            if not has_permissive_or and any(tok in lic for tok in FORBIDDEN_LICENSE_TOKENS):
                forbidden_licenses.append({"name": name, "version": ver, "license": lic})
            if "MPL-2.0" in lic:
                weak_copyleft_disclosures.append(
                    {"name": name, "version": ver, "license": lic, "repository": pkg.get("repository") or ""}
                )

    duplicates = {k: sorted(v) for k, v in sorted(versions_by_name.items()) if len(v) > 1}

    return {
        "workspace": label,
        "manifest_path": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "workspace_member_count": len(ws_ids),
        "external_crates_count": sum(sources.values()),
        "sources": dict(sources),
        "license_counts": dict(licenses.most_common()),
        "non_crates_io_dependencies": non_crates_io,
        "forbidden_licenses": forbidden_licenses,
        "weak_copyleft_disclosures": weak_copyleft_disclosures,
        "duplicate_crate_versions_count": len(duplicates),
    }


def audit_forbid_unsafe() -> dict[str, Any]:
    checked = []
    violations = []
    for rel in NON_CUDA_SAFE_CRATES:
        p = ROOT / rel
        text = p.read_text(encoding="utf-8")
        has_forbid = "#![forbid(unsafe_code)]" in text
        checked.append({"file": rel, "forbid_unsafe_code": has_forbid})
        if not has_forbid:
            violations.append(rel)
    return {"checked_files": checked, "violations": violations}


def run_optional_cargo_audit() -> dict[str, Any]:
    env = cargo_env()
    exe = shutil.which("cargo-audit", path=env.get("PATH"))
    if not exe:
        return {
            "status": "BLOCKED",
            "reason": "cargo-audit binary not installed locally (GitHub Actions CI runs rustsec/audit-check@v2).",
            "vulnerabilities": None,
        }
    proc = subprocess.run(
        ["cargo", "audit", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    return {
        "status": "PASS" if proc.returncode == 0 else "FINDINGS",
        "exit_code": proc.returncode,
        "stdout_excerpt": proc.stdout[:1000],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="FERRUM P11 dependency, license, and unsafe policy audit")
    parser.add_argument("--output", type=pathlib.Path, default=None, help="Write JSON report to PATH")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on any policy violation")
    args = parser.parse_args()

    stable = audit_workspace(ROOT / "Cargo.toml", "stable_workspace")
    distributed = audit_workspace(ROOT / "experiments" / "distributed" / "Cargo.toml", "experiments_distributed")
    unsafe_audit = audit_forbid_unsafe()
    rustsec = run_optional_cargo_audit()

    violations: list[str] = []
    for ws in (stable, distributed):
        if ws["non_crates_io_dependencies"]:
            violations.append(f"{ws['workspace']}: non-crates.io deps {ws['non_crates_io_dependencies']}")
        if ws["forbidden_licenses"]:
            violations.append(f"{ws['workspace']}: forbidden licenses {ws['forbidden_licenses']}")
    if unsafe_audit["violations"]:
        violations.append(f"missing #![forbid(unsafe_code)]: {unsafe_audit['violations']}")

    report = {
        "audit": "FERRUM P11-T02 Dependency, License, Provenance & Unsafe Policy Audit",
        "policy_status": "PASS" if not violations else "FAIL",
        "policy_violations": violations,
        "workspaces": [stable, distributed],
        "forbid_unsafe_policy": unsafe_audit,
        "local_cargo_audit": rustsec,
    }

    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote dependency audit report to {args.output}", file=sys.stderr)
    print(rendered)

    if args.strict and violations:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
