#!/usr/bin/env python3
"""Comprehensive hardened test suite for ecl-silicon (Mach-O gates, exit codes, security, Class A accuracy)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
DIST_BIN = ROOT / "dist" / "ecl_arm64"
C_SCALAR_BIN = ROOT / "build" / "ecl_c"
C_SIMD_BIN = ROOT / "build" / "ecl_c_simd"
INPUT_BIN = ROOT / "data" / "processed" / "ecl_input.bin"
BENCH_JSON = ROOT / "data" / "benchmark_results.json"
PY_ORACLE = ROOT / "baselines" / "python" / "ecl_oracle.py"

ALL_BINS = [
    pytest.param(DIST_BIN, id="arm64_neon"),
    pytest.param(C_SIMD_BIN, id="neon_c"),
    pytest.param(C_SCALAR_BIN, id="scalar_c"),
]


def make_synthetic_input(
    path: Path,
    *,
    rm_vals: list[float] | None = None,
    rem_terms: list[int] | None = None,
    rate_shifts: list[float] | None = None,
    corrupt_fn=None,
) -> Path:
    """Create a tiny valid ECL1 binary input (32 transitions, N loans) for targeted unit/edge tests."""
    # Ensure all 4 transient states have valid transitions
    trans_rows = []
    for c in range(4):
        for sc in range(4):
            # Transition to self and to default so every row sum > 0
            trans_rows.append((c, sc, sc, sc))
            trans_rows.append((c, sc, sc, 5))
    n_trans = len(trans_rows)

    if rem_terms is None:
        rem_terms = [1, 2, 5, 11, 12, 13, 14, 15, 16, 17, 24, 60]
    n_loans = len(rem_terms)
    if rm_vals is None:
        rm_vals = [0.015] * n_loans
    if rate_shifts is None:
        rate_shifts = [0.0, -0.0004, 0.0002, 0.001, 0.0005, 0.0008, 0.0004, 0.0025, 0.0004, 0.0004, 0.001, 0.0003]

    def align64(n: int) -> int:
        return (n + 63) & ~63

    ts = align64(n_trans * 4)
    ds = align64(n_loans * 8)
    ms = align64(n_loans * 4)
    total = 64 + 512 + ts + 3 * ds + ms
    buf = bytearray(total)

    struct.pack_into("<IIQQQQQQQ", buf, 0, 0x314C4345, 1, n_trans, n_loans, 4, 12, 120, 0, total)
    struct.pack_into("<12d", buf, 64, *([1.0, 0.8, 1.15, 1.35, 1.5, 2.0, 1.25, 1.2, 1.75, 1.4, 2.5, 1.22]))
    struct.pack_into("<12d", buf, 160, *([1.0, 1.15, 0.92, 0.85, 0.8, 0.65, 0.9, 0.9, 0.7, 0.6, 0.5, 0.9]))
    struct.pack_into("<12d", buf, 256, *([1.0, 1.15, 0.95, 0.85, 0.8, 0.7, 0.9, 0.75, 0.8, 0.75, 0.6, 0.92]))
    struct.pack_into("<12d", buf, 352, *([1.0, 0.9, 1.05, 1.1, 1.12, 1.2, 1.3, 1.05, 1.15, 1.15, 1.25, 1.06]))
    struct.pack_into("<12d", buf, 448, *rate_shifts)

    off = 576
    for i, (c, sp, sc, sn) in enumerate(trans_rows):
        buf[off + 4 * i : off + 4 * i + 4] = bytes((c, sp, sc, sn))
    off += ts

    ead_vals = [10000.0 + 500.0 * i for i in range(n_loans)]
    lgd_vals = [0.65] * n_loans
    meta_vals = [((i % 4) << 16) | (((i // 3) % 4) << 8) | rem_terms[i] for i in range(n_loans)]

    struct.pack_into(f"<{n_loans}d", buf, off, *ead_vals)
    struct.pack_into(f"<{n_loans}d", buf, off + ds, *rm_vals)
    struct.pack_into(f"<{n_loans}d", buf, off + 2 * ds, *lgd_vals)
    struct.pack_into(f"<{n_loans}I", buf, off + 3 * ds, *meta_vals)

    if corrupt_fn is not None:
        corrupt_fn(buf, off, ds)

    path.write_bytes(buf)
    return path


# ==================== 1. Binary & Mach-O Integrity Gates ====================

def test_arm64_binary_size_and_zero_imports() -> None:
    assert DIST_BIN.exists(), "dist/ecl_arm64 missing"
    size = DIST_BIN.stat().st_size
    assert 0 < size <= 65_536, f"Binary exceeds 64 KiB limit: {size}"

    nm = subprocess.run(["nm", "-u", str(DIST_BIN)], check=False, capture_output=True, text=True)
    assert nm.returncode == 0, f"nm -u failed: rc={nm.returncode} stderr={nm.stderr}"
    assert nm.stdout.strip() == "", f"Unexpected undefined imports: {nm.stdout}"


def test_arm64_codesign_valid() -> None:
    cs = subprocess.run(["codesign", "-vvv", str(DIST_BIN)], check=False, capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign -vvv failed: {cs.stderr}"


def test_arm64_otool_disassembly_hardened_scan() -> None:
    dis = subprocess.run(["otool", "-tvj", str(DIST_BIN)], check=True, capture_output=True, text=True).stdout
    insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", ln)]
    assert len(insns) >= 1000, f"Unexpectedly small instruction count: {len(insns)}"

    bad_x18 = [ln for ln in insns if re.search(r"\b[xw]18\b", ln)]
    bad_sp = [ln for ln in insns if re.search(r"\b(sp|wsp)\b", ln)]
    bad_undef = [ln for ln in insns if ".long" in ln or "\tudf\t" in ln]
    neon_2d = [ln for ln in insns if re.search(r"\.2d\b", ln)]
    ldp_q = [ln for ln in insns if re.search(r"\b(ldp|stp)\s+q\d+,\s*q\d+", ln)]
    frintn = [ln for ln in insns if "\tfrintn.2d\t" in ln]

    assert not bad_x18, f"Forbidden Darwin platform register x18 used: {bad_x18[:5]}"
    assert not bad_sp, f"Unexpected SP/WSP misuse in raw kernel: {bad_sp[:5]}"
    assert not bad_undef, f"Undecoded/invalid opcodes found: {bad_undef[:5]}"
    assert len(neon_2d) >= 250, f"Too few genuine NEON .2d opcodes: {len(neon_2d)}"
    assert len(ldp_q) >= 150, f"Too few 128-bit Q-register LDP/STP ops: {len(ldp_q)}"
    assert len(frintn) >= 1, "Expected genuine frintn.2d in Estrin exp_2d"


# ==================== 2. Exact Deterministic Exit Codes & Security Guards ====================

@pytest.mark.parametrize("binp", ALL_BINS)
def test_exit_code_1_bad_argc(binp: Path) -> None:
    r0 = subprocess.run([str(binp)], check=False)
    r1 = subprocess.run([str(binp), "only_one_arg"], check=False)
    assert r0.returncode == 1
    assert r1.returncode == 1


@pytest.mark.parametrize("binp", ALL_BINS)
def test_exit_code_2_missing_or_truncated_input(binp: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.bin"
    r_miss = subprocess.run([str(binp), str(tmp_path / "nonexistent.bin"), str(out)], check=False)
    assert r_miss.returncode == 2

    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"ECL1" + b"\x00" * 60)
    r_tiny = subprocess.run([str(binp), str(tiny), str(out)], check=False)
    assert r_tiny.returncode == 2


@pytest.mark.parametrize("binp", ALL_BINS)
def test_exit_code_3_invalid_header_and_bounds(binp: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.bin"

    # Bad magic
    p1 = make_synthetic_input(
        tmp_path / "bad_magic.bin",
        corrupt_fn=lambda b, _off, _ds: struct.pack_into("<I", b, 0, 0xDEADBEEF),
    )
    assert subprocess.run([str(binp), str(p1), str(out)], check=False).returncode == 3

    # Bad rem_term = 0
    p2 = make_synthetic_input(
        tmp_path / "bad_rem.bin",
        corrupt_fn=lambda b, off, ds: struct.pack_into("<I", b, off + 3 * ds, 0),
    )
    assert subprocess.run([str(binp), str(p2), str(out)], check=False).returncode == 3

    # Negative EAD
    p3 = make_synthetic_input(
        tmp_path / "neg_ead.bin",
        corrupt_fn=lambda b, off, _ds: struct.pack_into("<d", b, off, -100.0),
    )
    assert subprocess.run([str(binp), str(p3), str(out)], check=False).returncode == 3

    # LGD > 1.0
    p4 = make_synthetic_input(
        tmp_path / "bad_lgd.bin",
        corrupt_fn=lambda b, off, ds: struct.pack_into("<d", b, off + 2 * ds, 1.05),
    )
    assert subprocess.run([str(binp), str(p4), str(out)], check=False).returncode == 3


@pytest.mark.parametrize("binp", ALL_BINS)
@pytest.mark.parametrize(
    "bad_bits",
    [
        pytest.param(0x7FF8000000000000, id="qNaN"),
        pytest.param(0x7FF0000000000000, id="+Inf"),
        pytest.param(0xFFF0000000000000, id="-Inf"),
    ],
)
def test_exit_code_4_strict_finiteness_guard(binp: Path, bad_bits: int, tmp_path: Path) -> None:
    out = tmp_path / "out.bin"
    # Inject non-finite into scenario parameter
    p_scen = make_synthetic_input(
        tmp_path / f"nf_scen_{bad_bits:x}.bin",
        corrupt_fn=lambda b, _off, _ds: struct.pack_into("<Q", b, 64, bad_bits),
    )
    assert subprocess.run([str(binp), str(p_scen), str(out)], check=False).returncode == 4

    # Inject non-finite into loan EAD
    p_ead = make_synthetic_input(
        tmp_path / f"nf_ead_{bad_bits:x}.bin",
        corrupt_fn=lambda b, off, _ds: struct.pack_into("<Q", b, off, bad_bits),
    )
    assert subprocess.run([str(binp), str(p_ead), str(out)], check=False).returncode == 4

    # Inject non-finite into loan r_m
    p_rm = make_synthetic_input(
        tmp_path / f"nf_rm_{bad_bits:x}.bin",
        corrupt_fn=lambda b, off, ds: struct.pack_into("<Q", b, off + ds, bad_bits),
    )
    assert subprocess.run([str(binp), str(p_rm), str(out)], check=False).returncode == 4


@pytest.mark.parametrize("binp", ALL_BINS)
def test_exit_code_5_aliasing_no_truncation(binp: Path, tmp_path: Path) -> None:
    inp = make_synthetic_input(tmp_path / "same.bin")
    sha_before = hashlib.sha256(inp.read_bytes()).hexdigest()

    # Exact same path
    r1 = subprocess.run([str(binp), str(inp), str(inp)], check=False)
    assert r1.returncode == 5
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == sha_before

    # Symlink alias to the same inode
    sym = tmp_path / "alias_link.bin"
    os.symlink(inp, sym)
    r2 = subprocess.run([str(binp), str(inp), str(sym)], check=False)
    assert r2.returncode == 5
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == sha_before


# ==================== 3. Edge-Case Fallback & Short-Horizon Exactness ====================

def test_slow_fallback_and_short_horizons_exact(tmp_path: Path) -> None:
    """Exercise slow path (rm + rate_shift < 0.0001 clamping) and odd/even/short T=1..60."""
    inp = make_synthetic_input(
        tmp_path / "edge_input.bin",
        rm_vals=[0.00015, 0.0002, 0.0003, 0.0005, 0.015, 0.02, 0.018, 0.012, 0.00012, 0.025, 0.019, 0.011],
        rem_terms=[1, 2, 3, 5, 11, 12, 13, 14, 15, 16, 17, 60],
        rate_shifts=[0.0, -0.0004, 0.0002, 0.001, 0.0005, 0.0008, 0.0004, 0.0025, 0.0004, 0.0004, 0.001, 0.0003],
    )
    out_py = tmp_path / "edge_py.bin"
    subprocess.run([sys.executable, str(PY_ORACLE), str(inp), str(out_py)], check=True, stdout=subprocess.DEVNULL)
    v_py = np.frombuffer(out_py.read_bytes(), dtype="<f8", count=504, offset=64)

    for binp in (DIST_BIN, C_SIMD_BIN, C_SCALAR_BIN):
        out_b = tmp_path / f"edge_{binp.name}.bin"
        subprocess.run([str(binp), str(inp), str(out_b)], check=True)
        v_b = np.frombuffer(out_b.read_bytes(), dtype="<f8", count=504, offset=64)
        max_rel = float(np.max(np.abs(v_b - v_py) / np.maximum(1.0, np.abs(v_py))))
        assert max_rel < 1e-12, f"Edge-case mismatch in {binp.name}: max_rel={max_rel:.3e}"


# ==================== 4. Full Real-Data Class-A Verification & Domain Invariants ====================

def test_real_dataset_class_a_accuracy_and_invariants(tmp_path: Path) -> None:
    out_py = tmp_path / "real_py.bin"
    out_arm = tmp_path / "real_arm.bin"
    subprocess.run([sys.executable, str(PY_ORACLE), str(INPUT_BIN), str(out_py)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([str(DIST_BIN), str(INPUT_BIN), str(out_arm)], check=True)

    v_py = np.frombuffer(out_py.read_bytes(), dtype="<f8", count=504, offset=64)
    v_arm = np.frombuffer(out_arm.read_bytes(), dtype="<f8", count=504, offset=64)
    assert np.all(np.isfinite(v_arm))

    max_rel = float(np.max(np.abs(v_arm - v_py) / np.maximum(1.0, np.abs(v_py))))
    assert max_rel < 1e-12, f"Class A accuracy gate failed: max_rel={max_rel:.3e}"

    # Verify exact row-stochasticity of P_pool and all 4 cohort matrices
    p_pool = v_arm[0:36].reshape(6, 6)
    assert np.allclose(p_pool.sum(axis=1), 1.0, atol=1e-14)
    assert np.all(p_pool >= 0.0)
    assert p_pool[4, 4] == 1.0 and p_pool[5, 5] == 1.0

    # Verify regulatory monotonicity invariants
    cecl = v_arm[208:220]
    ifrs9 = v_arm[220:232]
    stg1_12 = v_arm[232:244]
    stg1_lt = v_arm[244:256]
    assert np.all(cecl > ifrs9), "CECL must exceed IFRS 9 on performing portfolios"
    assert np.all(stg1_lt > stg1_12), "Stage 1 Lifetime ECL must exceed 12-month ECL"
    assert cecl[10] > cecl[5] > cecl[4] > cecl[0] > cecl[1], "Stress scenario monotonicity violated"


# ==================== 5. Manifest, Receipt & Repo Hygiene Gates ====================

def test_manifest_verify_and_benchmark_receipts() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_data.py")], check=False, capture_output=True, text=True)
    assert r.returncode == 0, f"fetch_data.py --verify failed: {r.stderr}"

    receipt = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    for key, binp in [("arm64_neon", DIST_BIN), ("neon_c", C_SIMD_BIN), ("scalar_c", C_SCALAR_BIN)]:
        sha = hashlib.sha256(binp.read_bytes()).hexdigest()
        assert receipt["binaries"][key]["sha256"] == sha, f"Stale binary SHA256 for {key} in benchmark_results.json"
        assert receipt["binaries"][key]["cntfrq_el0"] > 0

    assert receipt["speedups"]["arm64_vs_neon_c"] > 1.0, "ARM64 kernel must beat NEON-C"
    assert receipt["speedups"]["arm64_vs_python"] > 50.0, "ARM64 kernel must exceed 50x over Python"
    assert receipt["accuracy_vs_oracle"]["arm64_neon"]["max_rel_error"] < 1e-12


def test_repo_hygiene_no_workflows_no_private_strings() -> None:
    assert not (ROOT / ".github" / "workflows").exists(), ".github/workflows must not exist (CI Local rule)"
    forbidden = [
        "mddeluairhossen",
        "deluairbb",
        "dulalm5",
        "macmini",
        "/Users/",
        "dotfiles",
    ]
    checked_exts = {".py", ".c", ".sh", ".md", ".json", ".toml"}
    for p in ROOT.rglob("*"):
        if any(part in {".venv", ".git", "build", "__pycache__", ".pytest_cache", ".ruff_cache"} for part in p.parts):
            continue
        if p.is_file() and p.suffix in checked_exts and p.name != "test_ecl_silicon.py":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden:
                assert pat not in txt, f"Forbidden private string {pat!r} found in {p.relative_to(ROOT)}"
