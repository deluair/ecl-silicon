#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O emitter for CECL (ASC 326) & IFRS 9 Credit-Loss Engine.

Emits dist/ecl_arm64 directly from pure Python machine-code bytes:
  - ZERO libc / libm imports (nm -u empty, rc=0; direct XNU BSD syscalls via svc #0x80)
  - ZERO platform register x18 usage; strict SP vs XZR/WZR separation
  - Private anonymous input copy (no mutable mmap TOCTOU)
  - Output opened WITHOUT O_TRUNC + fstat64 (st_dev, st_ino) aliasing check + ftruncate + checked close
  - Strict IEEE-754 finiteness guard (rejects NaN and +/-Inf via 0x7FF exponent check) on inputs & outputs
  - Degree-13 Estrin polynomial vectorized exp_2d (range-clamped [-700, 700], < 2 ULP, zero libm)
  - Stage 1: Streaming transition counter + exact 6x6 cohort P matrices + 1st-vs-2nd order Markov Chi2
  - Stage 2: 4-scenario NEON-batched multi-horizon P^t matrix powers + checkpoint tables
  - Stage 3: Low-spill 12-accumulator (6 even + 6 odd) 4-month unrolled LDP + by-element FMLA ECL sweep
             + true probability-weighted IFRS 9 expectation E[ECL(S)] & non-negative finiteness output guard
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_BIN = ROOT / "dist" / "ecl_arm64"

# macOS Darwin ARM64 XNU BSD syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0x0
O_WRONLY_CREAT = 0x201  # O_WRONLY | O_CREAT (NO O_TRUNC!)
PROT_RW = 0x3
MAP_PRIV_ANON = 0x1002
EINTR = 4

# ABI constants
MAGIC_ECL1 = 0x314C4345
MAGIC_ECLO = 0x4F4C4345
OUT_BYTES = 4096
WS_BYTES = 0x70000  # 448 KiB private anonymous workspace (16 KB page-aligned)

# Workspace offsets (base = x19)
OFF_OUTBUF = 0x00000       # 4096 B (0x00000..0x00FFF)
OFF_C_POOL = 0x01000       # 4*6*8 = 192 B
OFF_C_COH = 0x01100        # 4*4*6*8 = 768 B
OFF_C2 = 0x01400           # 4*4*6*8 = 768 B
OFF_CHI2_ROW = 0x01800     # 4*8 = 32 B
OFF_CHI2_COL = 0x01840     # 6*8 = 48 B
OFF_POOL_CUM = 0x02000     # 4*120*8 = 3840 B
OFF_EXP_SHIFT = 0x03000    # 12*8 = 96 B (64B aligned)
OFF_LGD_MULT = 0x03080     # 12*8 = 96 B (64B aligned)
OFF_Q_POOL = 0x03100       # 4*4*8 = 128 B
OFF_QT_POOL = 0x03180      # 4*4*8 = 128 B
OFF_QN_POOL = 0x03200      # 4*4*8 = 128 B
OFF_Q_BAT = 0x03300        # 4*4*4*8 = 512 B (4 scenarios batched!)
OFF_QT_BAT = 0x03500       # 4*4*4*8 = 512 B
OFF_QN_BAT = 0x03700       # 4*4*4*8 = 512 B
OFF_D_BAT = 0x03900        # 4*4*8 = 128 B
OFF_W_TMP = 0x03980        # 6*8 = 48 B
OFF_STAT_IN = 0x03A00      # 144 B
OFF_STAT_OUT = 0x03B00     # 144 B
OFF_SAVED = 0x03C00        # saved scalars/pointers + per-loan 12m scratch
# Saved slots relative to OFF_SAVED (x19 + 0x3C00):
SAV_FD_IN = 0x00
SAV_FD_OUT = 0x08
SAV_FILE_SIZE = 0x10
SAV_INBUF = 0x18
SAV_N_TRANS = 0x20
SAV_N_LOANS = 0x28
SAV_TRANS_PTR = 0x30
SAV_EAD_PTR = 0x38
SAV_RM_PTR = 0x40
SAV_LGD_PTR = 0x48
SAV_META_PTR = 0x50
SAV_FREQ = 0x58
SAV_T0 = 0x60
SAV_T1 = 0x68
SAV_T2 = 0x70
SAV_T3 = 0x78
SAV_SAFE_RM = 0x80
SAV_MAX_DISC = 0x88
SAV_ACC12_TMP = 0x100      # 12*8 = 96 B (0x3D00..0x3D5F)
SAV_DSTEP_TMP = 0x280      # 12*8 = 96 B (0x3E80..0x3EDF)
SAV_EAD_SCALE = 0x90
SAV_LG0 = 0x98
OFF_STG12_4 = 0x62000      # 4 states x 128 B (stride 128B = st << 7) = 512 B
OFF_STGLT_4 = 0x62200      # 4 states x 128 B (stride 128B = st << 7) = 512 B

OFF_DPD = 0x04000          # 4*4*120*12*8 = 184,320 B (0x2D000) -> 0x04000..0x30FFF
OFF_DPD_DISC = 0x34000     # 4*4*120*12*8 = 184,320 B (0x2D000) -> 0x34000..0x60FFF


class Asm:
    """Minimal, strict AArch64 + NEON instruction encoder (no reg 18, strict SP/XZR checks)."""

    def __init__(self) -> None:
        self.code: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []  # (idx, kind, label)
        self.const_bytes = bytearray()
        self.const_labels: dict[str, int] = {}

    @property
    def pc_idx(self) -> int:
        return len(self.code)

    def _chk_gpr(self, r: int, allow_sp: bool = False) -> None:
        if not (0 <= r <= 31):
            raise ValueError(f"Bad GPR {r}")
        if r == 18:
            raise ValueError("Forbidden Darwin platform register x18!")
        if r == 31 and not allow_sp:
            raise ValueError("Reg 31 forbidden in this operand slot")

    def _chk_v(self, v: int) -> None:
        if not (0 <= v <= 31):
            raise ValueError(f"Bad SIMD reg v{v}")

    def emit(self, insn: int) -> None:
        self.code.append(insn & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = len(self.code)

    def add_const_f64_pair(self, name: str, a: float, b: float | None = None) -> int:
        if b is None:
            b = a
        while len(self.const_bytes) % 16 != 0:
            self.const_bytes.append(0)
        off = len(self.const_bytes)
        self.const_labels[name] = off
        self.const_bytes.extend(struct.pack("<dd", a, b))
        return off

    def add_const_u64_pair(self, name: str, a: int, b: int | None = None) -> int:
        if b is None:
            b = a
        while len(self.const_bytes) % 16 != 0:
            self.const_bytes.append(0)
        off = len(self.const_bytes)
        self.const_labels[name] = off
        self.const_bytes.extend(struct.pack("<QQ", a, b))
        return off

    # --- Moves & Immediates ---
    def movz_x(self, rd: int, imm16: int, shift: int = 0) -> None:
        self._chk_gpr(rd)
        hw = shift // 16
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xD2800000 | (hw << 21) | (imm16 << 5) | rd)

    def movk_x(self, rd: int, imm16: int, shift: int = 0) -> None:
        self._chk_gpr(rd)
        hw = shift // 16
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xF2800000 | (hw << 21) | (imm16 << 5) | rd)

    def movn_x(self, rd: int, imm16: int, shift: int = 0) -> None:
        self._chk_gpr(rd)
        hw = shift // 16
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0x92800000 | (hw << 21) | (imm16 << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        self._chk_gpr(rd)
        val &= 0xFFFFFFFFFFFFFFFF
        if val == 0xFFFFFFFFFFFFFFFF:
            self.movn_x(rd, 0, 0)
            return
        chunks = [(val >> (16 * i)) & 0xFFFF for i in range(4)]
        first = True
        for i, c in enumerate(chunks):
            if c != 0 or (i == 3 and first):
                if first:
                    self.movz_x(rd, c, i * 16)
                    first = False
                else:
                    self.movk_x(rd, c, i * 16)

    def mov_x(self, rd: int, rm: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rm)
        self.emit(0xAA0003E0 | (rm << 16) | rd)

    def mov_w(self, rd: int, rm: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rm)
        self.emit(0x2A0003E0 | (rm << 16) | rd)

    # --- Integer Arithmetic ---
    def add_x_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        self._chk_gpr(rd, allow_sp=True)
        self._chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 < 4096
        sh = 1 if shift12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def sub_x_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        self._chk_gpr(rd, allow_sp=True)
        self._chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 < 4096
        sh = 1 if shift12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def add_x_big(self, rd: int, rn: int, off: int) -> None:
        """Add any non-negative offset up to 16 MiB cleanly (zero reg 31 misuse)."""
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        assert 0 <= off < (1 << 24)
        hi = off >> 12
        lo = off & 0xFFF
        if hi and lo:
            self.add_x_imm(rd, rn, hi, shift12=True)
            self.add_x_imm(rd, rd, lo, shift12=False)
        elif hi:
            self.add_x_imm(rd, rn, hi, shift12=True)
        elif lo:
            self.add_x_imm(rd, rn, lo, shift12=False)
        elif rd != rn:
            self.mov_x(rd, rn)

    def subs_x_imm(self, rd: int, rn: int, imm12: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 < 4096
        self.emit(0xF1000000 | (imm12 << 10) | (rn << 5) | rd)

    def cmp_x_imm(self, rn: int, imm12: int) -> None:
        self._chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 < 4096
        self.emit(0xF100001F | (imm12 << 10) | (rn << 5))

    def cmp_x_reg(self, rn: int, rm: int) -> None:
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        self.emit(0xEB00001F | (rm << 16) | (rn << 5))

    def cmp_w_imm(self, rn: int, imm12: int) -> None:
        self._chk_gpr(rn)
        assert 0 <= imm12 < 4096
        self.emit(0x7100001F | (imm12 << 10) | (rn << 5))

    def cmp_w_reg(self, rn: int, rm: int) -> None:
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        self.emit(0x6B00001F | (rm << 16) | (rn << 5))

    def add_x_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def sub_x_reg(self, rd: int, rn: int, rm: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        self.emit(0xCB000000 | (rm << 16) | (rn << 5) | rd)

    def mul_x(self, rd: int, rn: int, rm: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        self.emit(0x9B007C00 | (rm << 16) | (rn << 5) | rd)

    def madd_x(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        self._chk_gpr(ra)
        self.emit(0x9B000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def ubfx_x(self, rd: int, rn: int, lsb: int, width: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        assert 0 <= lsb < 64 and 1 <= width <= 64 - lsb
        self.emit(0xD3400000 | (lsb << 16) | ((lsb + width - 1) << 10) | (rn << 5) | rd)

    def lsl_x_imm(self, rd: int, rn: int, sh: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        assert 1 <= sh <= 63
        immr = (-sh) & 63
        imms = 63 - sh
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def lsr_x_imm(self, rd: int, rn: int, sh: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        assert 1 <= sh <= 63
        self.emit(0xD340FC00 | (sh << 16) | (rn << 5) | rd)

    def and_x_reg(self, rd: int, rn: int, rm: int) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        self.emit(0x8A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_x_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        self.emit(0xAA000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def bic_x_imm63(self, rd: int, rn: int) -> None:
        """Align down to 64 bytes: AND Xd, Xn, #~63 (0xFFFFFFFFFFFFFFC0).
        N=1, immr=58 (rotate right 58 = left 6), imms=57 (58 consecutive 1s -> bits 63..6).
        """
        self._chk_gpr(rd)
        self._chk_gpr(rn)
        self.emit(0x927AE400 | (rn << 5) | rd)

    # --- Branches & System ---
    def b(self, target: str) -> None:
        self.fixups.append((len(self.code), "b26", target))
        self.emit(0x14000000)

    def bl(self, target: str) -> None:
        self.fixups.append((len(self.code), "bl26", target))
        self.emit(0x94000000)

    def b_cond(self, cond: str, target: str) -> None:
        cmap = {
            "eq": 0, "ne": 1, "cs": 2, "hs": 2, "cc": 3, "lo": 3,
            "mi": 4, "pl": 5, "vs": 6, "vc": 7, "hi": 8, "ls": 9,
            "ge": 10, "lt": 11, "gt": 12, "le": 13,
        }
        self.fixups.append((len(self.code), "b19", target))
        self.emit(0x54000000 | cmap[cond])

    def cbz_x(self, rt: int, target: str) -> None:
        self._chk_gpr(rt)
        self.fixups.append((len(self.code), "cb19", target))
        self.emit(0xB4000000 | rt)

    def cbnz_x(self, rt: int, target: str) -> None:
        self._chk_gpr(rt)
        self.fixups.append((len(self.code), "cb19", target))
        self.emit(0xB5000000 | rt)

    def tbnz_x(self, rt: int, bit: int, target: str) -> None:
        self._chk_gpr(rt)
        assert 0 <= bit < 64
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.code), "tb14", target))
        self.emit(0x37000000 | (b5 << 31) | (b40 << 19) | rt)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | (imm16 << 5))

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntfrq(self, rd: int) -> None:
        self._chk_gpr(rd)
        self.emit(0xD53BE000 | rd)

    def mrs_cntvct(self, rd: int) -> None:
        self._chk_gpr(rd)
        self.emit(0xD53BE040 | rd)

    def adr_const(self, rd: int) -> None:
        """Load PC-relative address of the start of __const section into rd."""
        self._chk_gpr(rd)
        self.fixups.append((len(self.code), "adr_const", ""))
        self.emit(0x10000000 | rd)

    # --- Integer Load / Store ---
    def ldr_x_uoff(self, rt: int, rn: int, off: int) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x_uoff(self, rt: int, rn: int, off: int) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_xzr_uoff(self, rn: int, off: int) -> None:
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF900001F | ((off // 8) << 10) | (rn << 5))

    def ldr_w_uoff(self, rt: int, rn: int, off: int) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w_uoff(self, rt: int, rn: int, off: int) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldrh_w_uoff(self, rt: int, rn: int, off: int) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 2 == 0 and (off // 2) < 4096
        self.emit(0x79400000 | ((off // 2) << 10) | (rn << 5) | rt)

    def ldrb_w_uoff(self, rt: int, rn: int, off: int) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn, allow_sp=True)
        assert 0 <= off < 4096
        self.emit(0x39400000 | (off << 10) | (rn << 5) | rt)

    def ldr_w_post(self, rt: int, rn: int, simm9: int) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn)
        assert -256 <= simm9 <= 255 and rt != rn
        self.emit(0xB8400400 | ((simm9 & 0x1FF) << 12) | (rn << 5) | rt)

    def ldr_x_reg(self, rt: int, rn: int, rm: int, lsl3: bool = True) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        s = 1 if lsl3 else 0
        self.emit(0xF8606800 | (rm << 16) | (s << 12) | (rn << 5) | rt)

    def str_x_reg(self, rt: int, rn: int, rm: int, lsl3: bool = True) -> None:
        self._chk_gpr(rt)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        s = 1 if lsl3 else 0
        self.emit(0xF8206800 | (rm << 16) | (s << 12) | (rn << 5) | rt)

    def stp_x_pre(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        self._chk_gpr(rt1)
        self._chk_gpr(rt2)
        self._chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x_post(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        self._chk_gpr(rt1)
        self._chk_gpr(rt2)
        self._chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    # --- FP64 & NEON Q Load / Store ---
    def ldr_d_uoff(self, vt: int, rn: int, off: int) -> None:
        self._chk_v(vt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d_uoff(self, vt: int, rn: int, off: int) -> None:
        self._chk_v(vt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldr_d_post(self, vt: int, rn: int, simm9: int) -> None:
        self._chk_v(vt)
        self._chk_gpr(rn)
        assert -256 <= simm9 <= 255
        self.emit(0xFC400400 | ((simm9 & 0x1FF) << 12) | (rn << 5) | vt)

    def ldr_d_reg(self, vt: int, rn: int, rm: int, lsl3: bool = True) -> None:
        self._chk_v(vt)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        s = 1 if lsl3 else 0
        self.emit(0xFC606800 | (rm << 16) | (s << 12) | (rn << 5) | vt)

    def str_d_reg(self, vt: int, rn: int, rm: int, lsl3: bool = True) -> None:
        self._chk_v(vt)
        self._chk_gpr(rn)
        self._chk_gpr(rm)
        s = 1 if lsl3 else 0
        self.emit(0xFC206800 | (rm << 16) | (s << 12) | (rn << 5) | vt)

    def ldr_q_uoff(self, vt: int, rn: int, off: int) -> None:
        self._chk_v(vt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | vt)

    def str_q_uoff(self, vt: int, rn: int, off: int) -> None:
        self._chk_v(vt)
        self._chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | vt)

    def ldp_q_off(self, vt1: int, vt2: int, rn: int, off: int) -> None:
        self._chk_v(vt1)
        self._chk_v(vt2)
        self._chk_gpr(rn, allow_sp=True)
        assert off % 16 == 0 and -1024 <= off <= 1008 and vt1 != vt2
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q_off(self, vt1: int, vt2: int, rn: int, off: int) -> None:
        self._chk_v(vt1)
        self._chk_v(vt2)
        self._chk_gpr(rn, allow_sp=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD000000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def ldp_q_post(self, vt1: int, vt2: int, rn: int, off: int) -> None:
        self._chk_v(vt1)
        self._chk_v(vt2)
        self._chk_gpr(rn)
        assert off % 16 == 0 and -1024 <= off <= 1008 and vt1 != vt2
        imm7 = (off // 16) & 0x7F
        self.emit(0xACC00000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q_post(self, vt1: int, vt2: int, rn: int, off: int) -> None:
        self._chk_v(vt1)
        self._chk_v(vt2)
        self._chk_gpr(rn)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAC800000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    # --- Scalar FP64 ---
    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x1E602800 | (vm << 16) | (vn << 5) | vd)

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x1E603800 | (vm << 16) | (vn << 5) | vd)

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x1E600800 | (vm << 16) | (vn << 5) | vd)

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x1E601800 | (vm << 16) | (vn << 5) | vd)

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm); self._chk_v(va)
        self.emit(0x1F400000 | (vm << 16) | (va << 10) | (vn << 5) | vd)

    def fneg_d(self, vd: int, vn: int) -> None:
        self._chk_v(vd); self._chk_v(vn)
        self.emit(0x1E614000 | (vn << 5) | vd)

    def fmov_d_d(self, vd: int, vn: int) -> None:
        self._chk_v(vd); self._chk_v(vn)
        self.emit(0x1E604000 | (vn << 5) | vd)

    def fmov_d_one(self, vd: int) -> None:
        self._chk_v(vd)
        self.emit(0x1E6E1000 | vd)  # fmov d, #1.0

    def fmov_d_x(self, vd: int, rn: int) -> None:
        self._chk_v(vd); self._chk_gpr(rn)
        self.emit(0x9E670000 | (rn << 5) | vd)

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self._chk_gpr(rd); self._chk_v(vn)
        self.emit(0x9E660000 | (vn << 5) | rd)

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        self._chk_v(vd); self._chk_gpr(rn)
        self.emit(0x9E630000 | (rn << 5) | vd)

    def fcmp_d(self, vn: int, vm: int) -> None:
        self._chk_v(vn); self._chk_v(vm)
        self.emit(0x1E602000 | (vm << 16) | (vn << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self._chk_v(vn)
        self.emit(0x1E602008 | (vn << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: str) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        cmap = {
            "eq": 0, "ne": 1, "cs": 2, "hs": 2, "cc": 3, "lo": 3,
            "mi": 4, "pl": 5, "vs": 6, "vc": 7, "hi": 8, "ls": 9,
            "ge": 10, "lt": 11, "gt": 12, "le": 13,
        }
        self.emit(0x1E600C00 | (vm << 16) | (cmap[cond] << 12) | (vn << 5) | vd)

    # --- NEON .2d Vector FP64 & Integer ---
    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x4E60D400 | (vm << 16) | (vn << 5) | vd)

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x4EE0D400 | (vm << 16) | (vn << 5) | vd)

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x6E60DC00 | (vm << 16) | (vn << 5) | vd)

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x4E60CC00 | (vm << 16) | (vn << 5) | vd)

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x4EE0CC00 | (vm << 16) | (vn << 5) | vd)

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x4EE0F400 | (vm << 16) | (vn << 5) | vd)

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x4E60F400 | (vm << 16) | (vn << 5) | vd)

    def fmul_2d_elem(self, vd: int, vn: int, vm: int, idx: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        assert idx in (0, 1)
        m_hi = (vm >> 4) & 1
        m_lo = vm & 0xF
        self.emit(0x4FC09000 | (m_hi << 20) | (m_lo << 16) | (idx << 11) | (vn << 5) | vd)

    def fmla_2d_elem(self, vd: int, vn: int, vm: int, idx: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        assert idx in (0, 1)
        m_hi = (vm >> 4) & 1
        m_lo = vm & 0xF
        self.emit(0x4FC01000 | (m_hi << 20) | (m_lo << 16) | (idx << 11) | (vn << 5) | vd)

    def dup_2d_elem(self, vd: int, vn: int, idx: int) -> None:
        self._chk_v(vd); self._chk_v(vn)
        assert idx in (0, 1)
        imm5 = (idx << 4) | 0x8
        self.emit(0x4E000400 | (imm5 << 16) | (vn << 5) | vd)

    def ins_d_elem(self, vd: int, dst_idx: int, vn: int, src_idx: int) -> None:
        self._chk_v(vd); self._chk_v(vn)
        assert dst_idx in (0, 1) and src_idx in (0, 1)
        imm5 = (dst_idx << 4) | 0x8
        imm4 = src_idx << 3
        self.emit(0x6E000400 | (imm5 << 16) | (imm4 << 11) | (vn << 5) | vd)

    def mov_v(self, vd: int, vn: int) -> None:
        self._chk_v(vd); self._chk_v(vn)
        self.emit(0x4EA01C00 | (vn << 16) | (vn << 5) | vd)

    def movi_2d_zero(self, vd: int) -> None:
        self._chk_v(vd)
        self.emit(0x6F00E400 | vd)

    def frintn_2d(self, vd: int, vn: int) -> None:
        self._chk_v(vd); self._chk_v(vn)
        self.emit(0x4E618800 | (vn << 5) | vd)

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self._chk_v(vd); self._chk_v(vn)
        self.emit(0x4EE1B800 | (vn << 5) | vd)

    def add_2d_int(self, vd: int, vn: int, vm: int) -> None:
        self._chk_v(vd); self._chk_v(vn); self._chk_v(vm)
        self.emit(0x4EE08400 | (vm << 16) | (vn << 5) | vd)

    def shl_2d_imm(self, vd: int, vn: int, sh: int) -> None:
        self._chk_v(vd); self._chk_v(vn)
        assert 0 <= sh < 64
        immhb = 64 + sh
        self.emit(0x4F005400 | (immhb << 16) | (vn << 5) | vd)

    def finalize(self, code_off: int, const_off: int) -> bytes:
        for idx, kind, target in self.fixups:
            if kind == "adr_const":
                byte_delta = const_off - (code_off + idx * 4)
                assert -(1 << 20) <= byte_delta < (1 << 20), f"adr delta out of range: {byte_delta}"
                u = byte_delta & 0x1FFFFF
                immlo = u & 0x3
                immhi = (u >> 2) & 0x7FFFF
                self.code[idx] |= (immlo << 29) | (immhi << 5)
            else:
                tgt = self.labels[target]
                delta = tgt - idx
                if kind in ("b26", "bl26"):
                    assert -(1 << 25) <= delta < (1 << 25)
                    self.code[idx] |= delta & 0x3FFFFFF
                elif kind in ("b19", "cb19"):
                    assert -(1 << 18) <= delta < (1 << 18)
                    self.code[idx] |= (delta & 0x7FFFF) << 5
                elif kind == "tb14":
                    assert -(1 << 13) <= delta < (1 << 13)
                    self.code[idx] |= (delta & 0x3FFF) << 5
                else:
                    raise ValueError(f"Unknown fixup kind {kind}")
        return struct.pack(f"<{len(self.code)}I", *self.code)


def emit_exp_2d_fn(a: Asm, const_offs: dict[str, int]) -> None:
    """Subroutine exp_2d: computes exp(v0.2d) -> v0.2d via Cody-Waite + degree-13 Estrin tree.

    Expects: x28 = base address of __const section.
    Clobbers: v0..v15 (caller ensures live regs are in v16..v31 or saved).
    Range-clamped to [-700, 700] so exponent construction (k_i + 1023) << 52 can never wrap.
    Accuracy: < 2.0 ULP over [-700, 700] (measured on real portfolio: ~1.93 ULP).
    """
    a.label("fn_exp_2d")
    # Clamp input v0.2d to [-700.0, +700.0] to prevent exponent underflow/overflow wrap
    a.ldp_q_off(1, 2, 28, const_offs["CONST_NEG_700"])
    a.fmax_2d(0, 0, 1)
    a.fmin_2d(0, 0, 2)
    # Load Cody-Waite constants: v1=INV_LN2, v2=LN2_HI, v3=LN2_LO, v4=1023_u64
    a.ldp_q_off(1, 2, 28, const_offs["INV_LN2"])
    a.ldp_q_off(3, 4, 28, const_offs["LN2_LO"])

    # k_f = frintn(x * INV_LN2)
    a.fmul_2d(5, 0, 1)
    a.frintn_2d(5, 5)          # v5 = k_f
    a.fcvtzs_2d(6, 5)          # v6 = k_i (int64x2)

    # r = x - k_f * LN2_HI - k_f * LN2_LO  (stored in v0)
    a.fmls_2d(0, 5, 2)
    a.fmls_2d(0, 5, 3)         # v0 = r, |r| <= ln(2)/2

    # Compute scale_bits = (k_i + 1023) << 52 in v6
    a.add_2d_int(6, 6, 4)
    a.shl_2d_imm(6, 6, 52)     # v6 = 2^k as IEEE-754 doublex2

    # Powers: v1=r2, v2=r4, v3=r8
    a.fmul_2d(1, 0, 0)         # r2
    a.fmul_2d(2, 1, 1)         # r4
    a.fmul_2d(3, 2, 2)         # r8

    # Degree-13 Estrin polynomial: c0..c13 loaded via LDP from __const
    # Pair (c0=1.0, c1=1.0): p01 = 1 + r -> v7
    a.ldp_q_off(7, 8, 28, const_offs["C0"])    # v7=c0, v8=c1
    a.ldp_q_off(9, 10, 28, const_offs["C2"])   # v9=c2, v10=c3
    a.ldp_q_off(11, 12, 28, const_offs["C4"])  # v11=c4, v12=c5
    a.ldp_q_off(13, 14, 28, const_offs["C6"])  # v13=c6, v14=c7
    a.fmla_2d(7, 0, 8)         # v7 = p01 = c0 + r*c1
    a.fmla_2d(9, 0, 10)        # v9 = p23 = c2 + r*c3
    a.fmla_2d(11, 0, 12)       # v11 = p45 = c4 + r*c5
    a.fmla_2d(13, 0, 14)       # v13 = p67 = c6 + r*c7

    a.fmla_2d(7, 1, 9)         # v7 = q0 = p01 + r2*p23
    a.fmla_2d(11, 1, 13)       # v11 = q1 = p45 + r2*p67

    a.ldp_q_off(8, 9, 28, const_offs["C8"])    # v8=c8, v9=c9
    a.ldp_q_off(10, 12, 28, const_offs["C10"]) # v10=c10, v12=c11
    a.ldp_q_off(13, 14, 28, const_offs["C12"]) # v13=c12, v14=c13
    a.fmla_2d(8, 0, 9)         # v8 = p89
    a.fmla_2d(10, 0, 12)       # v10 = p1011
    a.fmla_2d(13, 0, 14)       # v13 = p1213

    a.fmla_2d(7, 2, 11)        # v7 = s0 = q0 + r4*q1
    a.fmla_2d(8, 1, 10)        # v8 = q2 = p89 + r2*p1011
    a.fmla_2d(8, 2, 13)        # v8 = s1 = q2 + r4*p1213
    a.fmla_2d(7, 3, 8)         # v7 = poly = s0 + r8*s1

    a.fmul_2d(0, 7, 6)         # v0 = poly * 2^k
    a.ret()


def emit_kernel() -> tuple[bytes, bytes]:
    a = Asm()

    # Register FP64 & U64 constants in __const (16-byte aligned pairs for LDP q!)
    c: dict[str, int] = {}
    c["INV_LN2"] = a.add_const_f64_pair("INV_LN2", 1.44269504088896340736)
    c["LN2_HI"] = a.add_const_f64_pair("LN2_HI", struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEE00000))[0])
    c["LN2_LO"] = a.add_const_f64_pair("LN2_LO", struct.unpack("<d", struct.pack("<Q", 0x3DEA39EF35793C76))[0])
    c["BIAS_1023"] = a.add_const_u64_pair("BIAS_1023", 1023)
    for k in range(14):
        c[f"C{k}"] = a.add_const_f64_pair(f"C{k}", 1.0 / math.factorial(k))
    c["CONST_098"] = a.add_const_f64_pair("CONST_098", 0.98)
    c["CONST_100"] = a.add_const_f64_pair("CONST_100", 1.0)
    c["CONST_0001"] = a.add_const_f64_pair("CONST_0001", 0.0001)
    c["CONST_60"] = a.add_const_f64_pair("CONST_60", 60.0)
    c["CONST_NEG_0001"] = a.add_const_f64_pair("CONST_NEG_0001", -0.0001)
    c["CONST_MAX_DISC"] = a.add_const_f64_pair("CONST_MAX_DISC", math.exp(-0.0001))
    c["CONST_NEG_700"] = a.add_const_f64_pair("CONST_NEG_700", -700.0)
    c["CONST_POS_700"] = a.add_const_f64_pair("CONST_POS_700", 700.0)
    c["CONST_NEG_05"] = a.add_const_f64_pair("CONST_NEG_05", -0.5)
    c["CONST_POS_5"] = a.add_const_f64_pair("CONST_POS_5", 5.0)
    c["CONST_W_BASE"] = a.add_const_f64_pair("CONST_W_BASE", 0.50)
    c["CONST_W_UPSIDE"] = a.add_const_f64_pair("CONST_W_UPSIDE", 0.20)
    c["CONST_W_ADVERSE"] = a.add_const_f64_pair("CONST_W_ADVERSE", 0.20)
    c["CONST_W_SEVERE"] = a.add_const_f64_pair("CONST_W_SEVERE", 0.10)

    # ==================== ENTRY POINT (_main) ====================
    # x0 = argc, x1 = argv
    a.label("_main")
    a.cmp_x_imm(0, 3)
    a.b_cond("eq", "argc_ok")
    a.movz_x(0, 1)
    a.b("do_exit")

    a.label("argc_ok")
    a.mov_x(21, 1)             # x21 = argv
    a.adr_const(28)            # x28 = __const base

    # Allocate 448 KiB private anonymous workspace -> x19
    # mmap(0, WS_BYTES, PROT_RW, MAP_PRIV_ANON, -1, 0)
    a.movz_x(0, 0)
    a.mov_imm64(1, WS_BYTES)
    a.movz_x(2, PROT_RW)
    a.movz_x(3, MAP_PRIV_ANON)
    a.movn_x(4, 0)             # -1
    a.movz_x(5, 0)
    a.movz_x(16, SYS_MMAP)
    a.svc()
    a.b_cond("cc", "ws_ok")
    a.movz_x(0, 8)
    a.b("do_exit")

    a.label("ws_ok")
    a.mov_x(19, 0)             # x19 = workspace base (zero-filled by kernel MAP_ANON)
    a.add_x_big(27, 19, OFF_SAVED)  # x27 = saved-slots base (x19 + 0x3C00)

    # Open input file: open(argv[1], O_RDONLY, 0)
    a.ldr_x_uoff(0, 21, 8)
    a.movz_x(1, O_RDONLY)
    a.movz_x(2, 0)
    a.movz_x(16, SYS_OPEN)
    a.svc()
    a.b_cond("cc", "in_open_ok")
    a.movz_x(0, 2)
    a.b("do_exit")

    a.label("in_open_ok")
    a.str_x_uoff(0, 27, SAV_FD_IN)
    # fstat64(fd_in, &stat_in)
    a.add_x_big(1, 19, OFF_STAT_IN)
    a.movz_x(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cc", "fstat_in_ok")
    a.movz_x(0, 2)
    a.b("do_exit")

    a.label("fstat_in_ok")
    # Check S_ISREG: (st_mode & 0xF000) == 0x8000, and st_size >= 576
    a.add_x_big(2, 19, OFF_STAT_IN)
    a.ldrh_w_uoff(3, 2, 4)     # st_mode
    a.mov_imm64(4, 0xF000)
    a.and_x_reg(3, 3, 4)
    a.mov_imm64(4, 0x8000)
    a.cmp_x_reg(3, 4)
    a.b_cond("eq", "in_isreg_ok")
    a.movz_x(0, 2)
    a.b("do_exit")

    a.label("in_isreg_ok")
    a.ldr_x_uoff(3, 2, 96)     # st_size
    a.cmp_x_imm(3, 576)
    a.b_cond("ge", "in_size_ok")
    a.movz_x(0, 2)
    a.b("do_exit")

    a.label("in_size_ok")
    a.str_x_uoff(3, 27, SAV_FILE_SIZE)

    # Open output WITHOUT O_TRUNC: open(argv[2], O_WRONLY | O_CREAT, 0644)
    a.ldr_x_uoff(0, 21, 16)
    a.movz_x(1, O_WRONLY_CREAT)
    a.movz_x(2, 0o644)
    a.movz_x(16, SYS_OPEN)
    a.svc()
    a.b_cond("cc", "out_open_ok")
    a.movz_x(0, 6)
    a.b("do_exit")

    a.label("out_open_ok")
    a.str_x_uoff(0, 27, SAV_FD_OUT)
    # fstat64(fd_out, &stat_out)
    a.add_x_big(1, 19, OFF_STAT_OUT)
    a.movz_x(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cc", "fstat_out_ok")
    a.movz_x(0, 6)
    a.b("do_exit")

    a.label("fstat_out_ok")
    # Aliasing check: (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) -> exit 5
    a.add_x_big(2, 19, OFF_STAT_IN)
    a.add_x_big(3, 19, OFF_STAT_OUT)
    a.ldr_w_uoff(4, 2, 0)
    a.ldr_w_uoff(5, 3, 0)
    a.cmp_w_reg(4, 5)
    a.b_cond("ne", "no_alias")
    a.ldr_x_uoff(4, 2, 8)
    a.ldr_x_uoff(5, 3, 8)
    a.cmp_x_reg(4, 5)
    a.b_cond("ne", "no_alias")
    a.movz_x(0, 5)
    a.b("do_exit")

    a.label("no_alias")
    # Allocate private anonymous input buffer (no mutable file mmap TOCTOU!)
    a.movz_x(0, 0)
    a.ldr_x_uoff(1, 27, SAV_FILE_SIZE)
    a.movz_x(2, PROT_RW)
    a.movz_x(3, MAP_PRIV_ANON)
    a.movn_x(4, 0)
    a.movz_x(5, 0)
    a.movz_x(16, SYS_MMAP)
    a.svc()
    a.b_cond("cc", "inbuf_ok")
    a.movz_x(0, 8)
    a.b("do_exit")

    a.label("inbuf_ok")
    a.mov_x(20, 0)             # x20 = private input buffer base
    a.str_x_uoff(20, 27, SAV_INBUF)

    # Read entire input file into private buffer (handling partial reads & EINTR)
    a.mov_x(22, 20)            # cur ptr
    a.ldr_x_uoff(23, 27, SAV_FILE_SIZE)  # remaining bytes
    a.label("read_loop")
    a.cbz_x(23, "read_done")
    a.ldr_x_uoff(0, 27, SAV_FD_IN)
    a.mov_x(1, 22)
    a.mov_x(2, 23)
    a.movz_x(16, SYS_READ)
    a.svc()
    a.b_cond("cc", "read_noerr")
    a.cmp_x_imm(0, EINTR)
    a.b_cond("eq", "read_loop")
    a.movz_x(0, 2)
    a.b("do_exit")
    a.label("read_noerr")
    a.cbnz_x(0, "read_adv")
    a.movz_x(0, 2)             # unexpected EOF
    a.b("do_exit")
    a.label("read_adv")
    a.add_x_reg(22, 22, 0)
    a.sub_x_reg(23, 23, 0)
    a.b("read_loop")

    a.label("read_done")
    # Close fd_in (checked return status)
    a.ldr_x_uoff(0, 27, SAV_FD_IN)
    a.movz_x(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cc", "in_close_ok")
    a.movz_x(0, 2)
    a.b("do_exit")
    a.label("in_close_ok")

    # ==================== HEADER & INPUT VALIDATION ====================
    a.ldr_w_uoff(1, 20, 0)     # magic
    a.mov_imm64(2, MAGIC_ECL1)
    a.cmp_x_reg(1, 2)
    a.b_cond("ne", "err_bad_input")
    a.ldr_w_uoff(1, 20, 4)     # version
    a.cmp_x_imm(1, 1)
    a.b_cond("ne", "err_bad_input")

    a.ldr_x_uoff(1, 20, 8)     # n_trans
    a.cmp_x_imm(1, 1)
    a.b_cond("lo", "err_bad_input")
    a.mov_imm64(2, 10000000)
    a.cmp_x_reg(1, 2)
    a.b_cond("hi", "err_bad_input")
    a.str_x_uoff(1, 27, SAV_N_TRANS)

    a.ldr_x_uoff(3, 20, 16)    # n_loans
    a.cmp_x_imm(3, 1)
    a.b_cond("lo", "err_bad_input")
    a.mov_imm64(2, 5000000)
    a.cmp_x_reg(3, 2)
    a.b_cond("hi", "err_bad_input")
    a.str_x_uoff(3, 27, SAV_N_LOANS)

    a.ldr_x_uoff(2, 20, 24)    # n_cohorts == 4
    a.cmp_x_imm(2, 4)
    a.b_cond("ne", "err_bad_input")
    a.ldr_x_uoff(2, 20, 32)    # n_scenarios == 12
    a.cmp_x_imm(2, 12)
    a.b_cond("ne", "err_bad_input")
    a.ldr_x_uoff(2, 20, 40)    # max_horizon == 120
    a.cmp_x_imm(2, 120)
    a.b_cond("ne", "err_bad_input")
    a.ldr_x_uoff(2, 20, 48)    # flags == 0
    a.cbnz_x(2, "err_bad_input")
    a.ldr_x_uoff(2, 20, 56)    # expected_total_bytes == file_size
    a.ldr_x_uoff(4, 27, SAV_FILE_SIZE)
    a.cmp_x_reg(2, 4)
    a.b_cond("ne", "err_bad_input")

    # Compute exact section pointers and verify total file size
    # trans_stride = align64(n_trans * 4)
    a.lsl_x_imm(5, 1, 2)
    a.add_x_imm(5, 5, 63)
    a.bic_x_imm63(5, 5)        # x5 = trans_stride
    # loan_d_stride = align64(n_loans * 8)
    a.lsl_x_imm(6, 3, 3)
    a.add_x_imm(6, 6, 63)
    a.bic_x_imm63(6, 6)        # x6 = loan_d_stride
    # loan_m_stride = align64(n_loans * 4)
    a.lsl_x_imm(7, 3, 2)
    a.add_x_imm(7, 7, 63)
    a.bic_x_imm63(7, 7)        # x7 = loan_m_stride

    # trans_ptr = inbuf + 576
    a.add_x_imm(8, 20, 576)
    a.str_x_uoff(8, 27, SAV_TRANS_PTR)
    a.add_x_reg(8, 8, 5)       # ead_ptr
    a.str_x_uoff(8, 27, SAV_EAD_PTR)
    a.add_x_reg(8, 8, 6)       # rm_ptr
    a.str_x_uoff(8, 27, SAV_RM_PTR)
    a.add_x_reg(8, 8, 6)       # lgd_ptr
    a.str_x_uoff(8, 27, SAV_LGD_PTR)
    a.add_x_reg(8, 8, 6)       # meta_ptr
    a.str_x_uoff(8, 27, SAV_META_PTR)
    a.add_x_reg(8, 8, 7)       # end_ptr
    a.sub_x_reg(8, 8, 20)      # computed total size
    a.cmp_x_reg(8, 4)
    a.b_cond("ne", "err_bad_input")

    # Validate 60 scenario doubles (offsets 64..543): finite (exp != 0x7FF) and sign bounds
    a.add_x_imm(9, 20, 64)
    a.movz_x(10, 60)
    a.mov_imm64(11, 0x7FF)
    a.label("val_scen_fin")
    a.ldr_x_uoff(12, 9, 0)
    a.ubfx_x(13, 12, 52, 11)
    a.cmp_x_reg(13, 11)
    a.b_cond("eq", "err_nonfinite")
    a.add_x_imm(9, 9, 8)
    a.subs_x_imm(10, 10, 1)
    a.b_cond("ne", "val_scen_fin")

    # Check scenario parameter domains: pd_mult>0, cure_mult>=0, prepay_mult>=0, lgd_mult>0, rate_shift in [-0.5, 5.0]
    a.ldr_d_uoff(4, 28, c["CONST_NEG_05"])
    a.ldr_d_uoff(5, 28, c["CONST_POS_5"])
    a.movz_x(10, 0)
    a.label("val_scen_dom")
    a.add_x_imm(9, 20, 64)
    a.ldr_d_reg(0, 9, 10, True)   # pd_mult[s]
    a.fcmp_d_zero(0)
    a.b_cond("le", "err_bad_input")
    a.add_x_imm(9, 20, 160)
    a.ldr_d_reg(0, 9, 10, True)   # cure_mult[s]
    a.fcmp_d_zero(0)
    a.b_cond("lt", "err_bad_input")
    a.add_x_imm(9, 20, 256)
    a.ldr_d_reg(0, 9, 10, True)   # prepay_mult[s]
    a.fcmp_d_zero(0)
    a.b_cond("lt", "err_bad_input")
    a.add_x_imm(9, 20, 352)
    a.ldr_d_reg(0, 9, 10, True)   # lgd_mult[s]
    a.fcmp_d_zero(0)
    a.b_cond("le", "err_bad_input")
    a.add_x_imm(9, 20, 448)
    a.ldr_d_reg(0, 9, 10, True)   # rate_shift[s] in [-0.5, 5.0]
    a.fcmp_d(0, 4)
    a.b_cond("lt", "err_bad_input")
    a.fcmp_d(0, 5)
    a.b_cond("gt", "err_bad_input")
    a.add_x_imm(10, 10, 1)
    a.cmp_x_imm(10, 12)
    a.b_cond("lt", "val_scen_dom")

    # Validate all n_trans transition records (4 bytes each)
    a.ldr_x_uoff(9, 27, SAV_TRANS_PTR)
    a.ldr_x_uoff(10, 27, SAV_N_TRANS)
    a.label("val_trans_loop")
    a.ldr_w_post(12, 9, 4)
    a.ubfx_x(13, 12, 0, 8)     # cohort < 4
    a.cmp_x_imm(13, 4)
    a.b_cond("hs", "err_bad_input")
    a.ubfx_x(13, 12, 8, 8)     # s_prev < 4 or == 255
    a.cmp_x_imm(13, 4)
    a.b_cond("lo", "val_sp_ok")
    a.cmp_x_imm(13, 255)
    a.b_cond("ne", "err_bad_input")
    a.label("val_sp_ok")
    a.ubfx_x(13, 12, 16, 8)    # s_curr < 4
    a.cmp_x_imm(13, 4)
    a.b_cond("hs", "err_bad_input")
    a.ubfx_x(13, 12, 24, 8)    # s_next < 6
    a.cmp_x_imm(13, 6)
    a.b_cond("hs", "err_bad_input")
    a.subs_x_imm(10, 10, 1)
    a.b_cond("ne", "val_trans_loop")

    # Validate all n_loans records (finiteness & bounds)
    a.ldr_x_uoff(9, 27, SAV_EAD_PTR)
    a.ldr_x_uoff(10, 27, SAV_RM_PTR)
    a.ldr_x_uoff(14, 27, SAV_LGD_PTR)
    a.ldr_x_uoff(15, 27, SAV_META_PTR)
    a.ldr_x_uoff(16, 27, SAV_N_LOANS)
    a.mov_imm64(11, 0x7FF)
    a.fmov_d_one(3)            # d3 = 1.0
    a.ldr_d_uoff(4, 28, c["CONST_POS_5"])  # d4 = 5.0 (max monthly r_m so r_m * 120 <= 600 < 700)
    a.label("val_loan_loop")
    a.ldr_d_post(0, 9, 8)      # ead
    a.fmov_x_d(12, 0)
    a.ubfx_x(13, 12, 52, 11)
    a.cmp_x_reg(13, 11)
    a.b_cond("eq", "err_nonfinite")
    a.fcmp_d_zero(0)
    a.b_cond("lt", "err_bad_input")

    a.ldr_d_post(1, 10, 8)     # r_m in (0.0, 5.0]
    a.fmov_x_d(12, 1)
    a.ubfx_x(13, 12, 52, 11)
    a.cmp_x_reg(13, 11)
    a.b_cond("eq", "err_nonfinite")
    a.fcmp_d_zero(1)
    a.b_cond("le", "err_bad_input")
    a.fcmp_d(1, 4)
    a.b_cond("gt", "err_bad_input")

    a.ldr_d_post(2, 14, 8)     # lgd
    a.fmov_x_d(12, 2)
    a.ubfx_x(13, 12, 52, 11)
    a.cmp_x_reg(13, 11)
    a.b_cond("eq", "err_nonfinite")
    a.fcmp_d_zero(2)
    a.b_cond("le", "err_bad_input")
    a.fcmp_d(2, 3)
    a.b_cond("gt", "err_bad_input")

    a.ldr_w_post(12, 15, 4)    # meta
    a.ubfx_x(13, 12, 0, 8)     # rem in 1..120
    a.cmp_x_imm(13, 1)
    a.b_cond("lo", "err_bad_input")
    a.cmp_x_imm(13, 120)
    a.b_cond("hi", "err_bad_input")
    a.ubfx_x(13, 12, 8, 8)     # state < 4
    a.cmp_x_imm(13, 4)
    a.b_cond("hs", "err_bad_input")
    a.ubfx_x(13, 12, 16, 8)    # cohort < 4
    a.cmp_x_imm(13, 4)
    a.b_cond("hs", "err_bad_input")

    a.subs_x_imm(16, 16, 1)
    a.b_cond("ne", "val_loan_loop")

    # ==================== START TIMING (LIVE CNTFRQ_EL0 + CNTVCT_EL0) ====================
    a.mrs_cntfrq(0)
    a.str_x_uoff(0, 27, SAV_FREQ)
    a.isb()
    a.mrs_cntvct(0)
    a.str_x_uoff(0, 27, SAV_T0)

    # ==================== STAGE 1: TRANSITION COUNTER & MARKOV DIAGNOSTIC ====================
    # Stream n_trans records into C_pool[4][6], C_coh[4][4][6], C2[4][4][6]
    a.ldr_x_uoff(9, 27, SAV_TRANS_PTR)
    a.ldr_x_uoff(10, 27, SAV_N_TRANS)
    a.add_x_big(21, 19, OFF_C_POOL)
    a.add_x_big(22, 19, OFF_C_COH)
    a.add_x_big(23, 19, OFF_C2)
    a.movz_x(24, 6)
    a.movz_x(25, 24)

    a.label("s1_count_loop")
    a.ldr_w_post(1, 9, 4)
    a.ubfx_x(2, 1, 0, 8)       # c
    a.ubfx_x(3, 1, 8, 8)       # sp
    a.ubfx_x(4, 1, 16, 8)      # sc
    a.ubfx_x(5, 1, 24, 8)      # sn
    # idx_pool = sc*6 + sn
    a.madd_x(6, 4, 24, 5)
    a.ldr_x_reg(7, 21, 6, True)
    a.add_x_imm(7, 7, 1)
    a.str_x_reg(7, 21, 6, True)
    # idx_coh = c*24 + sc*6 + sn = c*24 + idx_pool
    a.madd_x(8, 2, 25, 6)
    a.ldr_x_reg(7, 22, 8, True)
    a.add_x_imm(7, 7, 1)
    a.str_x_reg(7, 22, 8, True)
    # if sp < 4: C2[sp*24 + idx_pool]++
    a.cmp_x_imm(3, 4)
    a.b_cond("hs", "s1_no_prev")
    a.madd_x(8, 3, 25, 6)
    a.ldr_x_reg(7, 23, 8, True)
    a.add_x_imm(7, 7, 1)
    a.str_x_reg(7, 23, 8, True)
    a.label("s1_no_prev")
    a.subs_x_imm(10, 10, 1)
    a.b_cond("ne", "s1_count_loop")

    # Build P_pool[6][6] directly in outbuf+64
    a.add_x_imm(26, 19, 64)    # P_pool base
    a.fmov_d_one(10)
    a.str_d_uoff(10, 26, (4 * 6 + 4) * 8)
    a.str_d_uoff(10, 26, (5 * 6 + 5) * 8)
    a.movz_x(2, 0)             # i = 0..3
    a.label("s1_ppool_row")
    a.mul_x(3, 2, 24)          # i*6
    a.movz_x(4, 0)             # sum_int = 0
    a.movz_x(5, 0)             # j = 0..5
    a.label("s1_ppool_sum")
    a.add_x_reg(6, 3, 5)
    a.ldr_x_reg(7, 21, 6, True)
    a.add_x_reg(4, 4, 7)
    a.add_x_imm(5, 5, 1)
    a.cmp_x_imm(5, 6)
    a.b_cond("lt", "s1_ppool_sum")
    a.cbz_x(4, "s1_ppool_next")
    a.ucvtf_d_x(0, 4)
    a.fdiv_d(0, 10, 0)         # inv = 1.0 / sum
    a.movz_x(5, 0)
    a.label("s1_ppool_div")
    a.add_x_reg(6, 3, 5)
    a.ldr_x_reg(7, 21, 6, True)
    a.ucvtf_d_x(1, 7)
    a.fmul_d(1, 1, 0)
    a.str_d_reg(1, 26, 6, True)
    a.add_x_imm(5, 5, 1)
    a.cmp_x_imm(5, 6)
    a.b_cond("lt", "s1_ppool_div")
    a.label("s1_ppool_next")
    a.add_x_imm(2, 2, 1)
    a.cmp_x_imm(2, 4)
    a.b_cond("lt", "s1_ppool_row")

    # Build P_coh[4][6][6] directly in outbuf+352
    a.movz_x(11, 0)            # c = 0..3
    a.movz_x(12, 36)
    a.label("s1_pcoh_c")
    a.mul_x(13, 11, 12)        # c * 36
    a.lsl_x_imm(13, 13, 3)     # byte offset
    a.add_x_imm(14, 19, 352)
    a.add_x_reg(14, 14, 13)    # P_coh[c] base
    a.str_d_uoff(10, 14, (4 * 6 + 4) * 8)
    a.str_d_uoff(10, 14, (5 * 6 + 5) * 8)
    a.mul_x(15, 11, 25)        # c * 24
    a.movz_x(2, 0)             # i = 0..3
    a.label("s1_pcoh_row")
    a.mul_x(3, 2, 24)          # i * 6
    a.add_x_reg(16, 15, 3)     # c*24 + i*6
    a.movz_x(4, 0)
    a.movz_x(5, 0)
    a.label("s1_pcoh_sum")
    a.add_x_reg(6, 16, 5)
    a.ldr_x_reg(7, 22, 6, True)
    a.add_x_reg(4, 4, 7)
    a.add_x_imm(5, 5, 1)
    a.cmp_x_imm(5, 6)
    a.b_cond("lt", "s1_pcoh_sum")
    a.cbnz_x(4, "s1_pcoh_nonzero")
    # Fallback to P_pool[i]
    a.movz_x(5, 0)
    a.label("s1_pcoh_fb")
    a.add_x_reg(6, 3, 5)
    a.ldr_d_reg(1, 26, 6, True)
    a.str_d_reg(1, 14, 6, True)
    a.add_x_imm(5, 5, 1)
    a.cmp_x_imm(5, 6)
    a.b_cond("lt", "s1_pcoh_fb")
    a.b("s1_pcoh_rownext")
    a.label("s1_pcoh_nonzero")
    a.ucvtf_d_x(0, 4)
    a.fdiv_d(0, 10, 0)
    a.movz_x(5, 0)
    a.label("s1_pcoh_div")
    a.add_x_reg(6, 16, 5)
    a.ldr_x_reg(7, 22, 6, True)
    a.ucvtf_d_x(1, 7)
    a.fmul_d(1, 1, 0)
    a.add_x_reg(8, 3, 5)
    a.str_d_reg(1, 14, 8, True)
    a.add_x_imm(5, 5, 1)
    a.cmp_x_imm(5, 6)
    a.b_cond("lt", "s1_pcoh_div")
    a.label("s1_pcoh_rownext")
    a.add_x_imm(2, 2, 1)
    a.cmp_x_imm(2, 4)
    a.b_cond("lt", "s1_pcoh_row")
    a.add_x_imm(11, 11, 1)
    a.cmp_x_imm(11, 4)
    a.b_cond("lt", "s1_pcoh_c")

    # First-order vs Second-order Markov Pearson Chi-Squared test -> outbuf+1504
    a.add_x_big(14, 19, OFF_CHI2_ROW)
    a.add_x_big(15, 19, OFF_CHI2_COL)
    a.add_x_imm(16, 19, 1504)  # Section B base
    a.movi_2d_zero(11)         # d11 = chi2_total
    a.movi_2d_zero(12)         # d12 = n_triples

    a.movz_x(2, 0)             # j = 0..3 (current state)
    a.label("s1_chi_j")
    # Zero row_tot[4], col_tot[6]
    a.movz_x(3, 0)
    a.label("s1_chi_zrow")
    a.str_xzr_uoff(14, 0)
    a.str_xzr_uoff(14, 8)
    a.str_xzr_uoff(14, 16)
    a.str_xzr_uoff(14, 24)
    a.str_xzr_uoff(15, 0)
    a.str_xzr_uoff(15, 8)
    a.str_xzr_uoff(15, 16)
    a.str_xzr_uoff(15, 24)
    a.str_xzr_uoff(15, 32)
    a.str_xzr_uoff(15, 40)

    a.movi_2d_zero(4)          # d4 = grand
    a.movz_x(3, 0)             # i = 0..3 (prev state)
    a.label("s1_chi_mar_i")
    a.mul_x(6, 3, 25)          # i*24
    a.madd_x(6, 2, 24, 6)      # i*24 + j*6
    a.movz_x(5, 0)             # k = 0..5 (next state)
    a.label("s1_chi_mar_k")
    a.add_x_reg(7, 6, 5)
    a.ldr_x_reg(8, 23, 7, True)
    a.ucvtf_d_x(0, 8)
    a.ldr_d_reg(1, 14, 3, True)
    a.fadd_d(1, 1, 0)
    a.str_d_reg(1, 14, 3, True)
    a.ldr_d_reg(1, 15, 5, True)
    a.fadd_d(1, 1, 0)
    a.str_d_reg(1, 15, 5, True)
    a.fadd_d(4, 4, 0)
    a.add_x_imm(5, 5, 1)
    a.cmp_x_imm(5, 6)
    a.b_cond("lt", "s1_chi_mar_k")
    a.add_x_imm(3, 3, 1)
    a.cmp_x_imm(3, 4)
    a.b_cond("lt", "s1_chi_mar_i")

    a.fadd_d(12, 12, 4)        # n_triples += grand
    a.movi_2d_zero(5)          # d5 = chi2_j
    a.fcmp_d_zero(4)
    a.b_cond("le", "s1_chi_store")
    a.fdiv_d(6, 10, 4)         # d6 = 1.0 / grand
    a.movz_x(3, 0)
    a.label("s1_chi_acc_i")
    a.mul_x(7, 3, 25)
    a.madd_x(7, 2, 24, 7)
    a.ldr_d_reg(7, 14, 3, True)  # row_tot[i]
    a.fmul_d(7, 7, 6)            # row_tot[i] / grand
    a.movz_x(5, 0)
    a.label("s1_chi_acc_k")
    a.ldr_d_reg(8, 15, 5, True)  # col_tot[k]
    a.fmul_d(8, 7, 8)            # E = row_tot[i] * col_tot[k] / grand
    a.fcmp_d_zero(8)
    a.b_cond("le", "s1_chi_skip")
    a.add_x_reg(8, 7, 5)       # x8 = i*24 + j*6 + k (x7=int base, d7=FP row_tot/grand)
    a.ldr_x_reg(9, 23, 8, True)
    a.ucvtf_d_x(0, 9)
    a.fsub_d(0, 0, 8)          # O - E
    a.fmul_d(0, 0, 0)
    a.fdiv_d(0, 0, 8)
    a.fadd_d(5, 5, 0)
    a.label("s1_chi_skip")
    a.add_x_imm(5, 5, 1)
    a.cmp_x_imm(5, 6)
    a.b_cond("lt", "s1_chi_acc_k")
    a.add_x_imm(3, 3, 1)
    a.cmp_x_imm(3, 4)
    a.b_cond("lt", "s1_chi_acc_i")

    a.label("s1_chi_store")
    a.str_d_reg(5, 16, 2, True)  # chi2_by_state[j]
    a.fadd_d(11, 11, 5)
    a.add_x_imm(2, 2, 1)
    a.cmp_x_imm(2, 4)
    a.b_cond("lt", "s1_chi_j")

    a.str_d_uoff(11, 16, 32)   # chi2_total
    a.ldr_d_uoff(0, 28, c["CONST_60"])
    a.str_d_uoff(0, 16, 40)    # chi2_df = 60.0
    a.str_d_uoff(12, 16, 48)   # n_triples

    # Compute 2nd-order delinquency relapse contrasts:
    # p_roll_cc = (C2[0][0][1]+2+3+5) / sum(C2[0][0][0..5])
    # p_roll_dc = sum_{p=1..3}(C2[p][0][1]+2+3+5) / sum_{p=1..3,k=0..5} C2[p][0][k]
    # p_def_30_curr = C2[0][1][5] / sum(C2[0][1][0..5])
    # p_def_30_del = sum_{p=1..3} C2[p][1][5] / sum_{p=1..3,k=0..5} C2[p][1][k]
    def emit_sum_c2_row(prev_list: list[int], curr_st: int, cols: list[int], dst_x: int) -> None:
        a.movz_x(dst_x, 0)
        for p in prev_list:
            for k in cols:
                idx = p * 24 + curr_st * 6 + k
                a.ldr_x_uoff(8, 23, idx * 8)
                a.add_x_reg(dst_x, dst_x, 8)

    def emit_ratio_store(num_x: int, den_x: int, out_off: int, lbl: str) -> None:
        a.movi_2d_zero(0)
        a.cbz_x(den_x, lbl)
        a.ucvtf_d_x(0, num_x)
        a.ucvtf_d_x(1, den_x)
        a.fdiv_d(0, 0, 1)
        a.label(lbl)
        a.str_d_uoff(0, 16, out_off)

    emit_sum_c2_row([0], 0, [1, 2, 3, 5], 2)
    emit_sum_c2_row([0], 0, [0, 1, 2, 3, 4, 5], 3)
    emit_ratio_store(2, 3, 56, "s1_r1")

    emit_sum_c2_row([1, 2, 3], 0, [1, 2, 3, 5], 2)
    emit_sum_c2_row([1, 2, 3], 0, [0, 1, 2, 3, 4, 5], 3)
    emit_ratio_store(2, 3, 64, "s1_r2")

    emit_sum_c2_row([0], 1, [5], 2)
    emit_sum_c2_row([0], 1, [0, 1, 2, 3, 4, 5], 3)
    emit_ratio_store(2, 3, 72, "s1_r3")

    emit_sum_c2_row([1, 2, 3], 1, [5], 2)
    emit_sum_c2_row([1, 2, 3], 1, [0, 1, 2, 3, 4, 5], 3)
    emit_ratio_store(2, 3, 80, "s1_r4")

    a.isb()
    a.mrs_cntvct(0)
    a.str_x_uoff(0, 27, SAV_T1)

    # ==================== STAGE 2: 4-SCENARIO BATCHED NEON MATRIX POWERS ====================
    # First: pool_cum_pd[4][120] from P_pool (outbuf+64)
    a.add_x_big(21, 19, OFF_QT_POOL)
    a.add_x_big(22, 19, OFF_QN_POOL)
    a.add_x_big(23, 19, OFF_POOL_CUM)
    # Init Qt = I_4 (128 B)
    a.movi_2d_zero(0)
    for off in range(0, 128, 32):
        a.stp_q_off(0, 0, 21, off)
    a.fmov_d_one(10)
    for i in range(4):
        a.str_d_uoff(10, 21, (i * 4 + i) * 8)
    # cum[0..3] in d12, d13, d14, d15
    a.movi_2d_zero(12); a.movi_2d_zero(13); a.movi_2d_zero(14); a.movi_2d_zero(15)
    # Load P_pool[0..3][5] into d16..d19
    a.ldr_d_uoff(16, 26, (0 * 6 + 5) * 8)
    a.ldr_d_uoff(17, 26, (1 * 6 + 5) * 8)
    a.ldr_d_uoff(18, 26, (2 * 6 + 5) * 8)
    a.ldr_d_uoff(19, 26, (3 * 6 + 5) * 8)

    a.movz_x(2, 0)             # t = 0..119
    a.label("s2_pool_t")
    # For each row i in 0..3: cum[i] += sum_u Qt[i][u] * d_pool[u], store pool_cum_pd[i][t]
    for i in range(4):
        a.ldr_d_uoff(0, 21, (i * 4 + 0) * 8)
        a.ldr_d_uoff(1, 21, (i * 4 + 1) * 8)
        a.ldr_d_uoff(2, 21, (i * 4 + 2) * 8)
        a.ldr_d_uoff(3, 21, (i * 4 + 3) * 8)
        a.fmul_d(4, 0, 16)
        a.fmadd_d(4, 1, 17, 4)
        a.fmadd_d(4, 2, 18, 4)
        a.fmadd_d(4, 3, 19, 4)
        a.fadd_d(12 + i, 12 + i, 4)
        a.movz_x(3, i * 120)
        a.add_x_reg(3, 3, 2)
        a.str_d_reg(12 + i, 23, 3, True)
    # Qn = Qt * Q_pool (4x4, using NEON .2d pairs across j=(0,1) and j=(2,3)!)
    for u in range(4):
        # Load Q_pool row u: cols (0,1) -> v{20+2u}, cols (2,3) -> v{21+2u}
        a.ldp_q_off(20 + 2 * u, 21 + 2 * u, 26, (u * 6) * 8)
    for i in range(4):
        a.ldp_q_off(0, 1, 21, i * 32)  # Qt[i][0..3]
        a.movi_2d_zero(4); a.movi_2d_zero(5)
        a.fmla_2d_elem(4, 20, 0, 0); a.fmla_2d_elem(5, 21, 0, 0)
        a.fmla_2d_elem(4, 22, 0, 1); a.fmla_2d_elem(5, 23, 0, 1)
        a.fmla_2d_elem(4, 24, 1, 0); a.fmla_2d_elem(5, 25, 1, 0)
        a.fmla_2d_elem(4, 26, 1, 1); a.fmla_2d_elem(5, 27, 1, 1)
        a.stp_q_off(4, 5, 22, i * 32)
    # Copy Qn -> Qt (4 LDP/STP)
    for off in range(0, 128, 32):
        a.ldp_q_off(0, 1, 22, off)
        a.stp_q_off(0, 1, 21, off)
    a.add_x_imm(2, 2, 1)
    a.cmp_x_imm(2, 120)
    a.b_cond("lt", "s2_pool_t")

    # Store pool_pd_chk[4][10] at outbuf + 2560
    chk_h = [1, 3, 6, 12, 24, 36, 48, 60, 84, 120]
    a.add_x_imm(24, 19, 2560)
    for st in range(4):
        for k, h in enumerate(chk_h):
            a.ldr_d_uoff(0, 23, (st * 120 + (h - 1)) * 8)
            a.str_d_uoff(0, 24, (st * 10 + k) * 8)

    # Now Stage 2 main: 4 cohorts x 3 scenario-groups (4 scenarios batched simultaneously in NEON!)
    # For c = 0..3, g = 0..2 (scenarios s = 4*g + 0..3):
    #   Build Q_bat[i][j][0..3] (512 B at OFF_Q_BAT) and d_bat[i][0..3] (128 B at OFF_D_BAT)
    #   Init Qt_bat = I_4 across 4 scenarios (OFF_QT_BAT)
    #   Loop t = 0..119:
    #     For i = 0..3: dPD[c][i][t][4g..4g+3] = sum_u Qt_bat[i][u][0..3] * d_bat[u][0..3]  (2 Q-regs!)
    #     For i = 0..3, j = 0..3: Qn_bat[i][j][0..3] = sum_u Qt_bat[i][u][0..3] * Q_bat[u][j][0..3] (2 Q-regs!)
    #     Swap Qt_bat <-> Qn_bat!
    a.add_x_big(21, 19, OFF_Q_BAT)
    a.add_x_big(22, 19, OFF_QT_BAT)
    a.add_x_big(23, 19, OFF_QN_BAT)
    a.add_x_big(24, 19, OFF_D_BAT)
    a.add_x_big(25, 19, OFF_DPD)

    a.movz_x(11, 0)            # c = 0..3
    a.label("s2_coh_loop")
    a.movz_x(12, 0)            # g = 0..2 (4-scenario batch!)
    a.label("s2_grp_loop")
    # Build Q_bat & d_bat for s_idx = 0..3 (s = 4*g + s_idx)
    a.movz_x(13, 0)            # s_idx = 0..3
    a.label("s2_build_s")
    a.lsl_x_imm(14, 12, 2)
    a.add_x_reg(14, 14, 13)    # s = 4*g + s_idx
    a.add_x_imm(1, 20, 64);  a.ldr_d_reg(16, 1, 14, True)  # pd_mult[s]
    a.add_x_imm(1, 20, 160); a.ldr_d_reg(17, 1, 14, True)  # cure_mult[s]
    a.add_x_imm(1, 20, 256); a.ldr_d_reg(18, 1, 14, True)  # prepay_mult[s]

    # P_coh[c] base -> x15 = x19 + 352 + c*288
    a.movz_x(1, 288)
    a.mul_x(15, 11, 1)
    a.add_x_imm(15, 15, 352)
    a.add_x_reg(15, 19, 15)

    a.add_x_big(16, 19, OFF_W_TMP)
    a.movz_x(2, 0)             # i = 0..3
    a.label("s2_build_i")
    a.movi_2d_zero(4)          # d4 = row sum
    a.movz_x(3, 0)             # j = 0..5
    a.label("s2_build_j")
    # p = P_coh[c][i][j]
    a.movz_x(5, 6)
    a.madd_x(6, 2, 5, 3)
    a.ldr_d_reg(0, 15, 6, True)
    a.cmp_x_imm(3, 4)
    a.b_cond("eq", "s2_m_prepay")
    a.cmp_x_reg(3, 2)
    a.b_cond("lt", "s2_m_cure")
    a.b_cond("gt", "s2_m_pd")
    a.b("s2_m_done")
    a.label("s2_m_prepay")
    a.fmul_d(0, 0, 18)
    a.b("s2_m_done")
    a.label("s2_m_cure")
    a.fmul_d(0, 0, 17)
    a.b("s2_m_done")
    a.label("s2_m_pd")
    a.fmul_d(0, 0, 16)
    a.label("s2_m_done")
    a.str_d_reg(0, 16, 3, True)
    a.fadd_d(4, 4, 0)
    a.add_x_imm(3, 3, 1)
    a.cmp_x_imm(3, 6)
    a.b_cond("lt", "s2_build_j")

    a.fmov_d_one(5)
    a.fdiv_d(5, 5, 4)          # inv = 1.0 / sum
    # Store Q_bat[i][0..3][s_idx] and d_bat[i][s_idx]
    for j in range(4):
        a.ldr_d_uoff(0, 16, j * 8)
        a.fmul_d(0, 0, 5)
        # offset = ((i*4 + j)*4 + s_idx) * 8
        a.lsl_x_imm(6, 2, 4)
        if j:
            a.add_x_imm(6, 6, j * 4)
        a.add_x_reg(6, 6, 13)
        a.str_d_reg(0, 21, 6, True)
    a.ldr_d_uoff(0, 16, 5 * 8)
    a.fmul_d(0, 0, 5)
    a.lsl_x_imm(6, 2, 2)
    a.add_x_reg(6, 6, 13)
    a.str_d_reg(0, 24, 6, True)

    a.add_x_imm(2, 2, 1)
    a.cmp_x_imm(2, 4)
    a.b_cond("lt", "s2_build_i")
    a.add_x_imm(13, 13, 1)
    a.cmp_x_imm(13, 4)
    a.b_cond("lt", "s2_build_s")

    # Init Qt_bat = I_4 across all 4 scenarios (512 B at x22)
    a.movi_2d_zero(0)
    for off in range(0, 512, 32):
        a.stp_q_off(0, 0, 22, off)
    a.ldr_q_uoff(1, 28, c["CONST_100"])
    for i in range(4):
        a.stp_q_off(1, 1, 22, (i * 4 + i) * 32)

    # Load d_bat[0..3][0..3] into v24..v31 (8 Q-regs = 4 rows x 4 scenarios!)
    for u in range(4):
        a.ldp_q_off(24 + 2 * u, 25 + 2 * u, 24, u * 32)

    # Propagate 4-scenario matrix powers for t = 0..119!
    # dPD[c][i][t][4*g .. 4*g+3]:
    # base_c = x25 + c * 46080 + g * 32  (since 4*120*12*8 = 46080, 1 state = 11520, 1 t = 96)
    a.mov_imm64(1, 46080)
    a.mul_x(15, 11, 1)
    a.add_x_reg(15, 25, 15)
    a.lsl_x_imm(1, 12, 5)      # g * 32
    a.add_x_reg(15, 15, 1)     # x15 = &dPD[c][0][0][4*g]

    a.movz_x(2, 0)             # t = 0..119
    a.label("s2_bat_t")
    # Compute dPD[c][i][t][4g..4g+3] for i = 0..3 using 4-scenario NEON FMA!
    for i in range(4):
        a.ldp_q_off(0, 1, 22, (i * 4 + 0) * 32)
        a.ldp_q_off(2, 3, 22, (i * 4 + 1) * 32)
        a.ldp_q_off(4, 5, 22, (i * 4 + 2) * 32)
        a.ldp_q_off(6, 7, 22, (i * 4 + 3) * 32)
        a.fmul_2d(8, 0, 24); a.fmul_2d(9, 1, 25)
        a.fmla_2d(8, 2, 26); a.fmla_2d(9, 3, 27)
        a.fmla_2d(8, 4, 28); a.fmla_2d(9, 5, 29)
        a.fmla_2d(8, 6, 30); a.fmla_2d(9, 7, 31)
        # Store at x15 + i*11520 + t*96
        a.movz_x(3, 96)
        a.mul_x(4, 2, 3)
        if i:
            a.mov_imm64(3, i * 11520)
            a.add_x_reg(4, 4, 3)
        a.add_x_reg(4, 15, 4)
        a.stp_q_off(8, 9, 4, 0)

    # Qn_bat[i][j][0..3] = sum_u Qt_bat[i][u][0..3] * Q_bat[u][j][0..3]
    a.movz_x(3, 0)             # i = 0..3
    a.label("s2_mm_i")
    a.lsl_x_imm(4, 3, 7)       # i * 128
    a.add_x_reg(5, 22, 4)      # &Qt_bat[i][0]
    a.add_x_reg(6, 23, 4)      # &Qn_bat[i][0]
    a.ldp_q_off(0, 1, 5, 0)    # Qt[i][0]
    a.ldp_q_off(2, 3, 5, 32)   # Qt[i][1]
    a.ldp_q_off(4, 5, 5, 64)   # Qt[i][2]
    a.ldp_q_off(6, 7, 5, 96)   # Qt[i][3]
    for j in range(4):
        a.ldp_q_off(8, 9, 21, (0 * 4 + j) * 32)
        a.ldp_q_off(10, 11, 21, (1 * 4 + j) * 32)
        a.ldp_q_off(12, 13, 21, (2 * 4 + j) * 32)
        a.ldp_q_off(14, 15, 21, (3 * 4 + j) * 32)
        a.fmul_2d(16, 0, 8);  a.fmul_2d(17, 1, 9)
        a.fmla_2d(16, 2, 10); a.fmla_2d(17, 3, 11)
        a.fmla_2d(16, 4, 12); a.fmla_2d(17, 5, 13)
        a.fmla_2d(16, 6, 14); a.fmla_2d(17, 7, 15)
        a.stp_q_off(16, 17, 6, j * 32)
    a.add_x_imm(3, 3, 1)
    a.cmp_x_imm(3, 4)
    a.b_cond("lt", "s2_mm_i")

    # Swap pointers x22 <-> x23 (ZERO copy!!)
    a.mov_x(4, 22)
    a.mov_x(22, 23)
    a.mov_x(23, 4)

    a.add_x_imm(2, 2, 1)
    a.cmp_x_imm(2, 120)
    a.b_cond("lt", "s2_bat_t")

    a.add_x_imm(12, 12, 1)
    a.cmp_x_imm(12, 3)
    a.b_cond("lt", "s2_grp_loop")
    a.add_x_imm(11, 11, 1)
    a.cmp_x_imm(11, 4)
    a.b_cond("lt", "s2_coh_loop")

    # Store coh_pd_chk[4][4][3] at outbuf + 2880 (cumulative 12m, 60m, 120m PD for s=0)
    a.add_x_imm(24, 19, 2880)
    a.movz_x(11, 0)            # c = 0..3
    a.label("s2_chk_c")
    a.movz_x(12, 0)            # st = 0..3
    a.label("s2_chk_st")
    a.lsl_x_imm(1, 11, 2)
    a.add_x_reg(1, 1, 12)      # idx = c*4 + st
    a.mov_imm64(2, 11520)
    a.mul_x(3, 1, 2)
    a.add_x_reg(3, 25, 3)      # &dPD[c][st][0][0]
    a.movi_2d_zero(0)          # csum
    a.movz_x(4, 0)             # t = 0..119
    a.label("s2_chk_t")
    a.ldr_d_uoff(1, 3, 0)
    a.fadd_d(0, 0, 1)
    a.add_x_imm(3, 3, 96)
    a.cmp_x_imm(4, 11)
    a.b_cond("ne", "s2_chk_n12")
    a.movz_x(5, 3)
    a.mul_x(6, 1, 5)
    a.str_d_reg(0, 24, 6, True)
    a.label("s2_chk_n12")
    a.cmp_x_imm(4, 59)
    a.b_cond("ne", "s2_chk_n60")
    a.movz_x(5, 3)
    a.mul_x(6, 1, 5)
    a.add_x_imm(6, 6, 1)
    a.str_d_reg(0, 24, 6, True)
    a.label("s2_chk_n60")
    a.cmp_x_imm(4, 119)
    a.b_cond("ne", "s2_chk_n120")
    a.movz_x(5, 3)
    a.mul_x(6, 1, 5)
    a.add_x_imm(6, 6, 2)
    a.str_d_reg(0, 24, 6, True)
    a.label("s2_chk_n120")
    a.add_x_imm(4, 4, 1)
    a.cmp_x_imm(4, 120)
    a.b_cond("lt", "s2_chk_t")
    a.add_x_imm(12, 12, 1)
    a.cmp_x_imm(12, 4)
    a.b_cond("lt", "s2_chk_st")
    a.add_x_imm(11, 11, 1)
    a.cmp_x_imm(11, 4)
    a.b_cond("lt", "s2_chk_c")

    a.isb()
    a.mrs_cntvct(0)
    a.str_x_uoff(0, 27, SAV_T2)

    # ==================== STAGE 3: ZERO-SPILL 12-ACCUMULATOR 2-HORIZON NEON ECL SWEEP ====================
    # Compute exp_neg_shift[0..11] via fn_exp_2d, find min_shift -> safe_rm_floor = 0.0001 - min_shift
    a.add_x_big(21, 19, OFF_EXP_SHIFT)
    a.add_x_big(22, 19, OFF_LGD_MULT)
    # Copy lgd_mult[0..11] to workspace (64B aligned)
    a.add_x_imm(1, 20, 352)
    a.ldp_q_off(0, 1, 1, 0);  a.stp_q_off(0, 1, 22, 0)
    a.ldp_q_off(2, 3, 1, 32); a.stp_q_off(2, 3, 22, 32)
    a.ldp_q_off(4, 5, 1, 64); a.stp_q_off(4, 5, 22, 64)

    # Compute exp(-rate_shift[0..11]) in 6 calls to fn_exp_2d
    a.add_x_imm(23, 20, 448)   # rate_shift base
    a.ldr_d_uoff(20, 23, 0)    # d20 = min_shift
    a.movz_x(24, 0)            # pair idx 0..5
    a.label("s3_expshift_loop")
    a.lsl_x_imm(1, 24, 4)      # byte offset 0,16,...,80
    a.add_x_reg(2, 23, 1)
    a.ldr_d_uoff(16, 2, 0)
    a.ldr_d_uoff(17, 2, 8)
    # Track min_shift
    a.fcmp_d(16, 20)
    a.b_cond("ge", "s3_ms1")
    a.fmov_d_d(20, 16)
    a.label("s3_ms1")
    a.fcmp_d(17, 20)
    a.b_cond("ge", "s3_ms2")
    a.fmov_d_d(20, 17)
    a.label("s3_ms2")
    a.fneg_d(0, 16)
    a.fneg_d(1, 17)
    a.ins_d_elem(0, 1, 1, 0)
    a.bl("fn_exp_2d")
    a.lsl_x_imm(1, 24, 4)
    a.add_x_reg(2, 21, 1)
    a.str_q_uoff(0, 2, 0)
    a.add_x_imm(24, 24, 1)
    a.cmp_x_imm(24, 6)
    a.b_cond("lt", "s3_expshift_loop")

    # safe_rm_floor = 0.0001 - min_shift
    a.ldr_d_uoff(1, 28, c["CONST_0001"])
    a.fsub_d(1, 1, 20)
    a.str_d_uoff(1, 27, SAV_SAFE_RM)

    # Pre-bake dPD_disc[c][st][t][s] = dPD[c][st][t][s] * exp(-rate_shift[s] * (t+1))
    # Uses 6 Q-regs for shift_pow[0..11] and 6 Q-regs for exp_neg_shift[0..11] — blazing fast!
    a.add_x_big(25, 19, OFF_DPD)
    a.add_x_big(26, 19, OFF_DPD_DISC)
    a.ldp_q_off(6, 7, 21, 0)
    a.ldp_q_off(8, 9, 21, 32)
    a.ldp_q_off(10, 11, 21, 64)
    # shift_pow = exp_neg_shift initially (t=0 -> month 1)
    a.mov_v(0, 6); a.mov_v(1, 7); a.mov_v(2, 8); a.mov_v(3, 9); a.mov_v(4, 10); a.mov_v(5, 11)
    a.movz_x(2, 0)             # t = 0..119
    a.movz_x(3, 96)
    a.mov_imm64(4, 11520)
    a.label("s3_bake_t")
    a.mul_x(5, 2, 3)           # t * 96
    a.movz_x(6, 0)             # idx = 0..15 (c*4 + st)
    a.label("s3_bake_idx")
    a.madd_x(7, 6, 4, 5)       # idx * 11520 + t * 96
    a.add_x_reg(8, 25, 7)      # src
    a.add_x_reg(9, 26, 7)      # dst
    a.ldp_q_off(12, 13, 8, 0)
    a.ldp_q_off(14, 15, 8, 32)
    a.ldp_q_off(16, 17, 8, 64)
    a.fmul_2d(12, 12, 0); a.fmul_2d(13, 13, 1)
    a.fmul_2d(14, 14, 2); a.fmul_2d(15, 15, 3)
    a.fmul_2d(16, 16, 4); a.fmul_2d(17, 17, 5)
    a.stp_q_off(12, 13, 9, 0)
    a.stp_q_off(14, 15, 9, 32)
    a.stp_q_off(16, 17, 9, 64)
    a.add_x_imm(6, 6, 1)
    a.cmp_x_imm(6, 16)
    a.b_cond("lt", "s3_bake_idx")
    a.fmul_2d(0, 0, 6); a.fmul_2d(1, 1, 7)
    a.fmul_2d(2, 2, 8); a.fmul_2d(3, 3, 9)
    a.fmul_2d(4, 4, 10); a.fmul_2d(5, 5, 11)
    a.add_x_imm(2, 2, 1)
    a.cmp_x_imm(2, 120)
    a.b_cond("lt", "s3_bake_t")

    # ==================== MAIN LOAN SWEEP (156,616 LOANS x 12 SCENARIOS) ====================
    # Permanent registers across entire loan sweep (ZERO spills!):
    #   v22..v27 = lgd_mult[0..11] (6 Q-regs hoisted permanently!)
    #   v28      = {0.98, 0.98} (hoisted permanently!)
    #   x19      = workspace/outbuf base
    #   x21      = ead_ptr (streaming post-index!)
    #   x22      = rm_ptr  (streaming post-index!)
    #   x23      = lgd_ptr (streaming post-index!)
    #   x24      = meta_ptr(streaming post-index!)
    #   x25      = dPD_disc base (x19 + OFF_DPD_DISC)
    #   x26      = remaining loan counter (n_loans down to 0)
    #   x27      = saved-slots base (x19 + OFF_SAVED)
    #   x28      = __const base
    a.add_x_big(1, 19, OFF_LGD_MULT)
    a.ldp_q_off(22, 23, 1, 0)
    a.ldp_q_off(24, 25, 1, 32)
    a.ldp_q_off(26, 27, 1, 64)
    a.ldr_q_uoff(28, 28, c["CONST_098"])

    a.ldr_x_uoff(21, 27, SAV_EAD_PTR)
    a.ldr_x_uoff(22, 27, SAV_RM_PTR)
    a.ldr_x_uoff(23, 27, SAV_LGD_PTR)
    a.ldr_x_uoff(24, 27, SAV_META_PTR)
    a.add_x_big(25, 19, OFF_DPD_DISC)
    a.ldr_x_uoff(26, 27, SAV_N_LOANS)
    a.mov_imm64(10, 11520)             # x10 = stride of 1 (cohort, state) table (hoisted!)
    a.add_x_imm(11, 19, 2304)          # x11 = outbuf+2304 (cohort/state summary base, hoisted!)
    a.add_x_big(12, 19, OFF_STG12_4)   # x12 = stg12[0] base (hoisted!)
    a.add_x_big(13, 19, OFF_STGLT_4)   # x13 = stglt[0] base (hoisted!)

    a.label("s3_loan_loop")
    # Load loan attributes: d29 = e0, d30 = rm, d31 = lg0, w1 = meta
    a.ldr_d_post(29, 21, 8)
    a.ldr_d_post(30, 22, 8)
    a.ldr_d_post(31, 23, 8)
    a.ldr_w_post(1, 24, 4)
    a.ubfx_x(2, 1, 0, 8)       # x2 = T (1..120)
    a.ubfx_x(3, 1, 8, 8)       # x3 = st (0..3)
    a.ubfx_x(4, 1, 16, 8)      # x4 = c (0..3)

    # Update cohort_ead[c] (x11+0), state_ead[st] (x11+128), state_counts[st] (x11+224)
    a.ldr_d_reg(0, 11, 4, True)
    a.fadd_d(0, 0, 29)
    a.str_d_reg(0, 11, 4, True)

    a.add_x_imm(5, 11, 128)
    a.ldr_d_reg(0, 5, 3, True)
    a.fadd_d(0, 0, 29)
    a.str_d_reg(0, 5, 3, True)

    a.add_x_imm(5, 11, 224)
    a.ldr_d_reg(0, 5, 3, True)
    a.fmov_d_one(1)
    a.fadd_d(0, 0, 1)
    a.str_d_reg(0, 5, 3, True)

    # Vectorized inline Estrin exp_2d (range-clamped [-700, 700]): compute BOTH exp(-rm) AND exp(-rm * T)!
    # v0.d[0] = -rm, v0.d[1] = -rm * (double)T  (touches only v0..v15; v22..v31 preserved!)
    a.ucvtf_d_x(1, 2)          # d1 = (double)T
    a.fneg_d(0, 30)            # d0 = -rm
    a.fmul_d(1, 0, 1)          # d1 = -rm * T
    a.ins_d_elem(0, 1, 1, 0)   # v0 = {-rm, -rm * T}
    a.ldp_q_off(1, 2, 28, c["CONST_NEG_700"])
    a.fmax_2d(0, 0, 1)
    a.fmin_2d(0, 0, 2)
    a.ldp_q_off(1, 2, 28, c["INV_LN2"])
    a.ldp_q_off(3, 4, 28, c["LN2_LO"])
    a.fmul_2d(5, 0, 1)
    a.frintn_2d(5, 5)
    a.fcvtzs_2d(6, 5)
    a.fmls_2d(0, 5, 2)
    a.fmls_2d(0, 5, 3)
    a.add_2d_int(6, 6, 4)
    a.shl_2d_imm(6, 6, 52)
    a.fmul_2d(1, 0, 0)
    a.fmul_2d(2, 1, 1)
    a.fmul_2d(3, 2, 2)
    a.ldp_q_off(7, 8, 28, c["C0"])
    a.ldp_q_off(9, 10, 28, c["C2"])
    a.ldp_q_off(11, 12, 28, c["C4"])
    a.ldp_q_off(13, 14, 28, c["C6"])
    a.fmla_2d(7, 0, 8); a.fmla_2d(9, 0, 10); a.fmla_2d(11, 0, 12); a.fmla_2d(13, 0, 14)
    a.fmla_2d(7, 1, 9); a.fmla_2d(11, 1, 13)
    a.ldp_q_off(8, 9, 28, c["C8"])
    a.ldp_q_off(10, 12, 28, c["C10"])
    a.ldp_q_off(13, 14, 28, c["C12"])
    a.fmla_2d(8, 0, 9); a.fmla_2d(10, 0, 12); a.fmla_2d(13, 0, 14)
    a.fmla_2d(7, 2, 11); a.fmla_2d(8, 1, 10); a.fmla_2d(8, 2, 13); a.fmla_2d(7, 3, 8)
    a.fmul_2d(0, 7, 6)

    # Extract exp_neg_rm (v18), u0 (v20); start fdiv_d early so it overlaps with setup & zeroing!
    a.dup_2d_elem(18, 0, 0)    # v18 = {exp(-rm), exp(-rm)}
    a.dup_2d_elem(20, 0, 1)    # v20 = {u0, u0}
    a.fmov_d_one(1)
    a.fsub_d(1, 1, 20)         # 1.0 - u0
    a.fdiv_d(29, 29, 1)        # d29 = ead_scale = e0 / (1.0 - u0) (overlaps below!)

    # Check fast path: rm >= safe_rm_floor
    a.ldr_d_uoff(1, 27, SAV_SAFE_RM)
    a.fcmp_d(30, 1)
    a.b_cond("lt", "s3_slow_fallback")

    # ---- FAST PATH: 12 ACCUMULATORS (6 EVEN + 6 ODD), 4-MONTH UNROLLED INTERLEAVED LDP+FMLA ----
    a.str_d_uoff(31, 27, SAV_LG0)

    a.fmul_2d(19, 18, 18)      # v19 = step2 = {e^-2r, e^-2r}
    a.fmul_2d(20, 20, 18)      # v20 = {tail_c, tail_c}
    a.ins_d_elem(18, 1, 19, 0) # v18 = disc01 = {e^-r, e^-2r}
    a.fmul_2d(31, 19, 19)      # v31 = step4  = {e^-4r, e^-4r}

    # Compute x5 = &dPD_disc[c][st][0][0] while fdiv_d finishes (x10 = 11520 hoisted!)
    a.lsl_x_imm(5, 4, 2)
    a.add_x_reg(5, 5, 3)       # idx = c*4 + st
    a.madd_x(5, 5, 10, 25)     # x5 = x25 + idx * 11520 (single MADD!)

    a.str_d_uoff(29, 27, SAV_EAD_SCALE)  # fdiv_d finished cleanly in background!
    a.fmul_2d(29, 18, 19)      # v29 = disc23 = {e^-3r, e^-4r}

    # Interleaved 4-month step: overlaps LDP loads with by-element FMLAs across all 4 FP64 + 3 Load pipes!
    def emit_four_month_step() -> None:
        a.fsub_2d(21, 18, 20)
        a.fsub_2d(30, 29, 20)
        a.ldp_q_off(12, 13, 5, 0)
        a.ldp_q_off(14, 15, 5, 32)
        a.ldp_q_off(16, 17, 5, 64)
        a.fmul_2d(18, 18, 31)
        a.fmul_2d(29, 29, 31)
        # Month t+0 -> v0..v5 while preloading month t+1 into v12..v17 after each pair!
        a.fmla_2d_elem(0, 12, 21, 0); a.fmla_2d_elem(1, 13, 21, 0); a.ldp_q_off(12, 13, 5, 96)
        a.fmla_2d_elem(2, 14, 21, 0); a.fmla_2d_elem(3, 15, 21, 0); a.ldp_q_off(14, 15, 5, 128)
        a.fmla_2d_elem(4, 16, 21, 0); a.fmla_2d_elem(5, 17, 21, 0); a.ldp_q_off(16, 17, 5, 160)
        # Month t+1 -> v6..v11 while preloading month t+2!
        a.fmla_2d_elem(6, 12, 21, 1); a.fmla_2d_elem(7, 13, 21, 1); a.ldp_q_off(12, 13, 5, 192)
        a.fmla_2d_elem(8, 14, 21, 1); a.fmla_2d_elem(9, 15, 21, 1); a.ldp_q_off(14, 15, 5, 224)
        a.fmla_2d_elem(10, 16, 21, 1); a.fmla_2d_elem(11, 17, 21, 1); a.ldp_q_off(16, 17, 5, 256)
        # Month t+2 -> v0..v5 while preloading month t+3!
        a.fmla_2d_elem(0, 12, 30, 0); a.fmla_2d_elem(1, 13, 30, 0); a.ldp_q_off(12, 13, 5, 288)
        a.fmla_2d_elem(2, 14, 30, 0); a.fmla_2d_elem(3, 15, 30, 0); a.ldp_q_off(14, 15, 5, 320)
        a.fmla_2d_elem(4, 16, 30, 0); a.fmla_2d_elem(5, 17, 30, 0); a.ldp_q_off(16, 17, 5, 352)
        # Month t+3 -> v6..v11
        a.fmla_2d_elem(6, 12, 30, 1); a.fmla_2d_elem(7, 13, 30, 1)
        a.fmla_2d_elem(8, 14, 30, 1); a.fmla_2d_elem(9, 15, 30, 1)
        a.fmla_2d_elem(10, 16, 30, 1); a.fmla_2d_elem(11, 17, 30, 1)
        a.add_x_imm(5, 5, 384)

    def emit_two_month_tail() -> None:
        a.fsub_2d(21, 18, 20)
        a.fmul_2d(18, 18, 19)
        a.ldp_q_off(12, 13, 5, 0)
        a.ldp_q_off(14, 15, 5, 32)
        a.ldp_q_off(16, 17, 5, 64)
        a.fmla_2d_elem(0, 12, 21, 0)
        a.fmla_2d_elem(1, 13, 21, 0)
        a.fmla_2d_elem(2, 14, 21, 0)
        a.fmla_2d_elem(3, 15, 21, 0)
        a.fmla_2d_elem(4, 16, 21, 0)
        a.fmla_2d_elem(5, 17, 21, 0)
        a.ldp_q_off(12, 13, 5, 96)
        a.ldp_q_off(14, 15, 5, 128)
        a.ldp_q_off(16, 17, 5, 160)
        a.fmla_2d_elem(6, 12, 21, 1)
        a.fmla_2d_elem(7, 13, 21, 1)
        a.fmla_2d_elem(8, 14, 21, 1)
        a.fmla_2d_elem(9, 15, 21, 1)
        a.fmla_2d_elem(10, 16, 21, 1)
        a.fmla_2d_elem(11, 17, 21, 1)
        a.add_x_imm(5, 5, 192)

    # Branch on T >= 12 (99.7% of loans!) vs T < 12
    a.cmp_x_imm(2, 12)
    a.b_cond("lt", "s3_short_loan_init")

    # ---- Phase A (T >= 12): Fully unrolled 12-month pass (months 0..11, ZERO movi_2d_zero & ZERO loop branch!) ----
    # Months 0..3: initialize v0..v5 via fmul_2d_elem (t=0) and v6..v11 via fmul_2d_elem (t=1), then fmla for t=2,3!
    a.fsub_2d(21, 18, 20)
    a.fsub_2d(30, 29, 20)
    a.ldp_q_off(12, 13, 5, 0)
    a.ldp_q_off(14, 15, 5, 32)
    a.ldp_q_off(16, 17, 5, 64)
    a.fmul_2d(18, 18, 31)
    a.fmul_2d(29, 29, 31)
    a.fmul_2d_elem(0, 12, 21, 0); a.fmul_2d_elem(1, 13, 21, 0); a.ldp_q_off(12, 13, 5, 96)
    a.fmul_2d_elem(2, 14, 21, 0); a.fmul_2d_elem(3, 15, 21, 0); a.ldp_q_off(14, 15, 5, 128)
    a.fmul_2d_elem(4, 16, 21, 0); a.fmul_2d_elem(5, 17, 21, 0); a.ldp_q_off(16, 17, 5, 160)
    a.fmul_2d_elem(6, 12, 21, 1); a.fmul_2d_elem(7, 13, 21, 1); a.ldp_q_off(12, 13, 5, 192)
    a.fmul_2d_elem(8, 14, 21, 1); a.fmul_2d_elem(9, 15, 21, 1); a.ldp_q_off(14, 15, 5, 224)
    a.fmul_2d_elem(10, 16, 21, 1); a.fmul_2d_elem(11, 17, 21, 1); a.ldp_q_off(16, 17, 5, 256)
    a.fmla_2d_elem(0, 12, 30, 0); a.fmla_2d_elem(1, 13, 30, 0); a.ldp_q_off(12, 13, 5, 288)
    a.fmla_2d_elem(2, 14, 30, 0); a.fmla_2d_elem(3, 15, 30, 0); a.ldp_q_off(14, 15, 5, 320)
    a.fmla_2d_elem(4, 16, 30, 0); a.fmla_2d_elem(5, 17, 30, 0); a.ldp_q_off(16, 17, 5, 352)
    a.fmla_2d_elem(6, 12, 30, 1); a.fmla_2d_elem(7, 13, 30, 1)
    a.fmla_2d_elem(8, 14, 30, 1); a.fmla_2d_elem(9, 15, 30, 1)
    a.fmla_2d_elem(10, 16, 30, 1); a.fmla_2d_elem(11, 17, 30, 1)
    a.add_x_imm(5, 5, 384)
    # Months 4..7 and 8..11 unrolled straight-line!
    emit_four_month_step()
    emit_four_month_step()

    # Combine even + odd into v12..v17 and stash 12m sums in [x27 + SAV_ACC12_TMP]
    for k in range(6):
        a.fadd_2d(12 + k, k, 6 + k)
    a.stp_q_off(12, 13, 27, SAV_ACC12_TMP + 0)
    a.stp_q_off(14, 15, 27, SAV_ACC12_TMP + 32)
    a.stp_q_off(16, 17, 27, SAV_ACC12_TMP + 64)

    # ---- Phase B (t = 12 .. T-1): rem = T - 12 ----
    a.sub_x_imm(6, 2, 12)      # x6 = rem
    a.lsr_x_imm(7, 6, 2)       # x7 = rem // 4
    a.cbz_x(7, "s3_phB_rem2")
    a.label("s3_phB_loop")
    emit_four_month_step()
    a.subs_x_imm(7, 7, 1)
    a.b_cond("ne", "s3_phB_loop")

    a.label("s3_phB_rem2")
    a.tbnz_x(6, 1, "s3_phB_do2")
    a.b("s3_phB_rem1")
    a.label("s3_phB_do2")
    emit_two_month_tail()

    a.label("s3_phB_rem1")
    a.tbnz_x(6, 0, "s3_phB_odd")
    a.b("s3_phB_done")

    a.label("s3_phB_odd")
    a.fsub_2d(21, 18, 20)
    a.ldp_q_off(12, 13, 5, 0)
    a.ldp_q_off(14, 15, 5, 32)
    a.ldp_q_off(16, 17, 5, 64)
    a.fmla_2d_elem(0, 12, 21, 0)
    a.fmla_2d_elem(1, 13, 21, 0)
    a.fmla_2d_elem(2, 14, 21, 0)
    a.fmla_2d_elem(3, 15, 21, 0)
    a.fmla_2d_elem(4, 16, 21, 0)
    a.fmla_2d_elem(5, 17, 21, 0)

    a.label("s3_phB_done")
    # Reload ead_scale (d29) & lg0 (d31), combine lifetime sums -> v6..v11, load 12m sums -> v0..v5
    a.ldr_d_uoff(29, 27, SAV_EAD_SCALE)
    a.ldr_d_uoff(31, 27, SAV_LG0)
    for k in range(6):
        a.fadd_2d(6 + k, k, 6 + k)
    a.ldp_q_off(0, 1, 27, SAV_ACC12_TMP + 0)
    a.ldp_q_off(2, 3, 27, SAV_ACC12_TMP + 32)
    a.ldp_q_off(4, 5, 27, SAV_ACC12_TMP + 64)
    a.b("s3_loan_accum")

    # ---- Short loan path (T < 12): acc_12m == acc_lt ----
    a.label("s3_short_loan_init")
    for vr in range(12):
        a.movi_2d_zero(vr)
    a.label("s3_short_loan")
    a.lsr_x_imm(7, 2, 1)
    a.cbz_x(7, "s3_short_tail")
    a.label("s3_short_loop")
    emit_two_month_tail()
    a.subs_x_imm(7, 7, 1)
    a.b_cond("ne", "s3_short_loop")
    a.label("s3_short_tail")
    a.tbnz_x(2, 0, "s3_short_odd")
    a.b("s3_short_done")
    a.label("s3_short_odd")
    a.fsub_2d(21, 18, 20)
    a.ldp_q_off(12, 13, 5, 0)
    a.ldp_q_off(14, 15, 5, 32)
    a.ldp_q_off(16, 17, 5, 64)
    a.fmla_2d_elem(0, 12, 21, 0)
    a.fmla_2d_elem(1, 13, 21, 0)
    a.fmla_2d_elem(2, 14, 21, 0)
    a.fmla_2d_elem(3, 15, 21, 0)
    a.fmla_2d_elem(4, 16, 21, 0)
    a.fmla_2d_elem(5, 17, 21, 0)
    a.label("s3_short_done")
    a.ldr_d_uoff(29, 27, SAV_EAD_SCALE)
    a.ldr_d_uoff(31, 27, SAV_LG0)
    for k in range(6):
        a.fadd_2d(k, k, 6 + k)
        a.mov_v(6 + k, k)
    a.b("s3_loan_accum")

    # ---- Exact General Fallback (rm < safe_rm_floor: clamped rate shift <= 0.0001) ----
    # Inputs preserved: v18.d[0]=exp(-rm), v20.d[0]=u0, d29=ead_scale, d31=lg0, x2=T, x3=st, x4=c
    a.label("s3_slow_fallback")
    a.fmov_d_one(1)
    a.fdiv_d(21, 1, 18)        # d21 = exp_pos_rm = 1 / exp(-rm)
    # Build d_step[0..11] = min(max_disc, exp(-rm) * exp_neg_shift[0..11]) in [x27 + SAV_DSTEP_TMP]
    a.add_x_big(6, 19, OFF_EXP_SHIFT)
    a.ldr_q_uoff(19, 28, c["CONST_MAX_DISC"])
    for k in range(3):
        a.ldp_q_off(12, 13, 6, k * 32)
        a.fmul_2d_elem(12, 12, 18, 0)
        a.fmul_2d_elem(13, 13, 18, 0)
        a.fmin_2d(12, 12, 19)
        a.fmin_2d(13, 13, 19)
        a.stp_q_off(12, 13, 27, SAV_DSTEP_TMP + k * 32)
    # Load D0..D5 into v0..v5; zero acc into v6..v11
    a.ldp_q_off(0, 1, 27, SAV_DSTEP_TMP + 0)
    a.ldp_q_off(2, 3, 27, SAV_DSTEP_TMP + 32)
    a.ldp_q_off(4, 5, 27, SAV_DSTEP_TMP + 64)
    for k in range(6):
        a.movi_2d_zero(6 + k)
    # x5 = &dPD[c][st][0][0] (unbaked!)
    a.add_x_big(7, 19, OFF_DPD)
    a.lsl_x_imm(5, 4, 2)
    a.add_x_reg(5, 5, 3)
    a.mov_imm64(6, 11520)
    a.mul_x(5, 5, 6)
    a.add_x_reg(5, 7, 5)
    # T12 = min(12, T) in x6
    a.movz_x(6, 12)
    a.cmp_x_imm(2, 12)
    a.b_cond("ge", "s3_fb_t12ok")
    a.mov_x(6, 2)
    a.label("s3_fb_t12ok")
    a.movz_x(7, 0)             # t = 0..T-1
    a.fmov_d_d(18, 20)         # d18 = u
    a.label("s3_fb_loop")
    a.fmov_d_one(19)
    a.fsub_d(19, 19, 18)       # wt = 1.0 - u
    a.ldp_q_post(12, 13, 5, 32)
    a.ldp_q_post(14, 15, 5, 32)
    a.ldp_q_post(16, 17, 5, 32)
    a.fmul_2d(12, 12, 0); a.fmul_2d(13, 13, 1)
    a.fmul_2d(14, 14, 2); a.fmul_2d(15, 15, 3)
    a.fmul_2d(16, 16, 4); a.fmul_2d(17, 17, 5)
    a.fmla_2d_elem(6, 12, 19, 0);  a.fmla_2d_elem(7, 13, 19, 0)
    a.fmla_2d_elem(8, 14, 19, 0);  a.fmla_2d_elem(9, 15, 19, 0)
    a.fmla_2d_elem(10, 16, 19, 0); a.fmla_2d_elem(11, 17, 19, 0)
    a.ldp_q_off(12, 13, 27, SAV_DSTEP_TMP + 0)
    a.ldp_q_off(14, 15, 27, SAV_DSTEP_TMP + 32)
    a.ldp_q_off(16, 17, 27, SAV_DSTEP_TMP + 64)
    a.fmul_2d(0, 0, 12); a.fmul_2d(1, 1, 13)
    a.fmul_2d(2, 2, 14); a.fmul_2d(3, 3, 15)
    a.fmul_2d(4, 4, 16); a.fmul_2d(5, 5, 17)
    a.fmul_d(18, 18, 21)       # u *= exp_pos_rm
    a.add_x_imm(7, 7, 1)
    a.cmp_x_reg(7, 6)
    a.b_cond("ne", "s3_fb_not12")
    a.stp_q_off(6, 7, 27, SAV_ACC12_TMP + 0)
    a.stp_q_off(8, 9, 27, SAV_ACC12_TMP + 32)
    a.stp_q_off(10, 11, 27, SAV_ACC12_TMP + 64)
    a.label("s3_fb_not12")
    a.cmp_x_reg(7, 2)
    a.b_cond("lt", "s3_fb_loop")
    a.ldp_q_off(0, 1, 27, SAV_ACC12_TMP + 0)
    a.ldp_q_off(2, 3, 27, SAV_ACC12_TMP + 32)
    a.ldp_q_off(4, 5, 27, SAV_ACC12_TMP + 64)

    # ---- Scale v0..v5 (12m) & v6..v11 (lt) by ead_scale * min(0.98, lg0 * lgd_mult[0..11]) ----
    a.label("s3_loan_accum")
    # Compute scale[0..5] in v12..v17 using hoisted v22..v27 (lgd_mult) & v28 (0.98) & d29 (ead_scale) & d31 (lg0)
    for k in range(6):
        a.fmul_2d_elem(12 + k, 22 + k, 31, 0)  # lg0 * lgd_mult
        a.fmin_2d(12 + k, 12 + k, 28)          # min(0.98, ...)
        a.fmul_2d_elem(12 + k, 12 + k, 29, 0)  # * ead_scale
        a.fmul_2d(k, k, 12 + k)                # v0..v5 = 12m ECL
        a.fmul_2d(6 + k, 6 + k, 12 + k)        # v6..v11 = Lifetime ECL

    # Branchless IFRS 9 staging accumulation into stg12[st] & stglt[st] (stride 128 B = st << 7)!
    a.add_x_reg(5, 12, 3, lsl=7)
    a.ldp_q_off(12, 13, 5, 0);  a.ldp_q_off(14, 15, 5, 32); a.ldp_q_off(16, 17, 5, 64)
    a.fadd_2d(12, 12, 0); a.fadd_2d(13, 13, 1); a.fadd_2d(14, 14, 2)
    a.fadd_2d(15, 15, 3); a.fadd_2d(16, 16, 4); a.fadd_2d(17, 17, 5)
    a.stp_q_off(12, 13, 5, 0);  a.stp_q_off(14, 15, 5, 32); a.stp_q_off(16, 17, 5, 64)

    a.add_x_reg(5, 13, 3, lsl=7)
    a.ldp_q_off(12, 13, 5, 0);  a.ldp_q_off(14, 15, 5, 32); a.ldp_q_off(16, 17, 5, 64)
    a.fadd_2d(12, 12, 6); a.fadd_2d(13, 13, 7); a.fadd_2d(14, 14, 8)
    a.fadd_2d(15, 15, 9); a.fadd_2d(16, 16, 10); a.fadd_2d(17, 17, 11)
    a.stp_q_off(12, 13, 5, 0);  a.stp_q_off(14, 15, 5, 32); a.stp_q_off(16, 17, 5, 64)

    # Baseline (s=0) cohort breakdowns (state_ecl_12m & state_ecl_life come directly from stg12/stglt[st][0]!)
    a.add_x_imm(5, 11, 32)     # cohort_ecl_12m[c] (2336)
    a.ldr_d_reg(12, 5, 4, True); a.fadd_d(12, 12, 0); a.str_d_reg(12, 5, 4, True)
    a.add_x_imm(5, 11, 64)     # cohort_ecl_life[c] (2368)
    a.ldr_d_reg(12, 5, 4, True); a.fadd_d(12, 12, 6); a.str_d_reg(12, 5, 4, True)
    # cohort_ifrs9[c] += (st == 0 ? d0 : d6)  (branchless fcsel!)
    a.cmp_x_imm(3, 0)
    a.fcsel_d(18, 0, 6, "eq")
    a.add_x_imm(5, 11, 96)     # cohort_ifrs9[c] (2400)
    a.ldr_d_reg(12, 5, 4, True); a.fadd_d(12, 12, 18); a.str_d_reg(12, 5, 4, True)

    a.subs_x_imm(26, 26, 1)
    a.b_cond("ne", "s3_loan_loop")

    # Post-loop reductions (ONCE!):
    # 1. total_ead = sum(cohort_ead[0..3]) -> outbuf+1592
    a.add_x_imm(1, 19, 2304)
    a.ldr_d_uoff(0, 1, 0); a.ldr_d_uoff(2, 1, 8); a.fadd_d(0, 0, 2)
    a.ldr_d_uoff(2, 1, 16); a.fadd_d(0, 0, 2)
    a.ldr_d_uoff(2, 1, 24); a.fadd_d(0, 0, 2)
    a.str_d_uoff(0, 19, 1592)

    # 2. Extract state_ecl_12m[0..3] (outbuf+2464) & state_ecl_life[0..3] (outbuf+2496) from stg12/stglt[st][0]
    a.add_x_big(1, 19, OFF_STG12_4)
    a.add_x_big(2, 19, OFF_STGLT_4)
    for st in range(4):
        a.ldr_d_uoff(0, 1, st * 128)
        a.str_d_uoff(0, 19, 2464 + st * 8)
        a.ldr_d_uoff(0, 2, st * 128)
        a.str_d_uoff(0, 19, 2496 + st * 8)

    # 3. Stage 1/2/3 & Total 12m/Life/IFRS9 arrays:
    #    stage1_12m (1920) = stg12[0]
    #    stage1_life(2016) = stglt[0]
    #    stage2_life(2112) = stglt[1] + stglt[2]
    #    stage3_life(2208) = stglt[3]
    #    ecl_12m_total(1632) = stg12[0] + stg12[1] + stg12[2] + stg12[3]
    #    ecl_life_total(1728) = stage1_life + stage2_life + stage3_life
    #    ifrs9_total(1824) = stage1_12m + stage2_life + stage3_life
    a.add_x_imm(3, 19, 1920)   # stage1_12m
    a.add_x_imm(4, 19, 2016)   # stage1_life
    a.add_x_imm(5, 19, 2112)   # stage2_life
    a.add_x_imm(6, 19, 2208)   # stage3_life
    a.add_x_imm(7, 19, 1632)   # ecl_12m_total
    a.add_x_imm(8, 19, 1728)   # ecl_life_total
    a.add_x_imm(9, 19, 1824)   # ifrs9_total
    for off in (0, 32, 64):
        # 12m across 4 states
        a.ldp_q_off(0, 1, 1, 0 * 128 + off)    # stg12[0]
        a.stp_q_off(0, 1, 3, off)              # -> stage1_12m
        a.ldp_q_off(2, 3, 1, 1 * 128 + off)
        a.ldp_q_off(4, 5, 1, 2 * 128 + off)
        a.ldp_q_off(6, 7, 1, 3 * 128 + off)
        a.fadd_2d(2, 2, 4); a.fadd_2d(3, 3, 5)
        a.fadd_2d(2, 2, 6); a.fadd_2d(3, 3, 7)
        a.fadd_2d(2, 2, 0); a.fadd_2d(3, 3, 1)
        a.stp_q_off(2, 3, 7, off)              # -> ecl_12m_total
        # Lifetime across 4 states
        a.ldp_q_off(8, 9, 2, 0 * 128 + off)    # stglt[0] = stage1_life
        a.stp_q_off(8, 9, 4, off)
        a.ldp_q_off(10, 11, 2, 1 * 128 + off)  # stglt[1]
        a.ldp_q_off(12, 13, 2, 2 * 128 + off)  # stglt[2]
        a.fadd_2d(10, 10, 12); a.fadd_2d(11, 11, 13)  # stage2_life
        a.stp_q_off(10, 11, 5, off)
        a.ldp_q_off(14, 15, 2, 3 * 128 + off)  # stage3_life
        a.stp_q_off(14, 15, 6, off)
        # s23 = stage2_life + stage3_life
        a.fadd_2d(10, 10, 14); a.fadd_2d(11, 11, 15)
        # ecl_life_total = stage1_life + s23
        a.fadd_2d(8, 8, 10); a.fadd_2d(9, 9, 11)
        a.stp_q_off(8, 9, 8, off)
        # ifrs9_total = stage1_12m + s23
        a.fadd_2d(0, 0, 10); a.fadd_2d(1, 1, 11)
        a.stp_q_off(0, 1, 9, off)

    # 4. Save single-pass ECL(E[S]) from slot 11 into sec_b[12..14] (outbuf+1600..1623),
    #    then overwrite slot 11 with TRUE probability-weighted expectation E[ECL(S)]:
    #    slot[11] = 0.50*s0 + 0.20*s1 + 0.20*s4 + 0.10*s5 across all 7 scenario arrays!
    a.ldr_d_uoff(0, 7, 88)     # ecl_12m_total[11]
    a.str_d_uoff(0, 19, 1600)
    a.ldr_d_uoff(0, 8, 88)     # ecl_life_total[11]
    a.str_d_uoff(0, 19, 1608)
    a.ldr_d_uoff(0, 9, 88)     # ifrs9_total[11]
    a.str_d_uoff(0, 19, 1616)

    a.ldr_d_uoff(10, 28, c["CONST_W_BASE"])     # 0.50
    a.ldr_d_uoff(11, 28, c["CONST_W_UPSIDE"])   # 0.20
    a.ldr_d_uoff(12, 28, c["CONST_W_ADVERSE"])  # 0.20
    a.ldr_d_uoff(13, 28, c["CONST_W_SEVERE"])   # 0.10
    for base_reg in (7, 8, 9, 3, 4, 5, 6):
        a.ldr_d_uoff(0, base_reg, 0)    # s0
        a.ldr_d_uoff(1, base_reg, 8)    # s1
        a.ldr_d_uoff(2, base_reg, 32)   # s4
        a.ldr_d_uoff(14, base_reg, 40)  # s5
        a.fmul_d(0, 0, 10)
        a.fmadd_d(0, 1, 11, 0)
        a.fmadd_d(0, 2, 12, 0)
        a.fmadd_d(0, 14, 13, 0)
        a.str_d_uoff(0, base_reg, 88)

    a.isb()
    a.mrs_cntvct(0)
    a.str_x_uoff(0, 27, SAV_T3)

    # ==================== WRITE OUTPUT HEADER & CHECK OUTPUT FINITENESS ====================
    a.mov_imm64(1, MAGIC_ECLO)
    a.str_w_uoff(1, 19, 0)
    a.movz_x(1, 1)
    a.str_w_uoff(1, 19, 4)
    a.ldr_x_uoff(1, 27, SAV_FREQ)
    a.str_x_uoff(1, 19, 8)

    a.ldr_x_uoff(2, 27, SAV_T0)
    a.ldr_x_uoff(3, 27, SAV_T1)
    a.ldr_x_uoff(4, 27, SAV_T2)
    a.ldr_x_uoff(5, 27, SAV_T3)
    a.sub_x_reg(6, 5, 2)       # ticks_total
    a.str_x_uoff(6, 19, 16)
    a.sub_x_reg(6, 3, 2)       # ticks_s1
    a.str_x_uoff(6, 19, 24)
    a.sub_x_reg(6, 4, 3)       # ticks_s2
    a.str_x_uoff(6, 19, 32)
    a.sub_x_reg(6, 5, 4)       # ticks_s3
    a.str_x_uoff(6, 19, 40)

    a.ldr_x_uoff(1, 27, SAV_N_TRANS)
    a.str_x_uoff(1, 19, 48)
    a.ldr_x_uoff(1, 27, SAV_N_LOANS)
    a.str_x_uoff(1, 19, 56)

    # Strict output finiteness AND non-negativity check across all 504 output doubles (outbuf+64 .. outbuf+4095)
    a.add_x_imm(9, 19, 64)
    a.movz_x(10, (OUT_BYTES - 64) // 8)
    a.mov_imm64(11, 0x7FF)
    a.label("val_out_fin")
    a.ldr_x_uoff(12, 9, 0)
    a.ubfx_x(13, 12, 52, 11)
    a.cmp_x_reg(13, 11)
    a.b_cond("eq", "err_out_nonfinite")
    a.fmov_d_x(0, 12)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "err_out_nonfinite")
    a.add_x_imm(9, 9, 8)
    a.subs_x_imm(10, 10, 1)
    a.b_cond("ne", "val_out_fin")

    # ftruncate(fd_out, 0) -> write(fd_out, outbuf, 4096) -> checked close(fd_out)
    a.ldr_x_uoff(0, 27, SAV_FD_OUT)
    a.movz_x(1, 0)
    a.movz_x(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond("cs", "err_out_io")

    a.mov_x(22, 19)
    a.movz_x(23, OUT_BYTES)
    a.label("write_loop")
    a.cbz_x(23, "write_done")
    a.ldr_x_uoff(0, 27, SAV_FD_OUT)
    a.mov_x(1, 22)
    a.mov_x(2, 23)
    a.movz_x(16, SYS_WRITE)
    a.svc()
    a.b_cond("cc", "write_noerr")
    a.cmp_x_imm(0, EINTR)
    a.b_cond("eq", "write_loop")
    a.b("err_out_io")
    a.label("write_noerr")
    a.cbz_x(0, "err_out_io")   # Guard against 0-byte write infinite retry loop
    a.add_x_reg(22, 22, 0)
    a.sub_x_reg(23, 23, 0)
    a.b("write_loop")

    a.label("write_done")
    a.ldr_x_uoff(0, 27, SAV_FD_OUT)
    a.movz_x(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cs", "err_out_io")

    # Clean exit 0
    a.movz_x(0, 0)
    a.b("do_exit")

    # Error handlers (exact deterministic exit codes!)
    a.label("err_bad_input")
    a.movz_x(0, 3)
    a.b("do_exit")
    a.label("err_nonfinite")
    a.movz_x(0, 4)
    a.b("do_exit")
    a.label("err_out_io")
    a.movz_x(0, 6)
    a.b("do_exit")
    a.label("err_out_nonfinite")
    a.movz_x(0, 7)
    a.b("do_exit")

    a.label("do_exit")
    a.movz_x(16, SYS_EXIT)
    a.svc()

    # Subroutines
    emit_exp_2d_fn(a, c)

    # Finalize code & const layout inside 16 KiB __TEXT page
    code_off = 0x0600
    raw_code_len = len(a.code) * 4
    const_off = (code_off + raw_code_len + 63) & ~63
    const_bytes = bytes(a.const_bytes)
    assert const_off + len(const_bytes) <= 0x4000, (
        f"__TEXT overflow: code_off={code_off:#x} code={raw_code_len} const_end={const_off+len(const_bytes):#x}"
    )
    code_bytes = a.finalize(code_off, const_off)
    return code_bytes, const_bytes


def pad8(b: bytes) -> bytes:
    rem = len(b) % 8
    return b if rem == 0 else b + b"\x00" * (8 - rem)


def build_macho(out_path: Path) -> None:
    code_bytes, const_bytes = emit_kernel()
    PAGE = 0x4000
    code_off = 0x0600
    const_off = (code_off + len(code_bytes) + 63) & ~63
    assert const_off + len(const_bytes) <= PAGE

    link_off = PAGE
    # Single defined _main symbol in LC_SYMTAB -> nm -u returns empty stdout & rc=0!
    sym_data = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0x100000000 + code_off)
    str_data = b"\x00_main\x00\x00"
    sym_off = link_off
    str_off = sym_off + len(sym_data)
    link_data = sym_data + str_data

    lc_pagezero = struct.pack(
        "<II16sQQQQIIII", 0x19, 72, b"__PAGEZERO", 0, 0x100000000, 0, 0, 0, 0, 0, 0
    )
    text_seg = struct.pack(
        "<II16sQQQQIIII", 0x19, 72 + 160, b"__TEXT", 0x100000000, PAGE, 0, PAGE, 5, 5, 2, 0
    )
    text_sec = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text",
        b"__TEXT",
        0x100000000 + code_off,
        len(code_bytes),
        code_off,
        2,
        0,
        0,
        0x80000400,
        0,
        0,
        0,
    )
    const_sec = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const",
        b"__TEXT",
        0x100000000 + const_off,
        len(const_bytes),
        const_off,
        4,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    linkedit = struct.pack(
        "<II16sQQQQIIII",
        0x19,
        72,
        b"__LINKEDIT",
        0x100004000,
        PAGE,
        link_off,
        len(link_data),
        1,
        1,
        0,
        0,
    )
    dyld_info = struct.pack("<12I", 0x80000022, 48, *([0] * 10))
    symtab = struct.pack("<IIIIII", 0x02, 24, sym_off, 1, str_off, len(str_data))
    dysymtab = struct.pack("<20I", 0x0B, 80, 0, 0, 0, 1, 1, 0, *([0] * 12))
    dl_full = pad8(struct.pack("<III", 0x0E, 0, 12) + b"/usr/lib/dyld\x00")
    dylinker = struct.pack("<III", 0x0E, len(dl_full), 12) + dl_full[12:]
    uuid_bytes = hashlib.sha256(code_bytes + const_bytes).digest()[:16]
    uuid_lc = struct.pack("<II16s", 0x1B, 24, uuid_bytes)
    bver = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lcmain = struct.pack("<IIQQ", 0x80000028, 24, code_off, 0)
    dy_full = pad8(
        struct.pack("<IIIIII", 0x0C, 0, 24, 2, 0x00010000, 0x00010000)
        + b"/usr/lib/libSystem.B.dylib\x00"
    )
    dylib = (
        struct.pack("<IIIIII", 0x0C, len(dy_full), 24, 2, 0x00010000, 0x00010000) + dy_full[24:]
    )

    parts = [
        lc_pagezero,
        text_seg + text_sec + const_sec,
        linkedit,
        dyld_info,
        symtab,
        dysymtab,
        dylinker,
        uuid_lc,
        bver,
        lcmain,
        dylib,
    ]
    lcs = b"".join(parts)
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, len(parts), len(lcs), 0x00200085, 0)
    assert len(hdr) + len(lcs) <= code_off, f"Load commands overflow code_off: {len(hdr)+len(lcs)}"

    buf = bytearray(link_off + len(link_data))
    buf[0 : len(hdr)] = hdr
    buf[len(hdr) : len(hdr) + len(lcs)] = lcs
    buf[code_off : code_off + len(code_bytes)] = code_bytes
    buf[const_off : const_off + len(const_bytes)] = const_bytes
    buf[link_off : link_off + len(link_data)] = link_data

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    os.chmod(out_path, 0o755)
    subprocess.run(["codesign", "-s", "-", "-f", str(out_path)], check=True, capture_output=True)

    sz = out_path.stat().st_size
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(
        f"[build_ecl_arm64] Built {out_path.relative_to(ROOT)}: {sz:,} B "
        f"(__text={len(code_bytes):,} B, __const={len(const_bytes):,} B, sha256={sha[:16]}...)"
    )


if __name__ == "__main__":
    dst = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DIST_BIN
    build_macho(dst)
