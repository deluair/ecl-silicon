#!/usr/bin/env python3
"""Fetch, verify, and canonically process real SEC Form ABS-EE (Reg AB II) auto-loan microdata.

Primary Source:
  U.S. Securities and Exchange Commission (SEC) EDGAR Form ABS-EE Exhibit EX-102
  (17 CFR § 229.1125, Schedule AL asset-level auto-loan monthly performance tapes):
    1. 6 consecutive monthly filings of Bridgecrest Lending Auto Securitization Trust 2025-1
       (CIK 0002050168, filed 2026-07-15 through 2026-12-23, reporting Jun–Nov 2026)
       -> real loan-month delinquency transitions (1st-order & 2nd-order triples) and
          realized charge-off / recovery statistics.
    2. November 2026 active loan portfolio snapshot (filed 2026-12-23, reporting 11-01-2026
       to 11-30-2026) across 6 Bridgecrest Lending Auto Securitization Trusts:
       BLAST 2025-1, 2025-2, 2025-3, 2025-4, 2026-3, and 2026-4.

Usage:
  python scripts/fetch_data.py                          # default: fail-closed --verify
  python scripts/fetch_data.py --verify                 # strict exact-set verification under data/
  python scripts/fetch_data.py --refresh                # download/check XMLs & compare vs pins
  python scripts/fetch_data.py --refresh --update-pins  # regenerate & update manifest pins
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.json"

NS = "{http://www.sec.gov/edgar/document/absee/autoloan/assetdata}"
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "deluair-ecl-silicon research@example.org")

# 6 consecutive monthly ABS-EE filings for transition panel (BLAST 2025-1, reporting Jun–Nov 2026)
TRANSITION_FILINGS = [
    {
        "trust": "BLAST_2025_1",
        "cik": "2050168",
        "filing_date": "2026-07-15",
        "reporting_month": "2026-06",
        "accession": "0001104659-26-083795",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_1_2026-07-15_exh_102.xml",
    },
    {
        "trust": "BLAST_2025_1",
        "cik": "2050168",
        "filing_date": "2026-08-17",
        "reporting_month": "2026-07",
        "accession": "0001104659-26-097653",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_1_2026-08-17_exh_102.xml",
    },
    {
        "trust": "BLAST_2025_1",
        "cik": "2050168",
        "filing_date": "2026-09-15",
        "reporting_month": "2026-08",
        "accession": "0001104659-26-107779",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_1_2026-09-15_exh_102.xml",
    },
    {
        "trust": "BLAST_2025_1",
        "cik": "2050168",
        "filing_date": "2026-10-15",
        "reporting_month": "2026-09",
        "accession": "0001104659-26-116061",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_1_2026-10-15_exh_102.xml",
    },
    {
        "trust": "BLAST_2025_1",
        "cik": "2050168",
        "filing_date": "2026-11-16",
        "reporting_month": "2026-10",
        "accession": "0001104659-26-127836",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_1_2026-11-16_exh_102.xml",
    },
    {
        "trust": "BLAST_2025_1",
        "cik": "2050168",
        "filing_date": "2026-12-23",
        "reporting_month": "2026-11",
        "accession": "0001104659-26-140427",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_1_2026-12-23_exh_102.xml",
    },
]

# Additional 5 Bridgecrest trusts for the November 2026 active loan snapshot (all filed 2026-12-23)
PORTFOLIO_EXTRA_FILINGS = [
    {
        "trust": "BLAST_2025_2",
        "cik": "2059166",
        "filing_date": "2026-12-23",
        "reporting_month": "2026-11",
        "accession": "0001104659-26-140437",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_2_2026-12-23_exh_102.xml",
    },
    {
        "trust": "BLAST_2025_3",
        "cik": "2075766",
        "filing_date": "2026-12-23",
        "reporting_month": "2026-11",
        "accession": "0001104659-26-140440",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_3_2026-12-23_exh_102.xml",
    },
    {
        "trust": "BLAST_2025_4",
        "cik": "2086742",
        "filing_date": "2026-12-23",
        "reporting_month": "2026-11",
        "accession": "0001104659-26-140442",
        "filename": "exh_102.xml",
        "local_raw": "blast2025_4_2026-12-23_exh_102.xml",
    },
    {
        "trust": "BLAST_2026_3",
        "cik": "2138886",
        "filing_date": "2026-12-23",
        "reporting_month": "2026-11",
        "accession": "0001104659-26-140452",
        "filename": "exh_102.xml",
        "local_raw": "blast2026_3_2026-12-23_exh_102.xml",
    },
    {
        "trust": "BLAST_2026_4",
        "cik": "2151184",
        "filing_date": "2026-12-23",
        "reporting_month": "2026-11",
        "accession": "0001104659-26-140458",
        "filename": "exh_102.xml",
        "local_raw": "blast2026_4_2026-12-23_exh_102.xml",
    },
]

COHORT_LABELS = [
    "Deep Subprime (Score < 520 / Unscored)",
    "Subprime Low (520-569)",
    "Subprime Mid (570-619)",
    "Near-Prime+ (Score >= 620)",
]

STATE_LABELS = ["Current", "31-59_DPD", "60-89_DPD", "90+_DPD", "Prepay_PaidOff", "Default"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_deterministic_gzip(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("wb") as raw_f,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=6, mtime=0) as gz,
    ):
        gz.write(payload)


def score_to_cohort(score_str: str) -> int:
    try:
        sc = int(float(score_str))
    except (ValueError, TypeError):
        return 0
    if sc <= 0 or sc < 520:
        return 0
    if sc < 570:
        return 1
    if sc < 620:
        return 2
    return 3


def classify_state(end_bal: float, dpd: int, zbc: str, co_amt: float) -> int:
    """Classify loan-month state using strict > 30 DPD threshold (IFRS 9 §5.5.11)."""
    if zbc == "4" or co_amt > 0.0:
        return 5  # Default / Charged-Off (absorbing)
    if zbc == "1" or (end_bal <= 0.0 and zbc not in ("2", "3")):
        return 4  # Prepay / Paid-Off (absorbing)
    if zbc in ("2", "3"):
        return -1  # Repurchased / non-credit exit (excluded)
    if dpd >= 90:
        return 3  # 90+ DPD (Stage 3 backstop)
    if dpd >= 60:
        return 2  # 60-89 DPD (Stage 2)
    if dpd > 30:
        return 1  # 31-59 DPD (strictly > 30 DPD per IFRS 9 §5.5.11)
    return 0  # Current / <= 30 DPD (Stage 1)


def filing_pin_key(meta: dict) -> str:
    return f"{meta['accession']}/{meta['filename']}"


def filing_url(meta: dict) -> str:
    acc_nodash = meta["accession"].replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{meta['cik']}/{acc_nodash}/{meta['filename']}"


def download_filing(meta: dict, pinned_upstream: dict[str, dict] | None) -> tuple[Path, str, int]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / meta["local_raw"]
    url = filing_url(meta)
    pin_key = filing_pin_key(meta)
    pin = pinned_upstream.get(pin_key) if pinned_upstream else None

    if dest.exists():
        digest = sha256_file(dest)
        nbytes = dest.stat().st_size
        if pin is not None and (digest != pin["sha256"] or nbytes != pin["bytes"]):
            raise RuntimeError(
                f"Cached XML {dest.name} failed pinned SHA-256 verification: "
                f"expected ({pin['bytes']}, {pin['sha256']}), got ({nbytes}, {digest})"
            )
        print(f"  verified cached raw {meta['local_raw']} ({nbytes:,} B)")
        return dest, digest, nbytes

    req = urllib.request.Request(
        url,
        headers={"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
    dest.write_bytes(raw)
    digest = sha256_file(dest)
    nbytes = len(raw)
    if pin is not None and (digest != pin["sha256"] or nbytes != pin["bytes"]):
        raise RuntimeError(
            f"Downloaded SEC XML {meta['local_raw']} differs from pinned SHA-256: "
            f"expected ({pin['bytes']}, {pin['sha256']}), got ({nbytes}, {digest})"
        )
    print(f"  downloaded {meta['local_raw']} ({nbytes:,} B in {time.perf_counter()-t0:.2f}s)")
    time.sleep(0.15)
    return dest, digest, nbytes


def parse_transition_month(xml_path: Path) -> tuple[dict[str, tuple[int, int, float, float]], dict]:
    """Return per-asset (state, cohort, chargeoff_amt, recovery_amt) plus month summary."""
    recs: dict[str, tuple[int, int, float, float]] = {}
    co_pos_by_cohort = [0.0, 0.0, 0.0, 0.0]
    rec_pos_by_cohort = [0.0, 0.0, 0.0, 0.0]
    co_net_by_cohort = [0.0, 0.0, 0.0, 0.0]
    rec_net_by_cohort = [0.0, 0.0, 0.0, 0.0]
    co_cnt = 0
    neg_co_cnt = 0
    neg_rec_cnt = 0
    n_tot = 0
    n_active_beg = 0

    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag == NS + "assets":
            n_tot += 1
            aid = (elem.findtext(NS + "assetNumber") or "").strip()
            beg = float(elem.findtext(NS + "reportingPeriodBeginningLoanBalanceAmount") or 0.0)
            end = float(elem.findtext(NS + "reportingPeriodActualEndBalanceAmount") or 0.0)
            dpd = int(float(elem.findtext(NS + "currentDelinquencyStatus") or 0))
            zbc = (elem.findtext(NS + "zeroBalanceCode") or "").strip()
            co = float(elem.findtext(NS + "chargedoffPrincipalAmount") or 0.0)
            rec = float(elem.findtext(NS + "recoveredAmount") or 0.0)
            cohort = score_to_cohort(elem.findtext(NS + "obligorCreditScore") or "")

            if beg > 0.0:
                n_active_beg += 1
            if co != 0.0:
                co_net_by_cohort[cohort] += co
                if co > 0.0:
                    co_pos_by_cohort[cohort] += co
                    co_cnt += 1
                else:
                    neg_co_cnt += 1
            if rec != 0.0:
                rec_net_by_cohort[cohort] += rec
                if rec > 0.0:
                    rec_pos_by_cohort[cohort] += rec
                else:
                    neg_rec_cnt += 1

            st = classify_state(end, dpd, zbc, co)
            recs[aid] = (st, cohort, co, rec)
            elem.clear()

    summary = {
        "total_assets": n_tot,
        "active_beginning": n_active_beg,
        "chargeoff_events": co_cnt,
        "negative_chargeoff_events": neg_co_cnt,
        "negative_recovery_events": neg_rec_cnt,
        "chargeoff_usd_gross_positive": round(sum(co_pos_by_cohort), 2),
        "recovery_usd_gross_positive": round(sum(rec_pos_by_cohort), 2),
        "chargeoff_usd_signed_net": round(sum(co_net_by_cohort), 2),
        "recovery_usd_signed_net": round(sum(rec_net_by_cohort), 2),
        "co_pos_by_cohort": co_pos_by_cohort,
        "rec_pos_by_cohort": rec_pos_by_cohort,
        "co_net_by_cohort": co_net_by_cohort,
        "rec_net_by_cohort": rec_net_by_cohort,
    }
    return recs, summary


def parse_active_portfolio(
    xml_path: Path, trust_name: str, cohort_lgd: list[float]
) -> tuple[list[tuple], dict[str, int]]:
    """Extract every active loan in the November 2026 reporting snapshot + data-audit counts."""
    rows = []
    audit = {
        "dpd_eq_30_stage1_count": 0,
        "missing_dpd_mapped_current_count": 0,
        "expired_term_assigned_12m_count": 0,
        "missing_rem_term_filled_36m_count": 0,
        "missing_ltv_filled_1p25_count": 0,
        "missing_eir_filled_0p18_count": 0,
        "clipped_eir_count": 0,
        "clipped_ltv_count": 0,
    }
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag == NS + "assets":
            end = float(elem.findtext(NS + "reportingPeriodActualEndBalanceAmount") or 0.0)
            zbc = (elem.findtext(NS + "zeroBalanceCode") or "").strip()
            co = float(elem.findtext(NS + "chargedoffPrincipalAmount") or 0.0)
            if end > 0.0 and zbc == "" and co <= 0.0:
                aid = (elem.findtext(NS + "assetNumber") or "").strip()
                orig_dt = (elem.findtext(NS + "originationDate") or "01/2025").strip()
                orig_year = orig_dt[-4:] if len(orig_dt) >= 4 and orig_dt[-4:].isdigit() else "2025"
                orig_amt = float(elem.findtext(NS + "originalLoanAmount") or end)
                veh_val = float(elem.findtext(NS + "vehicleValueAmount") or 0.0)
                if veh_val > 100.0:
                    ltv_raw = orig_amt / veh_val
                else:
                    ltv_raw = 1.25
                    audit["missing_ltv_filled_1p25_count"] += 1
                ltv = max(0.30, min(2.50, ltv_raw))
                if ltv != ltv_raw:
                    audit["clipped_ltv_count"] += 1

                score_txt = (elem.findtext(NS + "obligorCreditScore") or "").strip()
                cohort = score_to_cohort(score_txt)

                eir_txt = (
                    elem.findtext(NS + "reportingPeriodInterestRatePercentage")
                    or elem.findtext(NS + "originalInterestRatePercentage")
                    or ""
                ).strip()
                if eir_txt:
                    eir_raw = float(eir_txt)
                else:
                    eir_raw = 0.18
                    audit["missing_eir_filled_0p18_count"] += 1
                # Normalize if reported as percentage points > 1.0 (SEC Reg AB II uses decimal e.g. 0.2145)
                if eir_raw > 1.0:
                    eir_raw /= 100.0
                eir = max(0.005, min(0.36, eir_raw))
                if eir != eir_raw:
                    audit["clipped_eir_count"] += 1

                rem_txt = (elem.findtext(NS + "remainingTermToMaturityNumber") or "").strip()
                if rem_txt:
                    rem_raw = int(float(rem_txt))
                else:
                    rem_raw = 36
                    audit["missing_rem_term_filled_36m_count"] += 1
                # Past-maturity active balances (rem <= 0) get 12m remaining workout horizon; cap at 120m
                if rem_raw <= 0:
                    rem_term = 12
                    audit["expired_term_assigned_12m_count"] += 1
                else:
                    rem_term = min(120, rem_raw)

                dpd_txt = (elem.findtext(NS + "currentDelinquencyStatus") or "").strip()
                if dpd_txt:
                    dpd = int(float(dpd_txt))
                else:
                    dpd = 0
                    audit["missing_dpd_mapped_current_count"] += 1

                if dpd == 30:
                    audit["dpd_eq_30_stage1_count"] += 1

                # Strict IFRS 9 §5.5.11 > 30 DPD backstop for Stage 2; >= 90 DPD for Stage 3
                if dpd >= 90:
                    state = 3
                elif dpd >= 60:
                    state = 2
                elif dpd > 30:
                    state = 1
                else:
                    state = 0

                # Empirical cohort LGD adjusted for collateral LTV around pool mean LTV (~1.25)
                base_lgd = cohort_lgd[cohort]
                lgd = max(0.25, min(0.95, base_lgd * (0.85 + 0.12 * min(ltv, 2.0))))

                rows.append((
                    f"{trust_name}:{aid}",
                    trust_name,
                    orig_year,
                    cohort,
                    state,
                    round(end, 2),
                    round(eir, 6),
                    rem_term,
                    round(ltv, 4),
                    round(lgd, 6),
                ))
            elem.clear()
    rows.sort(key=lambda r: r[0])
    return rows, audit


def do_refresh(update_pins: bool = False) -> int:
    existing_manifest = None
    pinned_upstream = None
    if MANIFEST_PATH.exists():
        existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        pinned_upstream = existing_manifest.get("upstream_raw_sha256", {})

    print("[refresh] Verifying / downloading pinned SEC Form ABS-EE EX-102 filings (Reg AB II)...")
    all_filings = TRANSITION_FILINGS + PORTFOLIO_EXTRA_FILINGS
    provenance_filings = []
    raw_paths: dict[str, Path] = {}

    for meta in all_filings:
        p, digest, nbytes = download_filing(meta, None if update_pins else pinned_upstream)
        raw_paths[meta["local_raw"]] = p
        provenance_filings.append({
            "trust": meta["trust"],
            "cik": meta["cik"],
            "filing_date": meta["filing_date"],
            "reporting_month": meta["reporting_month"],
            "accession": meta["accession"],
            "url": filing_url(meta),
            "raw_bytes": nbytes,
            "raw_sha256": digest,
        })

    print("[refresh] Parsing 6 consecutive monthly filings of BLAST 2025-1 for transitions & LGD...")
    month_recs = []
    co_pos_tot = [0.0, 0.0, 0.0, 0.0]
    rec_pos_tot = [0.0, 0.0, 0.0, 0.0]
    co_net_tot = [0.0, 0.0, 0.0, 0.0]
    rec_net_tot = [0.0, 0.0, 0.0, 0.0]
    neg_co_total = 0
    neg_rec_total = 0
    monthly_summaries = []

    for meta in TRANSITION_FILINGS:
        recs, summ = parse_transition_month(raw_paths[meta["local_raw"]])
        month_recs.append((meta["reporting_month"], recs))
        for c in range(4):
            co_pos_tot[c] += summ["co_pos_by_cohort"][c]
            rec_pos_tot[c] += summ["rec_pos_by_cohort"][c]
            co_net_tot[c] += summ["co_net_by_cohort"][c]
            rec_net_tot[c] += summ["rec_net_by_cohort"][c]
        neg_co_total += summ["negative_chargeoff_events"]
        neg_rec_total += summ["negative_recovery_events"]
        monthly_summaries.append({
            "reporting_month": meta["reporting_month"],
            "filing_date": meta["filing_date"],
            "total_assets": summ["total_assets"],
            "active_beginning": summ["active_beginning"],
            "chargeoff_events": summ["chargeoff_events"],
            "negative_chargeoff_events": summ["negative_chargeoff_events"],
            "negative_recovery_events": summ["negative_recovery_events"],
            "chargeoff_usd_signed_net": summ["chargeoff_usd_signed_net"],
            "recovery_usd_signed_net": summ["recovery_usd_signed_net"],
            "chargeoff_usd_gross_positive": summ["chargeoff_usd_gross_positive"],
            "recovery_usd_gross_positive": summ["recovery_usd_gross_positive"],
        })

    pool_co_pos = sum(co_pos_tot)
    pool_rec_pos = sum(rec_pos_tot)
    pool_co_net = sum(co_net_tot)
    pool_rec_net = sum(rec_net_tot)
    pool_lgd_gross = max(0.25, min(0.95, 1.0 - (pool_rec_pos / pool_co_pos))) if pool_co_pos > 0 else 0.68
    pool_lgd_signed = max(0.25, min(0.95, 1.0 - (pool_rec_net / pool_co_net))) if pool_co_net > 0 else 0.68

    # Fixed 0.80/0.20 linear shrinkage of cohort signed-net LGD toward pool signed-net LGD
    cohort_lgd = []
    for c in range(4):
        if co_net_tot[c] > 0:
            c_lgd = 1.0 - (rec_net_tot[c] / co_net_tot[c])
            cohort_lgd.append(round(max(0.30, min(0.92, 0.80 * c_lgd + 0.20 * pool_lgd_signed)), 6))
        else:
            cohort_lgd.append(round(pool_lgd_signed, 6))

    print(
        f"  BLAST 2025-1 6-month signed-net charge-offs=${pool_co_net:,.2f}, recoveries=${pool_rec_net:,.2f} "
        f"(signed LGD={100*pool_lgd_signed:.4f}%, gross-positive LGD={100*pool_lgd_gross:.4f}%), "
        f"cohort LGDs (fixed 0.8/0.2 shrinkage)={cohort_lgd}"
    )

    # Extract all observed loan-month transitions (t -> t+1) with optional s_prev (t-1)
    trans_buf = io.StringIO()
    tw = csv.writer(trans_buf, lineterminator="\n")
    tw.writerow(["month_pair", "cohort", "s_prev", "s_curr", "s_next"])
    n_trans = 0
    n_triples = 0
    for m in range(len(month_recs) - 1):
        mpair = f"{month_recs[m][0]}_{month_recs[m+1][0]}"
        r_curr = month_recs[m][1]
        r_next = month_recs[m + 1][1]
        r_prev = month_recs[m - 1][1] if m > 0 else None
        for aid in sorted(r_curr.keys()):
            s_curr, cohort, _, _ = r_curr[aid]
            if s_curr not in (0, 1, 2, 3):
                continue
            nxt = r_next.get(aid)
            if nxt is None or nxt[0] < 0:
                continue
            s_next = nxt[0]
            s_prev = -1
            if r_prev is not None:
                prv = r_prev.get(aid)
                if prv is not None and prv[0] in (0, 1, 2, 3):
                    s_prev = prv[0]
                    n_triples += 1
            tw.writerow([mpair, cohort, s_prev, s_curr, s_next])
            n_trans += 1

    trans_path = PROC_DIR / "blast2025_1_transitions.csv.gz"
    write_deterministic_gzip(trans_path, trans_buf.getvalue().encode("utf-8"))
    print(f"  wrote {trans_path.relative_to(ROOT)}: {n_trans:,} transitions ({n_triples:,} 2nd-order triples)")

    # Extract November 2026 active loan portfolio across all 6 Bridgecrest trusts
    print("[refresh] Parsing November 2026 active loan snapshot across 6 BLAST trusts (strict >30 DPD Stage 2)...")
    nov_filings = [TRANSITION_FILINGS[-1]] + PORTFOLIO_EXTRA_FILINGS
    portfolio_rows = []
    trust_counts = {}
    portfolio_audit: dict[str, int] = {}
    for meta in nov_filings:
        rows, aud = parse_active_portfolio(raw_paths[meta["local_raw"]], meta["trust"], cohort_lgd)
        trust_counts[meta["trust"]] = len(rows)
        portfolio_rows.extend(rows)
        for k, v in aud.items():
            portfolio_audit[k] = portfolio_audit.get(k, 0) + v
        print(f"  {meta['trust']}: {len(rows):,} active loans (dpd==30 -> Stage 1: {aud['dpd_eq_30_stage1_count']})")

    port_buf = io.StringIO()
    pw = csv.writer(port_buf, lineterminator="\n")
    pw.writerow(["loan_id", "trust", "orig_year", "cohort", "state", "ead", "eir", "rem_term", "ltv", "lgd"])
    pw.writerows(portfolio_rows)
    port_path = PROC_DIR / "blast_nov2026_portfolio.csv.gz"
    write_deterministic_gzip(port_path, port_buf.getvalue().encode("utf-8"))
    total_ead = sum(r[5] for r in portfolio_rows)
    ead_weighted_lgd = sum(r[5] * r[9] for r in portfolio_rows) / total_ead
    print(
        f"  wrote {port_path.relative_to(ROOT)}: {len(portfolio_rows):,} active loans, "
        f"total EAD=${total_ead:,.2f}, EAD-weighted modeled LGD={100*ead_weighted_lgd:.4f}%"
    )
    print(f"  data audit: {portfolio_audit}")

    prov_obj = {
        "dataset": "SEC Form ABS-EE Exhibit EX-102 (Bridgecrest Lending Auto Securitization Trust Shelf)",
        "regulation": "SEC Regulation AB II (17 CFR 229.1125, Schedule AL)",
        "transition_panel": {
            "trust": "Bridgecrest Lending Auto Securitization Trust 2025-1 (CIK 0002050168)",
            "reporting_months": [m["reporting_month"] for m in TRANSITION_FILINGS],
            "transitions_observed": n_trans,
            "second_order_triples": n_triples,
            "negative_chargeoff_events_6m": neg_co_total,
            "negative_recovery_events_6m": neg_rec_total,
            "chargeoff_usd_signed_net_6m": round(pool_co_net, 2),
            "recovery_usd_signed_net_6m": round(pool_rec_net, 2),
            "chargeoff_usd_gross_positive_6m": round(pool_co_pos, 2),
            "recovery_usd_gross_positive_6m": round(pool_rec_pos, 2),
            "pool_empirical_lgd_signed_net": round(pool_lgd_signed, 6),
            "pool_empirical_lgd_gross_positive": round(pool_lgd_gross, 6),
            "cohort_lgd_shrinkage_method": "fixed_0.80_0.20_toward_signed_net_pool_lgd",
            "cohort_empirical_lgd": cohort_lgd,
            "cohort_labels": COHORT_LABELS,
            "state_labels": STATE_LABELS,
            "dpd_stage2_rule": "strictly_greater_than_30_dpd_IFRS9_5.5.11",
            "monthly_summaries": monthly_summaries,
        },
        "portfolio_snapshot": {
            "reporting_month": "2026-11",
            "filing_date": "2026-12-23",
            "trust_active_loan_counts": trust_counts,
            "total_active_loans": len(portfolio_rows),
            "total_ead_usd": round(total_ead, 2),
            "ead_weighted_modeled_lgd": round(ead_weighted_lgd, 6),
            "data_hygiene_audit": portfolio_audit,
        },
        "upstream_sec_filings": provenance_filings,
    }
    prov_path = PROC_DIR / "sec_absee_provenance.json"
    prov_path.write_text(json.dumps(prov_obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Build strict exact-set manifest over ALL files in data/processed/
    tracked_files = sorted(
        p.relative_to(ROOT).as_posix()
        for p in PROC_DIR.rglob("*")
        if p.is_file()
    )
    new_files_table = {
        rel: {
            "bytes": (ROOT / rel).stat().st_size,
            "sha256": sha256_file(ROOT / rel),
        }
        for rel in tracked_files
    }
    new_upstream_table = {
        f"{f['accession']}/{f['url'].split('/')[-1]}": {
            "trust": f["trust"],
            "filing_date": f["filing_date"],
            "reporting_month": f["reporting_month"],
            "url": f["url"],
            "bytes": f["raw_bytes"],
            "sha256": f["raw_sha256"],
        }
        for f in provenance_filings
    }

    if existing_manifest is not None and not update_pins:
        old_files = existing_manifest.get("files", {})
        old_up = existing_manifest.get("upstream_raw_sha256", {})
        if new_files_table != old_files or new_upstream_table != old_up:
            print(
                "ERROR: Regenerated files or upstream XMLs differ from committed data/manifest.json!\n"
                "Re-run with --refresh --update-pins if this schema/data update is intentional.",
                file=sys.stderr,
            )
            return 5
        print("[refresh] OK: Regenerated files match committed data/manifest.json bit-for-bit.")
        return 0

    manifest = {
        "schema_version": 2,
        "dataset_name": "SEC Form ABS-EE Bridgecrest Auto Loan Delinquency & ECL Dataset (Jun-Nov 2026)",
        "source_agency": "U.S. Securities and Exchange Commission (EDGAR)",
        "checked_date": "2026-12-24",
        "files": new_files_table,
        "upstream_raw_sha256": new_upstream_table,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[refresh] Wrote immutable manifest at {MANIFEST_PATH.relative_to(ROOT)} ({len(tracked_files)} files pinned).")
    return 0


def do_verify() -> int:
    """Fail-closed exact-set verification over ALL paths under data/ and upstream XML pins."""
    if not MANIFEST_PATH.exists():
        print(f"ERROR: Missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 2
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_files: dict[str, dict] = manifest.get("files", {})
    expected_upstream: dict[str, dict] = manifest.get("upstream_raw_sha256", {})
    if not expected_files or not expected_upstream:
        print("ERROR: Manifest missing files or upstream_raw_sha256 table", file=sys.stderr)
        return 2

    # 1. Fail closed on ANY unexpected entry anywhere under data/ (including .bin, dotfiles, subdirs, symlinks)
    all_filings = TRANSITION_FILINGS + PORTFOLIO_EXTRA_FILINGS
    local_raw_to_pin = {m["local_raw"]: filing_pin_key(m) for m in all_filings}
    allowed_top_files = {"data/manifest.json", "data/benchmark_results.json"}
    allowed_dirs = {"data/processed", "data/raw"}

    actual_proc_files: list[str] = []
    actual_raw_files: list[Path] = []
    for p in sorted(DATA_DIR.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_symlink():
            print(f"ERROR: Symlink forbidden under data/: {rel}", file=sys.stderr)
            return 3
        if p.is_dir():
            if rel not in allowed_dirs:
                print(f"ERROR: Unexpected subdirectory under data/: {rel}", file=sys.stderr)
                return 3
            continue
        if p.parent == DATA_DIR:
            if rel not in allowed_top_files:
                print(f"ERROR: Unexpected top-level file under data/: {rel}", file=sys.stderr)
                return 3
        elif p.parent == PROC_DIR:
            actual_proc_files.append(rel)
        elif p.parent == RAW_DIR:
            actual_raw_files.append(p)
        else:
            print(f"ERROR: Unexpected nested file under data/: {rel}", file=sys.stderr)
            return 3

    # 2. Exact file set equality in data/processed/ (no exemptions for .bin or dotfiles!)
    expected_sorted = sorted(expected_files.keys())
    if sorted(actual_proc_files) != expected_sorted:
        missing = sorted(set(expected_sorted) - set(actual_proc_files))
        extra = sorted(set(actual_proc_files) - set(expected_sorted))
        print(f"ERROR: Exact file set mismatch under data/processed/! missing={missing} extra={extra}", file=sys.stderr)
        return 3

    for rel in expected_sorted:
        p = ROOT / rel
        exp = expected_files[rel]
        got_bytes = p.stat().st_size
        got_sha = sha256_file(p)
        if got_bytes != exp["bytes"] or got_sha != exp["sha256"]:
            print(
                f"ERROR: Hash/size mismatch for {rel}: "
                f"expected ({exp['bytes']}, {exp['sha256']}), got ({got_bytes}, {got_sha})",
                file=sys.stderr,
            )
            return 4

    # 3. Validate upstream XML pin table against code filing registry & provenance JSON
    expected_pin_keys = sorted(filing_pin_key(m) for m in all_filings)
    if sorted(expected_upstream.keys()) != expected_pin_keys:
        print("ERROR: Manifest upstream_raw_sha256 keys do not match pinned SEC filing list", file=sys.stderr)
        return 4

    prov_path = PROC_DIR / "sec_absee_provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov_filings = prov.get("upstream_sec_filings", [])
    prov_map = {f"{f['accession']}/{f['url'].split('/')[-1]}": f for f in prov_filings}
    if sorted(prov_map.keys()) != expected_pin_keys:
        print("ERROR: Provenance upstream_sec_filings keys do not match manifest", file=sys.stderr)
        return 4
    for key in expected_pin_keys:
        m_ent = expected_upstream[key]
        p_ent = prov_map[key]
        if (
            m_ent["sha256"] != p_ent["raw_sha256"]
            or m_ent["bytes"] != p_ent["raw_bytes"]
            or m_ent["url"] != p_ent["url"]
        ):
            print(f"ERROR: Upstream XML pin mismatch between manifest and provenance for {key}", file=sys.stderr)
            return 4

    # 4. If any local raw XMLs are cached in data/raw/, verify every single file fail-closed!
    for raw_p in actual_raw_files:
        pin_k = local_raw_to_pin.get(raw_p.name)
        if pin_k is None:
            print(f"ERROR: Unexpected unpinned file in data/raw/: {raw_p.name}", file=sys.stderr)
            return 3
        pin = expected_upstream[pin_k]
        got_bytes = raw_p.stat().st_size
        got_sha = sha256_file(raw_p)
        if got_bytes != pin["bytes"] or got_sha != pin["sha256"]:
            print(
                f"ERROR: Cached raw XML mismatch for {raw_p.name}: "
                f"expected ({pin['bytes']}, {pin['sha256']}), got ({got_bytes}, {got_sha})",
                file=sys.stderr,
            )
            return 4

    print(
        f"[verify] OK: {len(expected_sorted)} pinned files under data/processed/ + "
        f"{len(expected_pin_keys)} upstream SEC XML pins verified fail-closed."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or refresh pinned SEC Form ABS-EE credit data.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        help="Fail-closed read-only verification of exact file set and SHA-256 hashes (default).",
    )
    group.add_argument(
        "--refresh",
        action="store_true",
        help="Download/verify pinned SEC EDGAR EX-102 XMLs and regenerate derived datasets.",
    )
    parser.add_argument(
        "--update-pins",
        action="store_true",
        help="With --refresh, allow updating data/manifest.json pins after intentional schema changes.",
    )
    args = parser.parse_args()
    if args.refresh:
        return do_refresh(update_pins=args.update_pins)
    return do_verify()


if __name__ == "__main__":
    raise SystemExit(main())
