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
  python scripts/fetch_data.py            # default: read-only --verify against data/manifest.json
  python scripts/fetch_data.py --verify   # explicit read-only verification of exact file set & SHA-256
  python scripts/fetch_data.py --refresh  # download pinned SEC EDGAR XMLs and regenerate derived files
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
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
SEC_USER_AGENT = "ECLSiliconResearch contact@bdpolicylab.com"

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

STATE_LABELS = ["Current", "30_DPD", "60_DPD", "90+_DPD", "Prepay_PaidOff", "Default"]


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
    if zbc == "4" or co_amt > 0.0:
        return 5  # Default / Charged-Off (absorbing)
    if zbc == "1" or (end_bal <= 0.0 and zbc not in ("2", "3")):
        return 4  # Prepay / Paid-Off (absorbing)
    if zbc in ("2", "3"):
        return -1  # Repurchased / non-credit exit (excluded)
    if dpd >= 90:
        return 3  # 90+ DPD
    if dpd >= 60:
        return 2  # 60 DPD
    if dpd >= 30:
        return 1  # 30 DPD
    return 0  # Current


def download_filing(meta: dict) -> tuple[Path, str, int]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / meta["local_raw"]
    acc_nodash = meta["accession"].replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{meta['cik']}/{acc_nodash}/{meta['filename']}"
    if not dest.exists():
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
        print(f"  downloaded {meta['local_raw']} ({len(raw):,} B in {time.perf_counter()-t0:.2f}s)")
        time.sleep(0.15)
    else:
        print(f"  cached raw {meta['local_raw']} ({dest.stat().st_size:,} B)")
    return dest, sha256_file(dest), dest.stat().st_size


def parse_transition_month(xml_path: Path) -> tuple[dict[str, tuple[int, int, float, float]], dict]:
    """Return per-asset (state, cohort, chargeoff_amt, recovery_amt) plus month summary."""
    recs: dict[str, tuple[int, int, float, float]] = {}
    co_by_cohort = [0.0, 0.0, 0.0, 0.0]
    rec_by_cohort = [0.0, 0.0, 0.0, 0.0]
    co_cnt = 0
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
            if co > 0.0:
                co_by_cohort[cohort] += co
                co_cnt += 1
            if rec > 0.0:
                rec_by_cohort[cohort] += rec

            st = classify_state(end, dpd, zbc, co)
            recs[aid] = (st, cohort, co, rec)
            elem.clear()

    summary = {
        "total_assets": n_tot,
        "active_beginning": n_active_beg,
        "chargeoff_events": co_cnt,
        "chargeoff_usd": round(sum(co_by_cohort), 2),
        "recovery_usd": round(sum(rec_by_cohort), 2),
        "co_by_cohort": co_by_cohort,
        "rec_by_cohort": rec_by_cohort,
    }
    return recs, summary


def parse_active_portfolio(xml_path: Path, trust_name: str, cohort_lgd: list[float]) -> list[tuple]:
    """Extract every active loan in the November 2026 reporting snapshot."""
    rows = []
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
                ltv = orig_amt / veh_val if veh_val > 100.0 else 1.25
                ltv = max(0.30, min(2.50, ltv))

                score_txt = (elem.findtext(NS + "obligorCreditScore") or "").strip()
                cohort = score_to_cohort(score_txt)

                eir = float(
                    elem.findtext(NS + "reportingPeriodInterestRatePercentage")
                    or elem.findtext(NS + "originalInterestRatePercentage")
                    or 0.18
                )
                # Normalize if reported as percentage points > 1.0 (SEC Reg AB II uses decimal e.g. 0.2145)
                if eir > 1.0:
                    eir /= 100.0
                eir = max(0.005, min(0.36, eir))

                rem_raw = int(float(elem.findtext(NS + "remainingTermToMaturityNumber") or 36))
                # Past-maturity active balances (rem <= 0) get 12m remaining workout horizon; cap at 120m
                rem_term = 12 if rem_raw <= 0 else min(120, rem_raw)

                dpd = int(float(elem.findtext(NS + "currentDelinquencyStatus") or 0))
                if dpd >= 90:
                    state = 3
                elif dpd >= 60:
                    state = 2
                elif dpd >= 30:
                    state = 1
                else:
                    state = 0

                # Empirical cohort LGD adjusted modestly for collateral LTV around pool mean LTV (~1.25)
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
    return rows


def do_refresh() -> int:
    print("[refresh] Downloading pinned SEC Form ABS-EE EX-102 filings (Reg AB II)...")
    all_filings = TRANSITION_FILINGS + PORTFOLIO_EXTRA_FILINGS
    provenance_filings = []
    raw_paths: dict[str, Path] = {}

    for meta in all_filings:
        p, digest, nbytes = download_filing(meta)
        raw_paths[meta["local_raw"]] = p
        acc_nd = meta["accession"].replace("-", "")
        provenance_filings.append({
            "trust": meta["trust"],
            "cik": meta["cik"],
            "filing_date": meta["filing_date"],
            "reporting_month": meta["reporting_month"],
            "accession": meta["accession"],
            "url": f"https://www.sec.gov/Archives/edgar/data/{meta['cik']}/{acc_nd}/{meta['filename']}",
            "raw_bytes": nbytes,
            "raw_sha256": digest,
        })

    print("[refresh] Parsing 6 consecutive monthly filings of BLAST 2025-1 for transitions & LGD...")
    month_recs = []
    co_tot = [0.0, 0.0, 0.0, 0.0]
    rec_tot = [0.0, 0.0, 0.0, 0.0]
    monthly_summaries = []

    for meta in TRANSITION_FILINGS:
        recs, summ = parse_transition_month(raw_paths[meta["local_raw"]])
        month_recs.append((meta["reporting_month"], recs))
        for c in range(4):
            co_tot[c] += summ["co_by_cohort"][c]
            rec_tot[c] += summ["rec_by_cohort"][c]
        monthly_summaries.append({
            "reporting_month": meta["reporting_month"],
            "filing_date": meta["filing_date"],
            "total_assets": summ["total_assets"],
            "active_beginning": summ["active_beginning"],
            "chargeoff_events": summ["chargeoff_events"],
            "chargeoff_usd": summ["chargeoff_usd"],
            "recovery_usd": summ["recovery_usd"],
        })

    pool_co = sum(co_tot)
    pool_rec = sum(rec_tot)
    pool_lgd = max(0.25, min(0.95, 1.0 - (pool_rec / pool_co))) if pool_co > 0 else 0.68
    cohort_lgd = []
    for c in range(4):
        if co_tot[c] > 0:
            c_lgd = 1.0 - (rec_tot[c] / co_tot[c])
            # Shrink extreme cohort noise slightly toward pool LGD (empirical Bayes weight 0.8/0.2)
            cohort_lgd.append(round(max(0.30, min(0.92, 0.80 * c_lgd + 0.20 * pool_lgd)), 6))
        else:
            cohort_lgd.append(round(pool_lgd, 6))

    print(
        f"  BLAST 2025-1 6-month charge-offs=${pool_co:,.2f}, recoveries=${pool_rec:,.2f}, "
        f"pool empirical LGD={pool_lgd:.4f}, cohort LGDs={cohort_lgd}"
    )

    # Extract all observed loan-month transitions (t -> t+1) with optional s_prev (t-1)
    # Deterministic sorted order by (month_idx, asset_id)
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
    print("[refresh] Parsing November 2026 active loan snapshot across 6 BLAST trusts...")
    nov_filings = [TRANSITION_FILINGS[-1]] + PORTFOLIO_EXTRA_FILINGS
    portfolio_rows = []
    trust_counts = {}
    for meta in nov_filings:
        rows = parse_active_portfolio(raw_paths[meta["local_raw"]], meta["trust"], cohort_lgd)
        trust_counts[meta["trust"]] = len(rows)
        portfolio_rows.extend(rows)
        print(f"  {meta['trust']}: {len(rows):,} active loans")

    port_buf = io.StringIO()
    pw = csv.writer(port_buf, lineterminator="\n")
    pw.writerow(["loan_id", "trust", "orig_year", "cohort", "state", "ead", "eir", "rem_term", "ltv", "lgd"])
    pw.writerows(portfolio_rows)
    port_path = PROC_DIR / "blast_nov2026_portfolio.csv.gz"
    write_deterministic_gzip(port_path, port_buf.getvalue().encode("utf-8"))
    total_ead = sum(r[5] for r in portfolio_rows)
    print(f"  wrote {port_path.relative_to(ROOT)}: {len(portfolio_rows):,} active loans, total EAD=${total_ead:,.2f}")

    # Write provenance JSON
    prov_obj = {
        "dataset": "SEC Form ABS-EE Exhibit EX-102 (Bridgecrest Lending Auto Securitization Trust Shelf)",
        "regulation": "SEC Regulation AB II (17 CFR 229.1125, Schedule AL)",
        "transition_panel": {
            "trust": "Bridgecrest Lending Auto Securitization Trust 2025-1 (CIK 0002050168)",
            "reporting_months": [m["reporting_month"] for m in TRANSITION_FILINGS],
            "transitions_observed": n_trans,
            "second_order_triples": n_triples,
            "chargeoff_usd_6m": round(pool_co, 2),
            "recovery_usd_6m": round(pool_rec, 2),
            "pool_empirical_lgd": round(pool_lgd, 6),
            "cohort_empirical_lgd": cohort_lgd,
            "cohort_labels": COHORT_LABELS,
            "state_labels": STATE_LABELS,
            "monthly_summaries": monthly_summaries,
        },
        "portfolio_snapshot": {
            "reporting_month": "2026-11",
            "filing_date": "2026-12-23",
            "trust_active_loan_counts": trust_counts,
            "total_active_loans": len(portfolio_rows),
            "total_ead_usd": round(total_ead, 2),
        },
        "upstream_sec_filings": provenance_filings,
    }
    prov_path = PROC_DIR / "sec_absee_provenance.json"
    prov_path.write_text(json.dumps(prov_obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Pin exact committed file set inside data/processed/ (and manifest itself excluded from self-hash)
    tracked_files = sorted(
        p.relative_to(ROOT).as_posix()
        for p in PROC_DIR.iterdir()
        if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".bin")
    )
    manifest = {
        "schema_version": 1,
        "dataset_name": "SEC Form ABS-EE Bridgecrest Auto Loan Delinquency & ECL Dataset (Jun-Nov 2026)",
        "source_agency": "U.S. Securities and Exchange Commission (EDGAR)",
        "checked_date": "2026-12-24",
        "files": {
            rel: {
                "bytes": (ROOT / rel).stat().st_size,
                "sha256": sha256_file(ROOT / rel),
            }
            for rel in tracked_files
        },
        "upstream_raw_sha256": {
            f["accession"] + "/" + f["url"].split("/")[-1]: {
                "trust": f["trust"],
                "filing_date": f["filing_date"],
                "reporting_month": f["reporting_month"],
                "url": f["url"],
                "bytes": f["raw_bytes"],
                "sha256": f["raw_sha256"],
            }
            for f in provenance_filings
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[refresh] Wrote immutable manifest at {MANIFEST_PATH.relative_to(ROOT)} ({len(tracked_files)} files pinned).")
    return 0


def do_verify() -> int:
    if not MANIFEST_PATH.exists():
        print(f"ERROR: Missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 2
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_files: dict[str, dict] = manifest.get("files", {})
    if not expected_files:
        print("ERROR: Manifest has empty files table", file=sys.stderr)
        return 2

    # Enforce EXACT committed file set under data/processed/ (ignoring gitignored *.bin)
    actual_files = sorted(
        p.relative_to(ROOT).as_posix()
        for p in PROC_DIR.iterdir()
        if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".bin")
    ) if PROC_DIR.exists() else []
    expected_sorted = sorted(expected_files.keys())

    if actual_files != expected_sorted:
        missing = sorted(set(expected_sorted) - set(actual_files))
        extra = sorted(set(actual_files) - set(expected_sorted))
        print(f"ERROR: Exact file set mismatch! missing={missing} extra={extra}", file=sys.stderr)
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

    print(f"[verify] OK: {len(expected_sorted)} pinned files in data/processed/ match data/manifest.json SHA-256 exactly.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or refresh pinned SEC Form ABS-EE credit data.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        help="Read-only verification of exact file set and SHA-256 hashes (default).",
    )
    group.add_argument(
        "--refresh",
        action="store_true",
        help="Download pinned SEC EDGAR EX-102 XMLs and regenerate derived datasets and manifest.",
    )
    args = parser.parse_args()
    if args.refresh:
        return do_refresh()
    return do_verify()


if __name__ == "__main__":
    raise SystemExit(main())
