"""
Fetch ONLY the challenge PMC articles from the public AWS Open Data bucket (build-time only, no E-utilities, no AWS account).

    python -m scripts.fetch_pmc_oa inventory --root $SPARK_DATA_ROOT
    python -m scripts.fetch_pmc_oa download  --root $SPARK_DATA_ROOT [--workers 16] [--limit N]
    python -m scripts.fetch_pmc_oa report    --root $SPARK_DATA_ROOT

Source: https://pmc-oa-opendata.s3.amazonaws.com/  (anonymous HTTPS, same data as `s3://pmc-oa-opendata --no-sign-request`).
  inventory  reads the bucket's daily S3 Inventory report (`inventory-reports/pmc-oa-opendata/metadata/<date>/manifest.json`,
             MD5-checked CSVs), maps every PMCID in `<root>/Challenge_PMCIDs.txt` to its article versions, keeps the LOWEST
             version and logs the extra ones. Output: `<root>/pmc_inventory_map.json`, `<root>/pmc_extra_versions.tsv`.
  download   fetches, per kept version, `PMC<id>.<v>.xml` (or `.txt` only when no XML exists) and `PMC<id>.<v>.json`
             into `<root>/pubmed_snapshot/pmc_oa/<id // 10000>/`. Never PDFs, images or supplementary files, and never a
             PMCID that is not in Challenge_PMCIDs.txt. Resumable (finished files are skipped), each body is checked against
             the object's ETag (its MD5 for single-part objects), and a free-space guard stops the run early.
  report     writes `<root>/pmc_download_manifest.json`: found / missing / no-body / failed counts, extra versions, disk use.
The ingest (`pubmed/ingest.py`) finds the files recursively, so the shard folders are only there to keep directories small.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import http.client
import json
import re
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator

HOST = "pmc-oa-opendata.s3.amazonaws.com"
BASE = f"https://{HOST}/"
INV_PREFIX = "inventory-reports/pmc-oa-opendata/metadata/"
UA = "spark-2026-build/1.0 (offline challenge build)"
KEY_RE = re.compile(r"(?:^|/)(PMC\d+)\.(\d+)\.json$")
MIN_FREE_BYTES = 50 * 1024**3
csv.field_size_limit(1 << 24)


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def shard_dir(root: Path, pmcid: str) -> Path:
    return root / "pubmed_snapshot" / "pmc_oa" / f"{int(pmcid[3:]) // 10000:04d}"


# ----------------------------------------------------------------------------------------------------------- inventory
def latest_inventory_date() -> str:
    xml = _get(f"{BASE}?list-type=2&prefix={INV_PREFIX}&delimiter=/").decode()
    dates = sorted(m for m in re.findall(rf"<Prefix>{re.escape(INV_PREFIX)}(\d{{4}}-[^/<]+)/</Prefix>", xml))
    if not dates:
        raise RuntimeError("no inventory report found under " + INV_PREFIX)
    return dates[-1]


def cmd_inventory(root: Path, date: str | None) -> int:
    wanted = [x.strip() for x in (root / "Challenge_PMCIDs.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    wanted_set = set(wanted)
    date = date or latest_inventory_date()
    manifest = json.loads(_get(f"{BASE}{INV_PREFIX}{date}/manifest.json"))
    inv_dir = root / "_inventory" / date
    inv_dir.mkdir(parents=True, exist_ok=True)
    print(f"[inventory] report {date}: {len(manifest['files'])} CSV files", flush=True)
    versions: dict[str, set[int]] = {}
    rows = 0
    for i, f in enumerate(manifest["files"], start=1):
        local = inv_dir / Path(f["key"]).name
        if not (local.is_file() and hashlib.md5(local.read_bytes()).hexdigest() == f["MD5checksum"]):
            local.write_bytes(_get(BASE + urllib.parse.quote(f["key"]), timeout=300))
            if hashlib.md5(local.read_bytes()).hexdigest() != f["MD5checksum"]:
                raise RuntimeError(f"MD5 mismatch for {f['key']}")
        with gzip.open(local, "rt", encoding="utf-8", newline="") as fh:
            for rec in csv.reader(fh):  # Bucket, Key, LastModifiedDate, ETag
                rows += 1
                m = KEY_RE.search(urllib.parse.unquote_plus(rec[1]))
                if m and m.group(1) in wanted_set:
                    versions.setdefault(m.group(1), set()).add(int(m.group(2)))
        print(f"[inventory] {i}/{len(manifest['files'])} CSVs read, {rows:,} rows, {len(versions):,} wanted PMCIDs found", flush=True)
    keep = {p: min(v) for p, v in versions.items()}
    extra = {p: sorted(v - {min(v)}) for p, v in versions.items() if len(v) > 1}
    missing = [p for p in wanted if p not in versions]
    (root / "pmc_inventory_map.json").write_text(json.dumps({
        "inventory_date": date, "wanted": len(wanted), "found": len(keep), "missing": len(missing),
        "multi_version": len(extra), "keep": keep, "missing_pmcids": missing}), encoding="utf-8")
    with (root / "pmc_extra_versions.tsv").open("w", encoding="utf-8") as out:
        out.write("pmcid\tkept_version\tignored_versions\n")
        for p, ex in sorted(extra.items()):
            out.write(f"{p}\t{keep[p]}\t{','.join(map(str, ex))}\n")
    print(f"[inventory] wanted={len(wanted):,} found={len(keep):,} missing={len(missing):,} multi-version={len(extra):,}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------- download
class Client:
    """One keep-alive HTTPS connection per thread."""

    def __init__(self) -> None:
        self.conn: http.client.HTTPSConnection | None = None

    def get(self, path: str) -> tuple[int, dict[str, str], bytes]:
        for attempt in range(6):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPSConnection(HOST, timeout=90)
                self.conn.request("GET", path, headers={"User-Agent": UA})
                resp = self.conn.getresponse()
                body = resp.read()
                headers = {k.lower(): v for k, v in resp.getheaders()}
                if resp.status in (500, 502, 503, 504):  # includes S3 SlowDown
                    raise ConnectionError(f"HTTP {resp.status}")
                return resp.status, headers, body
            except (OSError, http.client.HTTPException, ConnectionError):
                try:
                    if self.conn is not None:
                        self.conn.close()
                finally:
                    self.conn = None
                time.sleep(min(30, 1.5 ** attempt))
        return 0, {}, b""


_local = threading.local()


def _client() -> Client:
    if not hasattr(_local, "c"):
        _local.c = Client()
    return _local.c


def _save(path: Path, body: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(body)
    tmp.replace(path)


def fetch_article(root: Path, pmcid: str, ver: int) -> dict:
    stem = f"{pmcid}.{ver}"
    out = shard_dir(root, pmcid)
    out.mkdir(parents=True, exist_ok=True)
    result = {"pmcid": pmcid, "version": ver, "status": "", "body": "", "bytes": 0}
    body_name = next((n for n in (f"{stem}.xml", f"{stem}.txt") if (out / n).is_file() and (out / n).stat().st_size > 0), None)
    if body_name and (out / f"{stem}.json").is_file():
        return {**result, "status": "already_present", "body": body_name.rsplit(".", 1)[1], "bytes": (out / body_name).stat().st_size}
    c = _client()
    for ext in ("xml", "txt"):  # .txt only when there is no XML
        status, headers, body = c.get(f"/{stem}/{stem}.{ext}")
        if status == 200:
            etag = headers.get("etag", "").strip('"')
            if "-" not in etag and re.fullmatch(r"[0-9a-f]{32}", etag) and hashlib.md5(body).hexdigest() != etag:
                return {**result, "status": "FAILED: body md5 != etag", "body": ext}
            _save(out / f"{stem}.{ext}", body)
            result.update(body=ext, bytes=len(body))
            break
        if status not in (403, 404):  # S3 answers 403 for a missing key without list permission
            return {**result, "status": f"FAILED: HTTP {status} for .{ext}"}
    else:
        return {**result, "status": "no_body"}
    status, _, js = c.get(f"/{stem}/{stem}.json")
    if status != 200:
        return {**result, "status": f"FAILED: sidecar HTTP {status}"}
    _save(out / f"{stem}.json", js)
    return {**result, "status": "downloaded", "bytes": result["bytes"] + len(js)}


def cmd_download(root: Path, workers: int, limit: int | None) -> int:
    inv = json.loads((root / "pmc_inventory_map.json").read_text(encoding="utf-8"))
    wanted = set(x.strip() for x in (root / "Challenge_PMCIDs.txt").read_text(encoding="utf-8").splitlines() if x.strip())
    todo = [(p, v) for p, v in sorted(inv["keep"].items(), key=lambda kv: int(kv[0][3:])) if p in wanted][:limit]
    log_path = root / "logs" / "pmc_download.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[pmc] {len(todo):,} articles -> {root / 'pubmed_snapshot' / 'pmc_oa'} ({workers} workers)", flush=True)
    t0, done, counts = time.time(), 0, {}
    with log_path.open("a", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=workers) as pool:
        it = iter(todo)
        pending = {pool.submit(fetch_article, root, *next(it)) for _ in range(min(workers * 4, len(todo)))}
        while pending:
            for fut in [f for f in list(pending) if f.done()] or [next(as_completed(pending))]:
                pending.discard(fut)
                r = fut.result()
                done += 1
                key = r["status"].split(":")[0]
                counts[key] = counts.get(key, 0) + 1
                log.write(json.dumps(r) + "\n")
                nxt = next(it, None)
                if nxt:
                    pending.add(pool.submit(fetch_article, root, *nxt))
                if done % 2000 == 0 or done == len(todo):
                    free = shutil.disk_usage(root).free
                    print(f"[pmc] {done:,}/{len(todo):,} {counts} {done / (time.time() - t0):.1f}/s free={free / 1e9:.0f} GB", flush=True)
                    log.flush()
                    if free < MIN_FREE_BYTES:
                        print("[pmc] STOP: less than 50 GB free", flush=True)
                        pool.shutdown(wait=False, cancel_futures=True)
                        return 3
    print(f"[pmc] finished {counts} in {time.time() - t0:.0f}s", flush=True)
    return 1 if counts.get("FAILED") else 0


# ------------------------------------------------------------------------------------------------------------- report
def iter_log(path: Path) -> Iterator[dict]:
    last: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            last[r["pmcid"]] = r  # the latest attempt per article wins
    yield from last.values()


def cmd_report(root: Path) -> int:
    inv = json.loads((root / "pmc_inventory_map.json").read_text(encoding="utf-8"))
    log = list(iter_log(root / "logs" / "pmc_download.jsonl")) if (root / "logs" / "pmc_download.jsonl").is_file() else []
    by: dict[str, int] = {}
    for r in log:
        k = r["status"].split(":")[0]
        by[k] = by.get(k, 0) + 1
    base = root / "pubmed_snapshot" / "pmc_oa"
    files = sum(1 for _ in base.rglob("PMC*")) if base.is_dir() else 0
    logical = sum(p.stat().st_size for p in base.rglob("PMC*")) if base.is_dir() else 0
    body = {"xml": sum(1 for r in log if r["body"] == "xml"), "txt_only": sum(1 for r in log if r["body"] == "txt")}
    usage = shutil.disk_usage(root)
    report = {
        "inventory_date": inv["inventory_date"], "challenge_pmcids": inv["wanted"], "found_in_inventory": inv["found"],
        "missing_from_inventory": inv["missing"], "multi_version_pmcids": inv["multi_version"],
        "download_status": by, "bodies": body, "files_on_disk": files, "logical_bytes": logical,
        "volume_free_bytes": usage.free, "volume_used_bytes": usage.used,
    }
    (root / "pmc_download_manifest.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "download", "report"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True, help="$SPARK_DATA_ROOT (holds Challenge_PMCIDs.txt)")
        if name == "inventory":
            p.add_argument("--date", default=None, help="inventory report date, default newest")
        if name == "download":
            p.add_argument("--workers", type=int, default=16)
            p.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "inventory":
        return cmd_inventory(a.root, a.date)
    if a.cmd == "download":
        return cmd_download(a.root, a.workers, a.limit)
    return cmd_report(a.root)


if __name__ == "__main__":
    sys.exit(main())
