"""
Mirror the NLM SPARK PubMed baseline (build-time only; the runtime container never touches the network).
    python -m scripts.fetch_pubmed_spark --dest $SPARK_DATA_ROOT/pubmed_snapshot [--workers 4] [--limit N]

Source: https://ftp.ncbi.nlm.nih.gov/pubmed/.pubmed-spark/  (only the files listed there, nothing from sibling directories).
Each `pubmedNNnXXXX.xml.gz` is fetched with HTTP Range resume to `<name>.part`, its MD5 is compared with the published
`<name>.md5`, and only then is it renamed. A file that already verifies is skipped, so the script can be re-run safely.
Writes `<dest>/pubmed_spark_manifest.json` (name, bytes, md5, status) when it finishes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://ftp.ncbi.nlm.nih.gov/pubmed/.pubmed-spark/"
UA = "spark-2026-build/1.0 (offline challenge build; contact: team)"
CHUNK = 1 << 20


def _open(url: str, start: int = 0, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **({"Range": f"bytes={start}-"} if start else {})})
    return urllib.request.urlopen(req, timeout=timeout)


def list_files() -> list[str]:
    html = _open(BASE).read().decode("utf-8", "replace")
    return sorted(set(re.findall(r'href="(pubmed\d+n\d+\.xml\.gz)"', html)))


def expected_md5(name: str) -> str:
    text = _open(BASE + name + ".md5").read().decode().strip()  # "MD5(name)= <hex>"
    m = re.search(r"([0-9a-fA-F]{32})", text)
    if not m:
        raise ValueError(f"unparseable md5 file for {name}: {text!r}")
    return m.group(1).lower()


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fetch_one(name: str, dest: Path, retries: int = 6) -> dict:
    final, part = dest / name, dest / (name + ".part")
    want = expected_md5(name)
    if final.is_file() and file_md5(final) == want:
        return {"name": name, "bytes": final.stat().st_size, "md5": want, "status": "already_verified"}
    last = ""
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            with _open(BASE + name, have) as resp:
                if have and resp.status != 206:  # server ignored Range: restart cleanly
                    have = 0
                with part.open("ab" if have else "wb") as out:
                    for block in iter(lambda: resp.read(CHUNK), b""):
                        out.write(block)
            got = file_md5(part)
            if got != want:
                part.unlink(missing_ok=True)
                last = f"md5 mismatch {got} != {want}"
                continue
            part.replace(final)
            return {"name": name, "bytes": final.stat().st_size, "md5": got, "status": "downloaded"}
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = repr(exc)
            time.sleep(min(30, 2 ** attempt))
    return {"name": name, "bytes": 0, "md5": want, "status": f"FAILED: {last}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N files (smoke test)")
    args = ap.parse_args(argv)
    args.dest.mkdir(parents=True, exist_ok=True)
    names = list_files()[: args.limit]
    print(f"[pubmed-spark] {len(names)} files -> {args.dest}", flush=True)
    results: list[dict] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, n, args.dest): n for n in names}
        for i, fut in enumerate(as_completed(futures), start=1):
            r = fut.result()
            results.append(r)
            if r["status"].startswith("FAILED") or i % 50 == 0 or i == len(names):
                done_gb = sum(x["bytes"] for x in results) / 1e9
                print(f"[pubmed-spark] {i}/{len(names)} done, {done_gb:.2f} GB, {time.time() - t0:.0f}s, last={r['name']} {r['status']}", flush=True)
    results.sort(key=lambda r: r["name"])
    bad = [r for r in results if r["status"].startswith("FAILED")]
    (args.dest / "pubmed_spark_manifest.json").write_text(
        json.dumps({"source": BASE, "files": len(results), "failed": len(bad), "total_bytes": sum(r["bytes"] for r in results),
                    "entries": results}, indent=1), encoding="utf-8")
    print(f"[pubmed-spark] finished: {len(results) - len(bad)} ok, {len(bad)} failed, "
          f"{sum(r['bytes'] for r in results) / 1e9:.2f} GB", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
