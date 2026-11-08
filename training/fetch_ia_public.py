r"""List and download Internet Archive videos with public/open licenses (for training sources).

Defaults target 8mm/Super 8/home-movie material, but --query is fully configurable.
Saves per-item metadata and a combined metadata.jsonl. Only items whose license/rights
match the allowlist are selected. Always verify licenses before redistributing data/models.

Examples:
  python fetch_ia_public.py --query "super 8mm home movies" --list-only --rows 50
  python fetch_ia_public.py --query "californialightandsound 8mm" --out D:\PUBLIC_8MM --download --max-items 20 --max-mb 200
  python fetch_ia_public.py --query "collection:home_movies mediatype:movies" --licenses PDM CC0 "CC BY" --list-only

Requires only Python stdlib (urllib). Network access needed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "Super8Fixer-training-fetch/1.0 (+https://archive.org; metadata/listing for public training sources)"
SEARCH_URL = "https://archive.org/advancedsearch.php"
META_URL = "https://archive.org/metadata/{id}"
DL_URL = "https://archive.org/download/{id}/{file}"

# Normalized allowlist tokens matched against licenseurl/rights/usage/license
DEFAULT_LICENSES = ["PDM", "PUBLIC DOMAIN MARK", "CC0", "CC BY", "CC BY-SA", "PUBLICDOMAIN"]


def http_json(url: str, params: dict | None = None) -> dict:
    if params:
        url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params, doseq=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def norm(s: object) -> str:
    if s is None:
        return ""
    if isinstance(s, list):
        return " | ".join(norm(x) for x in s)
    return str(s)


def license_text(meta: dict) -> str:
    m = meta.get("metadata") or {}
    parts = [
        norm(m.get("licenseurl")), norm(m.get("license")), norm(m.get("rights")),
        norm(m.get("usage")), norm(m.get("possible-copyright-status")),
        norm(m.get("access-restricted-item")), norm(m.get("collection")),
    ]
    # also check files-level license hints
    for f in (meta.get("files") or [])[:5]:
        parts.append(norm(f.get("licenseurl")))
    return " \n ".join(parts)


def is_allowed(meta: dict, allow: list[str]) -> tuple[bool, str]:
    text = license_text(meta).lower()
    # hard rejects (NC/ND and explicit restriction) - checked unless clearly PD/CC0
    strong_rejects = ["noncommercial", "non-commercial", "by-nc", "/nc/", "/nc-", "-nc", "no derivatives", "by-nd", "/nd/", "/nd-", "-nd",
                      "all rights reserved", "access-restricted"]
    clearly_open = ("public domain" in text or "publicdomain" in text or re.search(r"\bpdm\b", text) or "cc0" in text)
    if not clearly_open:
        if "in copyright" in text:
            return False, "rejected:in copyright"
    for bad in strong_rejects:
        if bad in text:
            return False, f"rejected:{bad}"
    if not clearly_open and "in copyright" in text:
        return False, "rejected:in copyright"

    for a in allow:
        t = a.lower().strip()
        if t == "pdm" and ("public domain mark" in text or re.search(r"\bpdm\b", text) or "publicdomain/mark" in text):
            return True, "PDM"
        if t == "cc0" and ("cc0" in text or "publicdomain/zero" in text):
            return True, "CC0"
        if t in ("cc by-sa", "cc-by-sa") and (re.search(r"by[\s-]sa", text) or "/by-sa" in text) and "nc" not in text and "nd" not in text:
            return True, "CC BY-SA"
        if t in ("cc by", "cc-by") and ("nc" not in text and "nd" not in text) and (
                re.search(r"\bcc[\s-]by\b", text) or re.search(r"licenses/by(/|\b)", text) or re.search(r"\bby\b\s*\d", text)):
            # avoid matching by-sa as plain by
            if not re.search(r"by[\s-]sa", text) and "/by-sa" not in text:
                return True, "CC BY"
        if t in ("publicdomain", "public domain") and "public domain" in text and "in copyright" not in text:
            return True, "Public Domain"
        if t and t not in ("pdm", "cc0", "cc by", "cc-by", "cc by-sa", "cc-by-sa", "publicdomain", "public domain") and t in text:
            return True, a
    return False, "no-allowed-license"


def pick_files(meta: dict, prefer: list[str]) -> list[dict]:
    files = meta.get("files") or []
    name_l = lambda f: (f.get("name") or "").lower()
    fmt_l = lambda f: (f.get("format") or "").lower()
    chosen = []
    for p in prefer:
        p = p.lower()
        for f in files:
            if f in chosen:
                continue
            if f.get("source") == "metadata":
                continue
            n, fm = name_l(f), fmt_l(f)
            if p in fm or n.endswith(p) or (p == "mp4" and n.endswith(".mp4") and "512kb" not in n):
                if f.get("name"):
                    chosen.append(f)
        if chosen:
            break
    if not chosen:
        for f in files:
            n = name_l(f)
            if n.endswith(".mp4") and "512kb" not in n and f.get("name"):
                chosen.append(f)
                break
    return chosen


DEFAULT_GAUGE_TERMS = ["super 8", "super-8", "super8", "8mm", "8 mm", "regular 8", "double 8", "standard 8", "single 8"]


def gauge_text(meta: dict) -> str:
    m = meta.get("metadata") or {}
    parts = [norm(m.get("title")), norm(m.get("description")), norm(m.get("subject")),
             norm(m.get("format")), norm(m.get("notes")), norm(m.get("source"))]
    return " \n ".join(parts).lower()


def matches_gauge(meta: dict, terms: list[str]) -> tuple[bool, str]:
    text = gauge_text(meta)
    for t in terms:
        if t.lower() in text:
            return True, t
    return False, "no-gauge-term"


def download_file(item_id: str, name: str, dest: Path, max_bytes: int | None) -> bool:
    url = DL_URL.format(id=urllib.parse.quote(item_id), file=urllib.parse.quote(name))
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as out:
            total = 0
            while True:
                chunk = r.read(1024 * 256)
                if not chunk:
                    break
                total += len(chunk)
                if max_bytes and total > max_bytes:
                    raise RuntimeError(f"exceeds max-bytes ({max_bytes})")
                out.write(chunk)
        tmp.replace(dest)
        return True
    except Exception as e:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        print(f"  download failed: {e}", file=sys.stderr)
        return False


def main():
    ap = argparse.ArgumentParser(description="List/download Internet Archive items with allowed public licenses.")
    ap.add_argument("--query", default="(super 8mm OR 8mm) AND mediatype:movies")
    ap.add_argument("--rows", type=int, default=50, help="results per search page")
    ap.add_argument("--max-items", type=int, default=25, help="max allowed items to process")
    ap.add_argument("--out", default="ia_public_8mm")
    ap.add_argument("--list-only", action="store_true", help="only list matching items, no downloads")
    ap.add_argument("--download", action="store_true", help="download selected video files")
    ap.add_argument("--max-mb", type=float, default=500.0, help="max size per downloaded file (MB)")
    ap.add_argument("--licenses", nargs="+", default=DEFAULT_LICENSES, help="allowed license tokens")
    ap.add_argument("--prefer", nargs="+", default=["h.264", "h.264 hd", "mpeg4", "mp4"], help="preferred format/file hints")
    ap.add_argument("--require-gauge", action="store_true", help="require 8mm/Super 8 gauge terms in metadata")
    ap.add_argument("--gauge-terms", nargs="+", default=DEFAULT_GAUGE_TERMS, help="terms for --require-gauge")
    ap.add_argument("--csv", action="store_true", help="also write metadata.csv report")
    ap.add_argument("--sleep", type=float, default=0.5, help="seconds between API calls")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "metadata.jsonl"
    csv_path = out / "metadata.csv"

    fields = ["identifier", "title", "description", "date", "year", "creator", "licenseurl",
              "rights", "usage", "mediatype", "subject", "downloads", "item_size"]
    params = {
        "q": a.query,
        "fl[]": fields,
        "rows": a.rows,
        "page": 1,
        "output": "json",
        "sort[]": "downloads desc",
    }
    print(f"Search: {a.query}")
    sr = http_json(SEARCH_URL, params)
    docs = ((sr.get("response") or {}).get("docs")) or []
    print(f"Search returned {len(docs)} docs (showing up to {a.max_items} allowed). Licenses allow: {a.licenses}")
    if a.require_gauge:
        print(f"Gauge filter: require one of {a.gauge_terms}")

    import csv
    allowed_count = 0
    csv_rows = []
    csv_fields = ["identifier", "selected", "reason", "gauge_match", "title", "licenseurl", "rights", "usage", "source_url", "picked_file", "downloaded", "local_dir"]
    with open(jsonl_path, "a", encoding="utf-8") as jsonl:
        for doc in docs:
            if allowed_count >= a.max_items:
                break
            ident = doc.get("identifier")
            if not ident:
                continue
            time.sleep(max(0.0, a.sleep))
            try:
                meta = http_json(META_URL.format(id=urllib.parse.quote(ident)))
            except Exception as e:
                print(f"- {ident}: metadata error: {e}", file=sys.stderr)
                continue
            ok, reason = is_allowed(meta, a.licenses)
            m = meta.get("metadata") or {}
            title = norm(m.get("title"))[:120]
            gauge_match = ""
            if ok and a.require_gauge:
                gok, gwhy = matches_gauge(meta, a.gauge_terms)
                if not gok:
                    ok, reason = False, gwhy
                else:
                    gauge_match = gwhy
            status = "ALLOW" if ok else "SKIP"
            print(f"[{status}] {ident} | {reason} | {gauge_match} | {title}")
            row = {"identifier": ident, "selected": ok, "reason": reason, "gauge_match": gauge_match,
                   "title": norm(m.get("title"))[:200], "licenseurl": norm(m.get("licenseurl")),
                   "rights": norm(m.get("rights"))[:200], "usage": norm(m.get("usage")),
                   "source_url": f"https://archive.org/details/{ident}", "picked_file": "", "downloaded": "", "local_dir": ""}
            if not ok:
                rec = {"identifier": ident, "selected": False, "reason": reason, "gauge_match": gauge_match, "search_doc": doc,
                       "licenseurl": m.get("licenseurl"), "rights": m.get("rights"), "usage": m.get("usage")}
                jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                csv_rows.append(row)
                continue
            allowed_count += 1
            files = pick_files(meta, a.prefer)
            item_dir = out / re.sub(r"[^A-Za-z0-9._-]+", "_", ident)
            item_dir.mkdir(parents=True, exist_ok=True)
            (item_dir / "ia_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            picked = files[0].get("name") if files else ""
            row["picked_file"] = picked
            row["local_dir"] = str(item_dir)
            rec = {
                "identifier": ident, "selected": True, "reason": reason, "gauge_match": gauge_match, "title": m.get("title"),
                "licenseurl": m.get("licenseurl"), "rights": m.get("rights"), "usage": m.get("usage"),
                "source_url": row["source_url"], "picked_files": [f.get("name") for f in files],
            }
            if a.download and not a.list_only and files:
                max_bytes = int(a.max_mb * 1024 * 1024)
                got = []
                for f in files[:1]:
                    name = f["name"]
                    dest = item_dir / name
                    if dest.exists() and dest.stat().st_size > 0:
                        print(f"  exists: {dest}")
                        got.append(str(dest))
                        continue
                    print(f"  downloading: {name}")
                    if download_file(ident, name, dest, max_bytes):
                        got.append(str(dest))
                rec["downloaded"] = got
                row["downloaded"] = ";".join(got)
            jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jsonl.flush()
            csv_rows.append(row)

    if a.csv:
        with open(csv_path, "w", encoding="utf-8", newline="") as cf:
            w = csv.DictWriter(cf, fieldnames=csv_fields)
            w.writeheader()
            w.writerows(csv_rows)
        print(f"CSV report: {csv_path}")

    print(f"\nDone. Allowed/processed: {allowed_count}. Metadata log: {jsonl_path}")
    if not a.download:
        print("Tip: add --download to fetch files (respects --max-mb). Always verify each item's license.")


if __name__ == "__main__":
    main()
