"""Ingest VGC teams from the VGCPastes spreadsheet into teams/pool/.

Reads pokepaste links from a column of an .xlsx tab or its .csv export, downloads each paste's /raw
export, saves it under teams/pool/<paste-id>.txt, then batch-validates
the pool against BATTLE_FORMAT using the local Pokemon Showdown checkout
(one node process for the whole pool, not one per team).

Results are recorded in teams/pool/manifest.csv with one row per paste:
id, url, has_evs (the spreadsheet's own "EVs" column), valid, problems.

Idempotent: already-downloaded pastes are not re-fetched; re-running
only fills gaps and re-validates.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import openpyxl

from showdown_vgc_agent.config import BATTLE_FORMAT, REPO_ROOT, TEAM_SOURCE, TEAMS_DIR

POOL_DIR = TEAMS_DIR / "pool"
POKEPASTE_RE = re.compile(r"https?://pokepast\.es/([0-9a-f]+)")
USER_AGENT = "showdown-vgc-agent team ingest"

# Runs inside the Showdown checkout so relative dist/ requires resolve.
# Loads the validator once and validates every .txt in the pool dir.
VALIDATE_JS = """
const fs = require('fs');
const path = require('path');
const [,, showdownDir, formatId, poolDir] = process.argv;
const {Teams} = require(path.join(showdownDir, 'dist', 'sim', 'teams'));
const {TeamValidator} = require(path.join(showdownDir, 'dist', 'sim', 'team-validator'));
const {Dex} = require(path.join(showdownDir, 'dist', 'sim', 'dex'));
if (!Dex.formats.get(formatId).exists) throw new Error('Unknown format: ' + formatId);
const validator = TeamValidator.get(formatId);
const results = {};
for (const f of fs.readdirSync(poolDir).filter(f => f.endsWith('.txt')).sort()) {
    const text = fs.readFileSync(path.join(poolDir, f), 'utf8');
    let problems;
    try {
        const team = Teams.import(text);
        problems = team && team.length ? validator.validateTeam(team) : ['empty or unparseable team'];
    } catch (err) {
        problems = ['validator crashed: ' + err.message];
    }
    results[f.replace(/\\.txt$/, '')] = problems || [];
}
console.log(JSON.stringify(results));
"""


def extract_links(xlsx: Path, sheet: str, column: int, header_rows: int) -> list[tuple[str, str, str]]:
    """Return (paste_id, url, has_evs) triples from the spreadsheet.

    A .csv file is a single exported tab, so ``sheet`` is ignored for it.
    """
    if xlsx.suffix.lower() == ".csv":
        with xlsx.open(newline="", encoding="utf-8-sig") as f:
            cells = [(row + [""] * (column + 1))[column - 1:column + 1]
                     for row in list(csv.reader(f))[header_rows:]]
    else:
        wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
        cells = [[c.value for c in row] for row in wb[sheet].iter_rows(
            min_row=header_rows + 1, min_col=column, max_col=column + 1)]
        wb.close()
    triples = []
    seen = set()
    for link_cell, evs_cell in cells:
        if not link_cell:
            continue
        m = POKEPASTE_RE.search(str(link_cell))
        if not m or m.group(1) in seen:
            continue
        seen.add(m.group(1))
        triples.append((m.group(1), m.group(0), str(evs_cell).strip() if evs_cell else ""))
    return triples


def fetch_pool(triples: list[tuple[str, str, str]], delay: float) -> dict[str, str]:
    """Download missing pastes; return {paste_id: error} for failures."""
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    errors: dict[str, str] = {}
    to_fetch = [(pid, url) for pid, url, _ in triples if not (POOL_DIR / f"{pid}.txt").exists()]
    print(f"{len(triples)} pastes in sheet; {len(to_fetch)} to fetch, rest cached.")
    for i, (pid, url) in enumerate(to_fetch, 1):
        req = urllib.request.Request(f"{url}/raw", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                text = resp.read().decode("utf-8")
            if not text.strip():
                raise ValueError("empty response")
            (POOL_DIR / f"{pid}.txt").write_text(text, encoding="utf-8", newline="\n")
        except Exception as err:  # noqa: BLE001 - record and continue
            errors[pid] = str(err)
            print(f"  [{i}/{len(to_fetch)}] {pid} FAILED: {err}", file=sys.stderr)
        if i % 50 == 0:
            print(f"  [{i}/{len(to_fetch)}] fetched...")
        time.sleep(delay)
    return errors


def validate_pool(showdown_dir: Path) -> dict[str, list[str]]:
    """Validate every pool team in one node process; return {id: problems}."""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(VALIDATE_JS)
        js_path = f.name
    try:
        out = subprocess.run(
            ["node", js_path, str(showdown_dir), BATTLE_FORMAT, str(POOL_DIR)],
            capture_output=True, text=True, check=True, cwd=showdown_dir,
        )
        return json.loads(out.stdout)
    finally:
        Path(js_path).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", default=str(REPO_ROOT / "VGCPastes Repository - Champions M-D.csv"))
    parser.add_argument("--sheet", default=TEAM_SOURCE)
    parser.add_argument("--column", type=int, default=25, help="1-based pokepaste column (Y=25).")
    parser.add_argument("--header-rows", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.4, help="Seconds between fetches.")
    parser.add_argument(
        "--showdown-dir",
        default=str(REPO_ROOT / "vendor" / "pokemon-showdown"),
        help="Local Pokemon Showdown checkout (needs built dist/).",
    )
    args = parser.parse_args()

    triples = extract_links(Path(args.xlsx), args.sheet, args.column, args.header_rows)
    if not triples:
        raise ValueError("No paste links found; refusing to replace the manifest.")
    # Preserve historical teams and provenance, but revalidate ALL against
    # the requested regulation. Cached M-B validation is not M-C validation.
    manifest = POOL_DIR / "manifest.csv"
    old = {}
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8") as f:
            old = {r["id"]: r for r in csv.DictReader(f)}
    current_ids = {pid for pid, _, _ in triples}
    fetch_errors = fetch_pool(triples, args.delay)
    problems_by_id = validate_pool(Path(args.showdown_dir))
    triples += [(pid, r["url"], r["has_evs"]) for pid, r in old.items() if pid not in current_ids]

    n_valid = 0
    temporary = manifest.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "url", "has_evs", "valid", "problems", "source", "format"])
        for pid, url, has_evs in triples:
            if pid in fetch_errors:
                valid, problems = "fetch_error", fetch_errors[pid]
            else:
                probs = problems_by_id.get(pid)
                valid = "yes" if probs == [] else "no" if probs else "missing"
                problems = "; ".join(probs or [])
                n_valid += valid == "yes"
            source = args.sheet if pid in current_ids else old[pid].get("source", "Champions M-B")
            writer.writerow([pid, url, has_evs, valid, problems, source, BATTLE_FORMAT])
    temporary.replace(manifest)

    print(f"\n{n_valid}/{len(triples)} teams valid for {BATTLE_FORMAT}.")
    if fetch_errors:
        print(f"{len(fetch_errors)} fetch failures (re-run to retry).")
    invalid = len(triples) - n_valid - len(fetch_errors)
    if invalid:
        print(f"{invalid} teams failed validation - see {manifest}.")


if __name__ == "__main__":
    main()
