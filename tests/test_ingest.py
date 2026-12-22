import csv
import sys
from showdown_vgc_agent import ingest_teams
from showdown_vgc_agent.config import BATTLE_FORMAT, TEAM_SOURCE


def test_new_ingestion_preserves_and_revalidates_old_rows(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("id,url,has_evs,valid,problems\nold,https://pokepast.es/old,Yes,yes,\n", encoding="utf-8")
    monkeypatch.setattr(ingest_teams, "POOL_DIR", tmp_path)
    monkeypatch.setattr(ingest_teams, "extract_links", lambda *a: [("new", "https://pokepast.es/new", "Yes")])
    monkeypatch.setattr(ingest_teams, "fetch_pool", lambda *a: {})
    monkeypatch.setattr(ingest_teams, "validate_pool", lambda *a: {"new": [], "old": ["now invalid"]})
    monkeypatch.setattr(sys, "argv", ["ingest"])
    ingest_teams.main()
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert set(rows) == {"old", "new"}
    assert rows["old"]["valid"] == "no"
    assert rows["old"]["source"] == "Champions M-B"
    assert rows["new"]["valid"] == "yes"
    assert rows["new"]["source"] == TEAM_SOURCE
    assert all(r["format"] == BATTLE_FORMAT for r in rows.values())


def test_empty_workbook_does_not_replace_manifest(tmp_path, monkeypatch):
    import pytest
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("existing contents", encoding="utf-8")
    monkeypatch.setattr(ingest_teams, "POOL_DIR", tmp_path)
    monkeypatch.setattr(ingest_teams, "extract_links", lambda *a: [])
    monkeypatch.setattr(sys, "argv", ["ingest"])
    with pytest.raises(ValueError, match="No paste links"):
        ingest_teams.main()
    assert manifest.read_text() == "existing contents"
