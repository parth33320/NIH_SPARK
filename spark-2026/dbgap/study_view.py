"""One study as Task 100 reads it: text normalised once, variables loaded lazily (only when a predicate needs them)."""
from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from common.dbgap_terms import norm_text

_CHILDBEARING_RE = re.compile(r"\bchild ?bearing\b")


class StudyView:
    def __init__(self, conn: sqlite3.Connection, row: sqlite3.Row) -> None:
        self.conn, self.row = conn, row
        self.phs: str = row["phs"]
        self._cache: dict[str, Any] = {}

    def _memo(self, key: str, make: Any) -> Any:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    @property
    def headline(self) -> str:
        """Title + main disease: where a *primary* disease must be."""
        return self._memo("headline", lambda: norm_text(f"{self.row['title']} {self.row['main_disease'] or ''}"))

    @property
    def description(self) -> str:
        return self._memo("description", lambda: norm_text(self.row["description"] or ""))

    @property
    def search(self) -> str:
        """Everything study-level: title, description, main disease, MeSH disease names, genotype platform, population."""
        return self._memo("search", lambda: norm_text(self.row["search_text"] or f"{self.row['title']} {self.row['description']}"))

    @property
    def age_text(self) -> str:
        """Study text for age-group hints, without 'child-bearing potential' (an eligibility phrase, not a pediatric study)."""
        return self._memo("age_text", lambda: _CHILDBEARING_RE.sub(" ", f"{self.headline} {self.description}"))

    @property
    def consents(self) -> set[str]:
        return self._memo("consents", lambda: {c.upper() for c in json.loads(self.row["consent_codes"] or "[]")})

    @property
    def modalities(self) -> set[str]:
        return self._memo("modalities", lambda: {m.upper() for m in json.loads(self.row["modalities"] or "[]")})

    @property
    def designs(self) -> set[str]:
        return self._memo("designs", lambda: {d.upper() for d in json.loads(self.row["design_terms"] or "[]")})

    @property
    def variables(self) -> list[sqlite3.Row]:
        return self._memo("variables", lambda: self.conn.execute("SELECT * FROM variables WHERE phs = ?", (self.phs,)).fetchall())

    @property
    def variable_blobs(self) -> list[tuple[sqlite3.Row, str]]:
        """(variable, normalised 'name description value-labels distribution') for every variable."""
        return self._memo("blobs", lambda: [
            (v, norm_text(f"{v['name']} {v['description']} {v['value_codes'] or ''} {v['stats_json'] or ''}")) for v in self.variables
        ])
