"""
Synthetic entity dataset for deduplication demos.

Generates 60 canonical B2B customer entities that each appear 1–3 times
across simulated source systems (CRM, ERP, support portal) with realistic
variations: abbreviations, typos, casing differences, nickname expansions.

Each record carries a `true_id` so precision/recall can be measured against
the ground truth at the end of the pipeline.
"""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path
from typing import NamedTuple

SEED = 42

# ---------------------------------------------------------------------------
# Canonical entity definitions (60 unique B2B contacts)
# ---------------------------------------------------------------------------

_CANONICAL: list[dict] = [
    {"name": "Alice Johnson",       "company": "TechCorp Solutions",   "email": "alice.j@techcorp.com",    "city": "San Francisco"},
    {"name": "Bob Smith",           "company": "Acme Industries",       "email": "bsmith@acme.com",         "city": "New York"},
    {"name": "Carol Williams",      "company": "DataBridge Inc",        "email": "cwilliams@databridge.io", "city": "Austin"},
    {"name": "David Brown",         "company": "Quantum Analytics",     "email": "dbrown@qanalytics.com",   "city": "Chicago"},
    {"name": "Eve Martinez",        "company": "NovaSys Corp",          "email": "eve.m@novasys.com",       "city": "Los Angeles"},
    {"name": "Frank Davis",         "company": "CloudEdge Ltd",         "email": "fdavis@cloudedge.com",    "city": "Seattle"},
    {"name": "Grace Wilson",        "company": "PivotPoint Group",      "email": "gwilson@pivotpoint.com",  "city": "Boston"},
    {"name": "Henry Taylor",        "company": "Meridian Software",     "email": "htaylor@meridian.com",    "city": "Denver"},
    {"name": "Iris Anderson",       "company": "BlueWave Systems",      "email": "i.anderson@bluewave.io",  "city": "Atlanta"},
    {"name": "Jack Thomas",         "company": "Optima Group",          "email": "jthomas@optimagroup.net", "city": "Miami"},
    {"name": "Karen Jackson",       "company": "Synapse Technologies",  "email": "kjackson@synapse.tech",   "city": "Portland"},
    {"name": "Leo White",           "company": "Vertex Solutions",      "email": "lwhite@vertex.com",       "city": "Minneapolis"},
    {"name": "Maria Harris",        "company": "Apex Consulting",       "email": "mharris@apexcons.com",    "city": "Dallas"},
    {"name": "Nathan Clark",        "company": "Ironclad Data",         "email": "nclark@ironclad.io",      "city": "Houston"},
    {"name": "Olivia Lewis",        "company": "Streamline AI",         "email": "olewis@streamlineai.com", "city": "Phoenix"},
    {"name": "Paul Robinson",       "company": "ForgeNet Inc",          "email": "probinson@forgenet.com",  "city": "San Diego"},
    {"name": "Quinn Walker",        "company": "Helix Dynamics",        "email": "qwalker@helix.io",        "city": "Nashville"},
    {"name": "Rachel Hall",         "company": "Catalyst Software",     "email": "rhall@catalyst.com",      "city": "Columbus"},
    {"name": "Sam Young",           "company": "Prism Analytics",       "email": "syoung@prism.ai",         "city": "Indianapolis"},
    {"name": "Tina Allen",          "company": "Cobalt Networks",       "email": "tallen@cobaltnet.com",    "city": "Las Vegas"},
    {"name": "Uma Scott",           "company": "Zenith Cloud",          "email": "uscott@zenithcloud.com",  "city": "Salt Lake City"},
    {"name": "Victor Green",        "company": "Luminary Data",         "email": "vgreen@luminaty.com",     "city": "Richmond"},
    {"name": "Wendy Adams",         "company": "Fulcrum Systems",       "email": "wadams@fulcrum.io",       "city": "Charlotte"},
    {"name": "Xavier Baker",        "company": "Nexus Technologies",    "email": "xbaker@nexustech.com",    "city": "Sacramento"},
    {"name": "Yara Nelson",         "company": "Pylon Group",           "email": "ynelson@pylongroup.com",  "city": "Kansas City"},
    {"name": "Zoe Carter",          "company": "Strata Partners",       "email": "zcarter@strata.com",      "city": "Tampa"},
    {"name": "Aaron Mitchell",      "company": "DeepRoot Analytics",    "email": "amitchell@deeproot.io",   "city": "Orlando"},
    {"name": "Beth Perez",          "company": "Clearpath Software",    "email": "bperez@clearpath.com",    "city": "San Jose"},
    {"name": "Chris Roberts",       "company": "Ironwood Consulting",   "email": "croberts@ironwood.net",   "city": "Oakland"},
    {"name": "Diana Turner",        "company": "Mosaic Technology",     "email": "dturner@mosaic.tech",     "city": "Memphis"},
    {"name": "Ethan Phillips",      "company": "Redpoint Systems",      "email": "ephillips@redpoint.com",  "city": "Louisville"},
    {"name": "Fiona Campbell",      "company": "Signal AI",             "email": "fcampbell@signalai.com",  "city": "Baltimore"},
    {"name": "George Parker",       "company": "Summit Analytics",      "email": "gparker@summit.ai",       "city": "Milwaukee"},
    {"name": "Hannah Evans",        "company": "Trident Data",          "email": "hevans@trident.io",       "city": "Albuquerque"},
    {"name": "Ian Edwards",         "company": "Vector Logic",          "email": "iedwards@vectorlogic.com","city": "Tucson"},
    {"name": "Julia Collins",       "company": "Wavelength Corp",       "email": "jcollins@wavelength.com", "city": "Fresno"},
    {"name": "Kevin Stewart",       "company": "Bridgepoint Tech",      "email": "kstewart@bridgepoint.io", "city": "Sacramento"},
    {"name": "Laura Sanchez",       "company": "Cornerstone AI",        "email": "lsanchez@cornerstone.ai", "city": "Raleigh"},
    {"name": "Mike Morris",         "company": "Gridline Solutions",    "email": "mmorris@gridline.com",    "city": "Mesa"},
    {"name": "Nancy Rogers",        "company": "Polaris Tech",          "email": "nrogers@polaris.tech",    "city": "Omaha"},
    {"name": "Oscar Reed",          "company": "Landmark Systems",      "email": "oreed@landmark.io",       "city": "Cleveland"},
    {"name": "Patricia Cook",       "company": "Fairway Analytics",     "email": "pcook@fairway.ai",        "city": "Virginia Beach"},
    {"name": "Raymond Morgan",      "company": "Stockade Networks",     "email": "rmorgan@stockade.net",    "city": "Reno"},
    {"name": "Sophia Bell",         "company": "Keystone Data",         "email": "sbell@keystonedata.com",  "city": "Colorado Springs"},
    {"name": "Thomas Murphy",       "company": "Bastion Technologies",  "email": "tmurphy@bastion.tech",    "city": "Arlington"},
    {"name": "Ursula Bailey",       "company": "Capstone Software",     "email": "ubailey@capstone.com",    "city": "Bakersfield"},
    {"name": "Vincent Rivera",      "company": "Embark AI",             "email": "vrivera@embark.ai",       "city": "Aurora"},
    {"name": "Whitney Cooper",      "company": "Flagship Analytics",    "email": "wcooper@flagship.io",     "city": "Anaheim"},
    {"name": "Xander Richardson",   "company": "Shoreline Systems",     "email": "xrichardson@shoreline.com","city": "Santa Ana"},
    {"name": "Yasmine Cox",         "company": "Keyframe Data",         "email": "ycox@keyframe.io",        "city": "Corpus Christi"},
    {"name": "Zachary Howard",      "company": "Linkage Technology",    "email": "zhoward@linkage.tech",    "city": "Lexington"},
    {"name": "Amy Ward",            "company": "Clearview Systems",     "email": "award@clearview.io",      "city": "Stockton"},
    {"name": "Brandon Torres",      "company": "Brightfield Analytics", "email": "btorres@brightfield.com", "city": "St. Louis"},
    {"name": "Cindy Peterson",      "company": "Redline Consulting",    "email": "cpeterson@redline.net",   "city": "Pittsburgh"},
    {"name": "Derek Gray",          "company": "Irongate Solutions",    "email": "dgray@irongate.com",      "city": "Anchorage"},
    {"name": "Elena Ramirez",       "company": "BlueHarbor Technology", "email": "eramirez@blueharbor.io",  "city": "Stockton"},
    {"name": "Felix James",         "company": "Gridstone AI",          "email": "fjames@gridstone.ai",     "city": "Cincinnati"},
    {"name": "Gloria Watson",       "company": "Compass Analytics",     "email": "gwatson@compass.ai",      "city": "Greensboro"},
    {"name": "Howard Brooks",       "company": "Landmark Data",         "email": "hbrooks@landmarkdata.com","city": "Plano"},
    {"name": "Ingrid Kelly",        "company": "Spectrum Systems",      "email": "ikelly@spectrum.io",      "city": "Henderson"},
    {"name": "Julian Sanders",      "company": "Trailhead Analytics",   "email": "jsanders@trailhead.ai",   "city": "Lincoln"},
]

# ---------------------------------------------------------------------------
# Mutation rules (name, company, city)
# ---------------------------------------------------------------------------

def _mutate_name(name: str, rng: random.Random) -> str:
    parts = name.split()
    variant = rng.choice([
        name,                                                       # exact
        parts[0][0] + ". " + " ".join(parts[1:]),                 # J. Smith
        " ".join(parts[1:]) + ", " + parts[0][0] + ".",           # Smith, J.
        name.upper(),                                               # ALICE JOHNSON
        name.lower(),                                               # alice johnson
        # swap first/last
        " ".join(reversed(parts)) if len(parts) == 2 else name,
        # drop middle if 3-part, else first-name only
        parts[0] if len(parts) >= 2 else name,
        # common typo: double a letter or drop one
        name.replace(name[2], name[2] * 2, 1) if len(name) > 4 else name,
    ])
    return variant


def _mutate_company(company: str, rng: random.Random) -> str:
    replacements = {
        "Solutions": "Sol.",
        "Corporation": "Corp",
        "Industries": "Ind.",
        "Technologies": "Tech",
        "Technology": "Tech",
        "Analytics": "Analytics",  # keep some unchanged
        "Systems": "Sys.",
        "Consulting": "Cons.",
        "Software": "SW",
        "Group": "Grp.",
        "Data": "Data",
        "Networks": "Net",
        "Partners": "Partners",
    }
    variant = rng.choice([
        company,
        company.upper(),
        company.lower(),
        company.split()[0],   # first word only
    ])
    for full, abbrev in replacements.items():
        if rng.random() < 0.4:
            variant = variant.replace(full, abbrev)
    return variant


def _mutate_city(city: str, rng: random.Random) -> str:
    _ALIASES = {
        "New York":      ["NYC", "New york", "New York City"],
        "San Francisco": ["SF", "San Fran", "san francisco"],
        "Los Angeles":   ["LA", "L.A.", "los angeles"],
        "Chicago":       ["Chi-town", "chicago"],
        "Boston":        ["Bos.", "boston"],
        "Seattle":       ["sea", "Seattle WA"],
    }
    if city in _ALIASES and rng.random() < 0.5:
        return rng.choice(_ALIASES[city])
    return city


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class EntityRecord(NamedTuple):
    entity_id:  str    # unique row id e.g. "E001"
    true_id:    str    # canonical id e.g. "C001" — ground truth for eval
    source:     str    # "crm" | "erp" | "support"
    name:       str
    company:    str
    email:      str
    city:       str


def generate_entities(seed: int = SEED) -> list[EntityRecord]:
    """
    Return a list of EntityRecord namedtuples with intentional duplicates.
    Each canonical entity appears in 1–3 sources with mutations.
    """
    rng = random.Random(seed)
    records: list[EntityRecord] = []
    sources = ["crm", "erp", "support"]

    for idx, canon in enumerate(_CANONICAL):
        true_id = f"C{idx + 1:03d}"
        n_copies = rng.choices([1, 2, 3], weights=[0.3, 0.5, 0.2])[0]
        chosen_sources = rng.sample(sources, k=n_copies)

        for src in chosen_sources:
            if src == "crm":
                # CRM tends to have clean data
                name    = _mutate_name(canon["name"], rng) if rng.random() < 0.3 else canon["name"]
                company = canon["company"]
                city    = canon["city"]
            elif src == "erp":
                # ERP uses abbreviations
                name    = _mutate_name(canon["name"], rng)
                company = _mutate_company(canon["company"], rng)
                city    = _mutate_city(canon["city"], rng)
            else:
                # Support portal often has user-typed freeform entries
                name    = _mutate_name(canon["name"], rng)
                company = _mutate_company(canon["company"], rng)
                city    = _mutate_city(canon["city"], rng)

            entity_id = f"E{len(records) + 1:04d}"
            records.append(EntityRecord(
                entity_id=entity_id,
                true_id=true_id,
                source=src,
                name=name,
                company=company,
                email=canon["email"],   # email is consistent (key signal)
                city=city,
            ))

    return records


def load_or_create_table(db_path: str | Path, seed: int = SEED) -> list[EntityRecord]:
    """
    Persist the synthetic entity records into the given SQLite database
    (creates the table if it doesn't exist) and return the records.
    Idempotent: if the table already has data, returns without regenerating.
    """
    records = generate_entities(seed)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS entity_records (
            entity_id  TEXT PRIMARY KEY,
            true_id    TEXT NOT NULL,
            source     TEXT NOT NULL,
            name       TEXT NOT NULL,
            company    TEXT NOT NULL,
            email      TEXT NOT NULL,
            city       TEXT NOT NULL
        )
    """)
    existing = conn.execute("SELECT COUNT(*) FROM entity_records").fetchone()[0]
    if existing == 0:
        conn.executemany(
            "INSERT OR IGNORE INTO entity_records VALUES (?,?,?,?,?,?,?)",
            records,
        )
        conn.commit()
    conn.close()
    return records


if __name__ == "__main__":
    recs = generate_entities()
    print(f"Generated {len(recs)} entity records from {len(_CANONICAL)} canonical entities")
    # Show first few duplicates
    from collections import Counter
    counts = Counter(r.true_id for r in recs)
    dupes = [(tid, n) for tid, n in counts.items() if n > 1]
    print(f"Entities appearing in 2+ sources: {len(dupes)}")
    for tid, n in dupes[:5]:
        group = [r for r in recs if r.true_id == tid]
        print(f"\n  {tid} ({n} copies):")
        for r in group:
            print(f"    [{r.source:7s}] {r.name!r:30s} | {r.company!r:28s} | {r.city}")
