from __future__ import annotations

from dataclasses import dataclass

from law_usa.models import US_STATE_CODES


@dataclass(frozen=True)
class StateRegistryEntry:
    """Canonical metadata and source slugs/URLs for a US state."""

    code: str
    jurisdiction: str
    name: str
    cornell_slug: str
    bluebook_prefix: str
    public_law_url: str | None = None
    onecle_slug: str | None = None


STATE_REGISTRY: dict[str, StateRegistryEntry] = {
    "AL": StateRegistryEntry("AL", "US-AL", "Alabama", "alabama", "Ala.", None, "alabama"),
    "AK": StateRegistryEntry("AK", "US-AK", "Alaska", "alaska", "Alaska", None, "alaska"),
    "AZ": StateRegistryEntry("AZ", "US-AZ", "Arizona", "arizona", "Ariz.", None, "arizona"),
    "AR": StateRegistryEntry("AR", "US-AR", "Arkansas", "arkansas", "Ark.", None, "arkansas"),
    "CA": StateRegistryEntry(
        "CA",
        "US-CA",
        "California",
        "california",
        "Cal.",
        "https://california.public.law/codes",
        "california",
    ),
    "CO": StateRegistryEntry(
        "CO",
        "US-CO",
        "Colorado",
        "colorado",
        "Colo.",
        "https://colorado.public.law/statutes",
        None,
    ),
    "CT": StateRegistryEntry("CT", "US-CT", "Connecticut", "connecticut", "Conn.", None, None),
    "DE": StateRegistryEntry("DE", "US-DE", "Delaware", "delaware", "Del.", None, None),
    "FL": StateRegistryEntry(
        "FL",
        "US-FL",
        "Florida",
        "florida",
        "Fla.",
        "https://florida.public.law/statutes",
        "florida",
    ),
    "GA": StateRegistryEntry("GA", "US-GA", "Georgia", "georgia", "Ga.", None, "georgia"),
    "HI": StateRegistryEntry("HI", "US-HI", "Hawaii", "hawaii", "Haw.", None, "hawaii"),
    "ID": StateRegistryEntry("ID", "US-ID", "Idaho", "idaho", "Idaho", None, None),
    "IL": StateRegistryEntry("IL", "US-IL", "Illinois", "illinois", "Ill.", None, "illinois"),
    "IN": StateRegistryEntry("IN", "US-IN", "Indiana", "indiana", "Ind.", None, "indiana"),
    "IA": StateRegistryEntry("IA", "US-IA", "Iowa", "iowa", "Iowa", None, None),
    "KS": StateRegistryEntry("KS", "US-KS", "Kansas", "kansas", "Kan.", None, None),
    "KY": StateRegistryEntry("KY", "US-KY", "Kentucky", "kentucky", "Ky.", None, None),
    "LA": StateRegistryEntry("LA", "US-LA", "Louisiana", "louisiana", "La.", None, None),
    "ME": StateRegistryEntry("ME", "US-ME", "Maine", "maine", "Me.", None, None),
    "MD": StateRegistryEntry("MD", "US-MD", "Maryland", "maryland", "Md.", None, None),
    "MA": StateRegistryEntry("MA", "US-MA", "Massachusetts", "massachusetts", "Mass.", None, "massachusetts"),
    "MI": StateRegistryEntry("MI", "US-MI", "Michigan", "michigan", "Mich.", None, "michigan"),
    "MN": StateRegistryEntry("MN", "US-MN", "Minnesota", "minnesota", "Minn.", None, None),
    "MS": StateRegistryEntry("MS", "US-MS", "Mississippi", "mississippi", "Miss.", None, None),
    "MO": StateRegistryEntry("MO", "US-MO", "Missouri", "missouri", "Mo.", None, None),
    "MT": StateRegistryEntry("MT", "US-MT", "Montana", "montana", "Mont.", None, None),
    "NE": StateRegistryEntry("NE", "US-NE", "Nebraska", "nebraska", "Neb.", None, None),
    "NV": StateRegistryEntry(
        "NV",
        "US-NV",
        "Nevada",
        "nevada",
        "Nev.",
        "https://nevada.public.law/statutes",
        "nevada",
    ),
    "NH": StateRegistryEntry("NH", "US-NH", "New Hampshire", "new-hampshire", "N.H.", None, None),
    "NJ": StateRegistryEntry("NJ", "US-NJ", "New Jersey", "new-jersey", "N.J.", None, "new-jersey"),
    "NM": StateRegistryEntry("NM", "US-NM", "New Mexico", "new-mexico", "N.M.", None, None),
    "NY": StateRegistryEntry(
        "NY",
        "US-NY",
        "New York",
        "new-york",
        "N.Y.",
        "https://newyork.public.law/laws",
        "new-york",
    ),
    "NC": StateRegistryEntry("NC", "US-NC", "North Carolina", "north-carolina", "N.C.", None, "north-carolina"),
    "ND": StateRegistryEntry("ND", "US-ND", "North Dakota", "north-dakota", "N.D.", None, None),
    "OH": StateRegistryEntry("OH", "US-OH", "Ohio", "ohio", "Ohio", None, "ohio"),
    "OK": StateRegistryEntry("OK", "US-OK", "Oklahoma", "oklahoma", "Okla.", None, None),
    "OR": StateRegistryEntry(
        "OR",
        "US-OR",
        "Oregon",
        "oregon",
        "Or.",
        "https://oregon.public.law/statutes",
        "oregon",
    ),
    "PA": StateRegistryEntry("PA", "US-PA", "Pennsylvania", "pennsylvania", "Pa.", None, "pennsylvania"),
    "RI": StateRegistryEntry("RI", "US-RI", "Rhode Island", "rhode-island", "R.I.", None, None),
    "SC": StateRegistryEntry("SC", "US-SC", "South Carolina", "south-carolina", "S.C.", None, None),
    "SD": StateRegistryEntry("SD", "US-SD", "South Dakota", "south-dakota", "S.D.", None, None),
    "TN": StateRegistryEntry("TN", "US-TN", "Tennessee", "tennessee", "Tenn.", None, None),
    "TX": StateRegistryEntry(
        "TX",
        "US-TX",
        "Texas",
        "texas",
        "Tex.",
        "https://texas.public.law/statutes",
        "texas",
    ),
    "UT": StateRegistryEntry("UT", "US-UT", "Utah", "utah", "Utah", None, None),
    "VT": StateRegistryEntry("VT", "US-VT", "Vermont", "vermont", "Vt.", None, None),
    "VA": StateRegistryEntry("VA", "US-VA", "Virginia", "virginia", "Va.", None, "virginia"),
    "WA": StateRegistryEntry("WA", "US-WA", "Washington", "washington", "Wash.", None, "washington"),
    "WV": StateRegistryEntry("WV", "US-WV", "West Virginia", "west-virginia", "W.Va.", None, None),
    "WI": StateRegistryEntry("WI", "US-WI", "Wisconsin", "wisconsin", "Wis.", None, None),
    "WY": StateRegistryEntry("WY", "US-WY", "Wyoming", "wyoming", "Wyo.", None, None),
}

assert frozenset(STATE_REGISTRY.keys()) == US_STATE_CODES, (
    "STATE_REGISTRY must cover all 50 US states"
)


def resolve_states(states: list[str] | None = None) -> list[StateRegistryEntry]:
    """Resolve state filter (None or ['ALL'] -> all 50 states; else specific codes/US-XX)."""
    if not states or any(s.strip().upper() == "ALL" for s in states):
        return [STATE_REGISTRY[code] for code in sorted(STATE_REGISTRY.keys())]

    resolved: list[StateRegistryEntry] = []
    seen: set[str] = set()
    for raw in states:
        cleaned = raw.strip().upper()
        if cleaned.startswith("US-"):
            cleaned = cleaned[3:]
        if cleaned not in STATE_REGISTRY:
            raise ValueError(f"Unknown US state code: '{raw}'")
        if cleaned not in seen:
            seen.add(cleaned)
            resolved.append(STATE_REGISTRY[cleaned])
    return resolved
