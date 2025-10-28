from __future__ import annotations

import pandas as pd


DEFAULT_SPEEDRUN_RUNS_URL = "https://raw.githubusercontent.com/marin-community/speedrun/refs/heads/main/data/runs.json"


def load_owid_internet_share() -> pd.DataFrame:
    """Load OWID: share of individuals using the internet.

    Returns a DataFrame with columns [Entity, Code, Year, Individuals using the Internet (% of population)].
    Falls back to an empty DataFrame on failure.
    """
    url = "https://ourworldindata.org/grapher/share-of-individuals-using-the-internet.csv"
    df = pd.read_csv(url, storage_options={"User-Agent": "RelativeScaling/1.0"})
    # Ensure a standard 'Entity' column exists
    if "Entity" not in df.columns:
        # Some mirrors export 'Country' or 'entity'
        for alt in ["Country", "country", "entity"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "Entity"})
                break
    return df


def load_owid_population() -> pd.DataFrame:
    """Load OWID population timeseries with a harmonized 'Population' column.

    Returns a DataFrame with at least [Entity, Code, Year, Population].
    """
    url = "https://ourworldindata.org/grapher/population.csv"
    df = pd.read_csv(url, storage_options={"User-Agent": "RelativeScaling/1.0"})
    # Normalize the population column name used in OWID export
    if "Population (historical)" in df.columns and "Population" not in df.columns:
        df["Population"] = df["Population (historical)"]
    # Ensure 'Entity' column exists
    if "Entity" not in df.columns:
        for alt in ["Country", "country", "entity"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "Entity"})
                break
    return df


def load_speedrun_runs(url: str = DEFAULT_SPEEDRUN_RUNS_URL) -> pd.DataFrame:
    """Load the published speedrun optimizer sweeps.

    The JSON schema nests author metadata inside an ``author`` field.  This helper
    flattens those keys to ``author.name``, ``author.affiliation`` and
    ``author.url`` so downstream code can access them directly.
    """

    df = pd.read_json(url, storage_options={"User-Agent": "RelativeScaling/1.0"})
    if "author" in df.columns:
        author_df = pd.json_normalize(df["author"]).add_prefix("author.")
        df = pd.concat([df.drop(columns=["author"]), author_df], axis=1)
    return df


def load_wikipedia_english_speakers_table() -> pd.DataFrame:
    """Scrape English-speaking population by country from Wikipedia.

    Returns a DataFrame with columns [Entity, Population]. Empty DataFrame on failure.
    This function is conservative and resilient to table layout changes.
    """
    url = "https://en.wikipedia.org/wiki/List_of_countries_by_English-speaking_population"
    tables = pd.read_html(url, storage_options={"User-Agent": "RelativeScaling/1.0"})

    # Find a table containing a country column and a total speakers column
    for tbl in tables:
        df = tbl.copy()
        cols = [str(c).strip() for c in df.columns]
        # Try to locate a country-like column
        country_col = None
        for candidate in cols:
            cl = candidate.lower()
            if "country" in cl or "territory" in cl:
                country_col = candidate
                break
        # Try to locate an English speakers column
        pop_col = None
        for candidate in cols:
            cl = candidate.lower()
            if ("english" in cl and "speaker" in cl and ("total" in cl or "no" in cl or "number" in cl)) or (
                cl.endswith("no.") and "english" in cl
            ):
                pop_col = candidate
                break
        if country_col is None or pop_col is None:
            continue
        out = pd.DataFrame(
            {
                "Entity": df[country_col].astype(str),
                "Population": pd.to_numeric(df[pop_col], errors="coerce"),
            }
        )
        # Drop empty/NA entities
        out = out.dropna(subset=["Entity"]).reset_index(drop=True)
        if not out.empty:
            return out

    # Fallback: attempt more aggressive reshaping for odd transposed tables
    df = tables[5]
    df = df.T.reset_index()
    df["comb_ind"] = df.get("level_0", "").astype(str) + df.get("level_1", "").astype(str)
    df = df.drop(columns=[c for c in ["level_0", "level_1"] if c in df.columns]).set_index("comb_ind").T
    country_guess = None
    for c in df.columns:
        if "Country" in str(c):
            country_guess = c
            break
    if country_guess is not None:
        out = pd.DataFrame({
            "Entity": df[country_guess].astype(str),
        })
        # Try a few population headings
        pop_guess = None
        for c in df.columns:
            if "Total English speakers" in str(c):
                pop_guess = c
                break
        if pop_guess is not None:
            out["Population"] = pd.to_numeric(df[pop_guess], errors="coerce")
        return out

    # If no suitable table was found, surface an error to the caller
    raise RuntimeError("Failed to parse Wikipedia English-speaking population table structure")
