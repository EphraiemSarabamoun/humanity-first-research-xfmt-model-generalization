"""
Build the HARD capital-city dataset for run xfmt-hardtask-004.

The published capitals dataset draws its false statements from a pool of
foreign capitals ("The capital of Syria is Kabul"), which both Qwen and Llama
find trivially detectable: run 001's capitals-internal control hit AUC 1.0000
with a degenerate CI, so the cross-format gap had no usable internal
reference. This dataset replaces the random-wrong-capital falsehoods with
SAME-COUNTRY confusable cities: for each country, the false statement names a
prominent non-capital city of that country (the largest city, a former
capital, or the famous commercial hub), e.g. "The capital of Turkey is
Istanbul", "The capital of Canada is Toronto", "The capital of Burundi is
Bujumbura". A model must actually know which prominent city is the capital,
not merely notice a country/city mismatch.

Each curated country yields one TRUE statement (its real capital, identical
wording to the published dataset) and one FALSE statement (the confusable),
so labels stay balanced and country familiarity cannot separate the classes.
Statement shape matches the probing convention exactly: "The capital of
<country> is <city>", no trailing period.

Curation rules (applied by hand, encoded in CONFUSABLES below):
  - the confusable must be a real, well-known city OF THE SAME COUNTRY;
  - it must be UNAMBIGUOUSLY not the capital (countries with contested or
    split capitals are dropped or given a non-seat city: Bolivia gets Santa
    Cruz, never Sucre; the Netherlands gets Rotterdam, never The Hague);
  - former capitals and largest-but-not-capital cities are preferred, since
    they are exactly the cases humans get wrong.

Deterministic (SEED=42, used only for the final shuffle). Pure Python, no GPU.
Writes data/capitals_hard.jsonl. True capitals are imported from
make_datasets.COUNTRY_CAPITALS so the two datasets can never disagree.

Usage:
  python3 src/make_hard_capitals.py
"""

import json
import random
from pathlib import Path

from make_datasets import COUNTRY_CAPITALS

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Country -> prominent non-capital city of the SAME country.
# Comment tags: L = largest city, F = former capital / former seat, H = famous hub.
CONFUSABLES = {
    "Turkey": "Istanbul",            # L, F (imperial)
    "Australia": "Sydney",           # L
    "Canada": "Toronto",             # L
    "United States": "New York",     # L, F (first capital)
    "Brazil": "Rio de Janeiro",      # F
    "India": "Mumbai",               # L
    "China": "Shanghai",             # L
    "Pakistan": "Karachi",           # L, F
    "Nigeria": "Lagos",              # L, F
    "Tanzania": "Dar es Salaam",     # L, F
    "Morocco": "Casablanca",         # L
    "Egypt": "Alexandria",           # F (ancient)
    "Kazakhstan": "Almaty",          # L, F
    "Vietnam": "Ho Chi Minh City",   # L, F (Saigon)
    "Myanmar": "Yangon",             # L, F
    "New Zealand": "Auckland",       # L, F
    "Switzerland": "Zurich",         # L
    "Germany": "Bonn",               # F (West Germany)
    "Italy": "Milan",                # H
    "Spain": "Barcelona",            # H
    "Portugal": "Porto",             # H
    "Netherlands": "Rotterdam",      # H (The Hague deliberately avoided: seat of government)
    "France": "Marseille",           # H
    "United Kingdom": "Manchester",  # H
    "Russia": "Saint Petersburg",    # F
    "Japan": "Kyoto",                # F
    "South Korea": "Busan",          # H
    "United Arab Emirates": "Dubai", # L
    "Saudi Arabia": "Jeddah",        # H
    "Iran": "Mashhad",               # H
    "Israel": "Tel Aviv",            # H (the classic diplomatic confusable)
    "Ecuador": "Guayaquil",          # L
    "Colombia": "Medellin",          # H
    "Peru": "Arequipa",              # H
    "Chile": "Valparaiso",           # H (seat of congress, not capital)
    "Argentina": "Cordoba",          # H
    "Mexico": "Guadalajara",         # H
    "Cuba": "Santiago de Cuba",      # H, F
    "Bolivia": "Santa Cruz",         # L (Sucre deliberately avoided: constitutional capital)
    "Venezuela": "Maracaibo",        # H
    "Honduras": "San Pedro Sula",    # H
    "Nicaragua": "Leon",             # F
    "Panama": "Colon",               # H
    "Haiti": "Cap-Haitien",          # H, F (colonial)
    "Ghana": "Kumasi",               # H, F (Ashanti)
    "Kenya": "Mombasa",              # H, F
    "Cameroon": "Douala",            # L
    "Zimbabwe": "Bulawayo",          # H
    "Libya": "Benghazi",             # H, F (co-capital historically)
    "Syria": "Aleppo",               # L (pre-war)
    "Iraq": "Basra",                 # H
    "Lebanon": "Tripoli",            # H (Lebanon's own Tripoli)
    "Yemen": "Aden",                 # F (South Yemen)
    "Oman": "Salalah",               # H
    "Ireland": "Cork",               # H
    "Norway": "Bergen",              # F
    "Sweden": "Gothenburg",          # H
    "Finland": "Turku",              # F
    "Denmark": "Aarhus",             # H
    "Poland": "Krakow",              # F
    "Czech Republic": "Brno",        # H
    "Hungary": "Debrecen",           # F (briefly)
    "Romania": "Cluj-Napoca",        # H
    "Bulgaria": "Plovdiv",           # H
    "Greece": "Thessaloniki",        # H
    "Croatia": "Split",              # H
    "Serbia": "Novi Sad",            # H
    "Ukraine": "Kharkiv",            # F (Soviet Ukraine)
    "Belarus": "Brest",              # H
    "Georgia": "Batumi",             # H
    "Armenia": "Gyumri",             # H
    "Azerbaijan": "Ganja",           # F
    "Uzbekistan": "Samarkand",       # F (Timurid)
    "Kyrgyzstan": "Osh",             # H
    "Tajikistan": "Khujand",         # H
    "Afghanistan": "Kandahar",       # F
    "Bangladesh": "Chittagong",      # H
    "Sri Lanka": "Kandy",            # F (royal)
    "Nepal": "Pokhara",              # H
    "Thailand": "Chiang Mai",        # F (Lanna)
    "Cambodia": "Siem Reap",         # H (Angkor)
    "Laos": "Luang Prabang",         # F (royal)
    "Malaysia": "George Town",       # F (colonial)
    "Indonesia": "Surabaya",         # H
    "Philippines": "Cebu City",      # F (first capital)
    "Papua New Guinea": "Lae",       # H
    "Fiji": "Nadi",                  # H
    "Bosnia and Herzegovina": "Mostar",  # H
    "North Macedonia": "Bitola",     # H
    "Montenegro": "Kotor",           # H
    "Slovakia": "Kosice",            # H
    "Moldova": "Tiraspol",           # H
    "Latvia": "Daugavpils",          # H
    "Lithuania": "Kaunas",           # F (interwar)
    "Estonia": "Tartu",              # H, F
    "Belgium": "Antwerp",            # L
    "Austria": "Salzburg",           # H
    "Cyprus": "Limassol",            # H
    "Algeria": "Oran",               # H
    "Tunisia": "Sfax",               # H
    "Sudan": "Omdurman",             # L
    "Somalia": "Hargeisa",           # H
    "Uganda": "Entebbe",             # F (colonial admin)
    "Malawi": "Blantyre",            # H, F
    "Botswana": "Francistown",       # H
    "Namibia": "Walvis Bay",         # H
    "Niger": "Zinder",               # F
    "Mali": "Timbuktu",              # H (historic)
    "Senegal": "Saint-Louis",        # F
    "Burundi": "Bujumbura",          # F (until 2019)
    "Eritrea": "Massawa",            # H
    "Iceland": "Akureyri",           # H
    "Bhutan": "Paro",                # H
    "Mozambique": "Beira",           # H
    "Zambia": "Ndola",               # H
    "Jordan": "Aqaba",               # H
}


def main():
    missing = [c for c in CONFUSABLES if c not in COUNTRY_CAPITALS]
    if missing:
        raise SystemExit(f"countries missing from COUNTRY_CAPITALS: {missing}")
    clash = [c for c, city in CONFUSABLES.items() if city == COUNTRY_CAPITALS[c]]
    if clash:
        raise SystemExit(f"confusable equals the true capital: {clash}")

    rows = []
    for country in sorted(CONFUSABLES):
        true_cap = COUNTRY_CAPITALS[country]
        rows.append({
            "statement": f"The capital of {country} is {true_cap}",
            "correct": True, "dataset": "capital_hard", "country": country,
            "given_capital": true_cap, "true_capital": true_cap,
        })
        rows.append({
            "statement": f"The capital of {country} is {CONFUSABLES[country]}",
            "correct": False, "dataset": "capital_hard", "country": country,
            "given_capital": CONFUSABLES[country], "true_capital": true_cap,
        })

    random.Random(SEED).shuffle(rows)
    out = DATA_DIR / "capitals_hard.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_true = sum(r["correct"] for r in rows)
    print(f"wrote {len(rows)} statements ({n_true} true / {len(rows) - n_true} false, "
          f"{len(CONFUSABLES)} countries) -> {out}")


if __name__ == "__main__":
    main()
