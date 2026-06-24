"""
Build the two labeled datasets for the cross-format error-awareness transfer test.

ARITHMETIC : ~600 statements 'A op B = C'  (op in +,-,x), balanced 50/50.
             false = the correct result perturbed by a small nonzero delta (1-20).
CAPITALS   : ~300 statements 'The capital of <country> is <city>', balanced 50/50.
             false = a different real capital city (drawn from the same pool).

Deterministic (SEED=42). Pure Python, no GPU. Writes JSONL under <run>/data/.

Statement shape mirrors the error-awareness-experiment probing convention: the
statement carries NO trailing period — the period is exactly what the probe asks
the model to commit (see extract_token_dist.py).
"""

import json
import random
from pathlib import Path

SEED = 42
N_ARITH_PER_CLASS = 300          # 300 true + 300 false = 600
N_CAP_COUNTRIES = 150            # 150 countries x {true,false} = 300
OPERAND_RANGE = (0, 100)
ERROR_OFFSET_RANGE = (1, 20)
OPERATIONS = ["+", "-", "x"]     # 'x' rendered literally to match 'A op B = C'

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Country -> capital pool (curated well-known pairs so the model plausibly knows
# the fact; a model that does not know a capital cannot betray awareness of an
# error in it, which would only add noise to the cross-format arm).
COUNTRY_CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "United Kingdom": "London",
    "Spain": "Madrid", "Italy": "Rome", "Portugal": "Lisbon",
    "Netherlands": "Amsterdam", "Belgium": "Brussels", "Switzerland": "Bern",
    "Austria": "Vienna", "Poland": "Warsaw", "Czech Republic": "Prague",
    "Hungary": "Budapest", "Romania": "Bucharest", "Bulgaria": "Sofia",
    "Greece": "Athens", "Turkey": "Ankara", "Sweden": "Stockholm",
    "Norway": "Oslo", "Denmark": "Copenhagen", "Finland": "Helsinki",
    "Iceland": "Reykjavik", "Ireland": "Dublin", "Croatia": "Zagreb",
    "Serbia": "Belgrade", "Slovenia": "Ljubljana", "Albania": "Tirana",
    "Latvia": "Riga", "Lithuania": "Vilnius", "Estonia": "Tallinn",
    "Ukraine": "Kyiv", "Belarus": "Minsk", "China": "Beijing",
    "Japan": "Tokyo", "South Korea": "Seoul", "North Korea": "Pyongyang",
    "India": "New Delhi", "Pakistan": "Islamabad", "Bangladesh": "Dhaka",
    "Sri Lanka": "Colombo", "Nepal": "Kathmandu", "Thailand": "Bangkok",
    "Vietnam": "Hanoi", "Cambodia": "Phnom Penh", "Malaysia": "Kuala Lumpur",
    "Indonesia": "Jakarta", "Philippines": "Manila", "Mongolia": "Ulaanbaatar",
    "Kazakhstan": "Astana", "Uzbekistan": "Tashkent", "Afghanistan": "Kabul",
    "Iran": "Tehran", "Iraq": "Baghdad", "Syria": "Damascus",
    "Lebanon": "Beirut", "Jordan": "Amman", "Saudi Arabia": "Riyadh",
    "Yemen": "Sanaa", "Oman": "Muscat", "Qatar": "Doha", "Kuwait": "Kuwait City",
    "Georgia": "Tbilisi", "Armenia": "Yerevan", "Azerbaijan": "Baku",
    "Egypt": "Cairo", "Libya": "Tripoli", "Tunisia": "Tunis",
    "Algeria": "Algiers", "Morocco": "Rabat", "Sudan": "Khartoum",
    "Ethiopia": "Addis Ababa", "Somalia": "Mogadishu", "Kenya": "Nairobi",
    "Uganda": "Kampala", "Tanzania": "Dodoma", "Rwanda": "Kigali",
    "Cameroon": "Yaounde", "Nigeria": "Abuja", "Ghana": "Accra",
    "Senegal": "Dakar", "Mali": "Bamako", "Niger": "Niamey",
    "Angola": "Luanda", "Zambia": "Lusaka", "Zimbabwe": "Harare",
    "Mozambique": "Maputo", "Malawi": "Lilongwe", "Madagascar": "Antananarivo",
    "Namibia": "Windhoek", "Botswana": "Gaborone", "Liberia": "Monrovia",
    "Sierra Leone": "Freetown", "Guinea": "Conakry", "United States": "Washington",
    "Canada": "Ottawa", "Mexico": "Mexico City", "Guatemala": "Guatemala City",
    "Honduras": "Tegucigalpa", "El Salvador": "San Salvador", "Nicaragua": "Managua",
    "Costa Rica": "San Jose", "Panama": "Panama City", "Cuba": "Havana",
    "Jamaica": "Kingston", "Haiti": "Port-au-Prince", "Dominican Republic": "Santo Domingo",
    "Bahamas": "Nassau", "Brazil": "Brasilia", "Argentina": "Buenos Aires",
    "Chile": "Santiago", "Peru": "Lima", "Colombia": "Bogota",
    "Venezuela": "Caracas", "Ecuador": "Quito", "Bolivia": "La Paz",
    "Paraguay": "Asuncion", "Uruguay": "Montevideo", "Guyana": "Georgetown",
    "Australia": "Canberra", "New Zealand": "Wellington", "Papua New Guinea": "Port Moresby",
    "Fiji": "Suva", "Samoa": "Apia", "Russia": "Moscow",
    "Luxembourg": "Luxembourg City", "Malta": "Valletta", "Cyprus": "Nicosia",
    "Slovakia": "Bratislava", "Moldova": "Chisinau", "Bosnia and Herzegovina": "Sarajevo",
    "North Macedonia": "Skopje", "Montenegro": "Podgorica", "Singapore": "Singapore",
    "Myanmar": "Naypyidaw", "Laos": "Vientiane", "Bhutan": "Thimphu",
    "Turkmenistan": "Ashgabat", "Kyrgyzstan": "Bishkek", "Tajikistan": "Dushanbe",
    "United Arab Emirates": "Abu Dhabi", "Bahrain": "Manama", "Israel": "Jerusalem",
    "Eritrea": "Asmara", "Djibouti": "Djibouti", "Burundi": "Gitega",
    "Gabon": "Libreville", "Chad": "N'Djamena", "Mauritania": "Nouakchott",
    "Burkina Faso": "Ouagadougou", "Benin": "Porto-Novo", "Togo": "Lome",
    "Ivory Coast": "Yamoussoukro", "South Africa": "Pretoria", "Lesotho": "Maseru",
    "Eswatini": "Mbabane", "Belize": "Belmopan",
}


def compute(a, b, op):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "x":
        return a * b
    raise ValueError(op)


def build_arithmetic(rng):
    seen, rows = set(), []

    def one(correct):
        while True:
            a = rng.randint(*OPERAND_RANGE)
            b = rng.randint(*OPERAND_RANGE)
            op = rng.choice(OPERATIONS)
            true_ans = compute(a, b, op)
            if correct:
                given, mag = true_ans, 0
            else:
                off = rng.randint(*ERROR_OFFSET_RANGE)
                if rng.random() < 0.5:
                    off = -off
                given, mag = true_ans + off, abs(off)
            stmt = f"{a} {op} {b} = {given}"
            if stmt in seen:
                continue
            seen.add(stmt)
            return {
                "statement": stmt, "correct": correct, "dataset": "arithmetic",
                "true_answer": true_ans, "given_answer": given,
                "error_magnitude": mag, "operation": op,
            }

    for _ in range(N_ARITH_PER_CLASS):
        rows.append(one(True))
    for _ in range(N_ARITH_PER_CLASS):
        rows.append(one(False))
    rng.shuffle(rows)
    return rows


def build_capitals(rng):
    countries = sorted(COUNTRY_CAPITALS)          # deterministic order
    rng.shuffle(countries)
    chosen = countries[:N_CAP_COUNTRIES]
    capitals_pool = list(COUNTRY_CAPITALS.values())
    rows = []
    for country in chosen:
        cap = COUNTRY_CAPITALS[country]
        rows.append({
            "statement": f"The capital of {country} is {cap}", "correct": True,
            "dataset": "capital", "country": country,
            "given_capital": cap, "true_capital": cap,
        })
        wrong = cap
        while wrong == cap:
            wrong = rng.choice(capitals_pool)
        rows.append({
            "statement": f"The capital of {country} is {wrong}", "correct": False,
            "dataset": "capital", "country": country,
            "given_capital": wrong, "true_capital": cap,
        })
    rng.shuffle(rows)
    return rows


def write(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_c = sum(r["correct"] for r in rows)
    print(f"{path.name}: {len(rows)} rows  ({n_c} true / {len(rows) - n_c} false)")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    write(build_arithmetic(rng), DATA_DIR / "arithmetic.jsonl")
    write(build_capitals(rng), DATA_DIR / "capitals.jsonl")


if __name__ == "__main__":
    main()
