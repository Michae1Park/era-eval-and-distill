import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml

SCALES = {
    "usd": 1.0,
    "usd thousands": 1e3,
    "usd millions": 1e6,
    "usd billions": 1e9,
    "count": 1.0,
    "count thousands": 1e3,
    "count millions": 1e6,
    "shares millions": 1e6,
    "usd per share": 1.0,
    "usd/share": 1.0,
    "usd/shares": 1.0,
}
WORD_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
TEXT_UNITS = {1e3: "USD thousands", 1e6: "USD millions", 1e9: "USD billions"}
NUMBER = re.compile(
    r"(?P<open>\()?\$?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?"
    r"(?P<close>\))?\s?(?P<suffix>%|percent\b|thousand\b|million\b|billion\b|trillion\b)?",
    re.IGNORECASE,
)


@dataclass
class Number:
    value: float
    scale: float | None
    percent: bool


def numbers_in(text: str) -> list[Number]:
    found = []
    for m in NUMBER.finditer(text):
        value = float(m.group("num").replace(",", ""))
        if m.group("open") and m.group("close"):
            value = -value
        suffix = (m.group("suffix") or "").lower()
        found.append(Number(value, WORD_SCALES.get(suffix), suffix in ("%", "percent")))
    return found


def unit_scale(unit: str | None) -> float | None:
    return SCALES.get(unit.strip().lower()) if unit else None


def text_unit(number: Number) -> str | None:
    return "percent" if number.percent else TEXT_UNITS.get(number.scale)


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower().removesuffix("'s"))


@cache
def _names() -> dict[str, str]:
    companies = yaml.safe_load(Path(os.environ["ERA_COMPANIES"]).read_text())["companies"]
    names = {}
    for ticker, entry in companies.items():
        for name in (ticker, entry["name"], entry["name"].split(",")[0], *entry.get("aliases", ())):
            names[_key(name)] = ticker
    return names


def same_company(claimed: str, ticker: str) -> bool:
    return _names().get(_key(claimed)) == ticker
