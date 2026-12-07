"""
Fuente pública y gratis de preguntas resueltas: ForecastBench.

ForecastBench (https://www.forecastbench.org, licencia CC BY-SA 4.0) publica cada
dos semanas un "question set" con preguntas de Metaculus, Polymarket, Manifold e
INFER, congeladas en una fecha (freeze), y después un "resolution set" con cómo
terminaron. No hace falta cuenta ni clave.

Usamos solo las preguntas de mercados/plataformas (sí/no) que ya se resolvieron
de verdad (resolved = true y resultado 0 o 1). La fecha "de hoy" que ve el bot es
la fecha de congelamiento del question set; como referencia guardamos el precio
del mercado o la predicción de la comunidad en esa misma fecha.
"""
from __future__ import annotations

import json
import logging
import zlib
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable

import requests

from backtest import ResolvedQuestion

logger = logging.getLogger(__name__)

RAW_BASE = "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main/datasets"
LIST_URL = "https://api.github.com/repos/forecastingresearch/forecastbench-datasets/contents/datasets/resolution_sets"

# Fuentes con preguntas de sí/no "de verdad" (las de series de datos como FRED o
# ACLED son plantillas con varios horizontes y no se parecen al torneo).
MARKET_SOURCES = ("metaculus", "polymarket", "manifold", "infer")

# Los sets salen cada 14 días sobre la misma grilla que arranca el 21/7/2024
# (con algunos huecos). Solo se usa si no se puede listar el repositorio.
FIRST_KNOWN_SET = date(2024, 7, 21)

Fetcher = Callable[[str], Any]  # url -> JSON (o None si no existe)


def http_json(url: str) -> Any:
    resp = requests.get(url, timeout=60)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def list_set_dates(fetch: Fetcher, since: date, until: date) -> list[date]:
    """Fechas de los resolution sets publicados entre since y until."""
    dates: list[date] = []
    try:
        listing = fetch(LIST_URL)
        for item in listing or []:
            name = item.get("name", "")
            if name.endswith("_resolution_set.json"):
                dates.append(date.fromisoformat(name[:10]))
    except Exception as e:
        logger.info(f"No pude listar ForecastBench por la API de GitHub ({e}); pruebo fechas cada 14 días.")
    if not dates:
        d = FIRST_KNOWN_SET
        while d <= until:
            dates.append(d)
            d += timedelta(days=14)
    return sorted(d for d in dates if since <= d <= until)


def _stable_int(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def _criteria(q: dict) -> str:
    real = (q.get("market_info_resolution_criteria") or "").strip()
    pointer = (q.get("resolution_criteria") or "").strip()
    if real and real != "N/A":
        return real
    return pointer


def _float_or_none(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if 0.0 <= v <= 1.0 else None


def questions_from_set(question_set: dict, resolution_set: dict) -> list[ResolvedQuestion]:
    """Cruza un question set con su resolution set y devuelve las ya resueltas."""
    resolved: dict[tuple[str, str], dict] = {}
    for r in resolution_set.get("resolutions", []):
        if r.get("source") not in MARKET_SOURCES or not r.get("resolved"):
            continue
        if r.get("resolved_to") not in (0, 1, 0.0, 1.0):
            continue
        if isinstance(r.get("id"), list):  # preguntas combinadas: no las usamos
            continue
        resolved[(r["source"], str(r["id"]))] = r

    out: list[ResolvedQuestion] = []
    for q in question_set.get("questions", []):
        key = (q.get("source"), str(q.get("id")))
        r = resolved.get(key)
        if r is None:
            continue
        freeze = q.get("freeze_datetime") or question_set.get("forecast_due_date")
        as_of = datetime.fromisoformat(str(freeze).replace("Z", "+00:00"))
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)
        resolve_dt = datetime.combine(
            date.fromisoformat(r["resolution_date"]), datetime.min.time(), timezone.utc
        )
        uid = _stable_int(f"{key[0]}:{key[1]}")
        out.append(
            ResolvedQuestion(
                post_id=uid,
                question_id=uid,
                url=q.get("url") or "",
                question_type="binary",
                question_text=q.get("question", ""),
                background_info=q.get("background") or "",
                resolution_criteria=_criteria(q),
                fine_print="",
                open_time=as_of.isoformat(),
                close_time=q.get("market_info_close_datetime"),
                resolve_time=resolve_dt.isoformat(),
                resolution="yes" if float(r["resolved_to"]) == 1.0 else "no",
                community_prediction=_float_or_none(q.get("freeze_datetime_value")),
                tournaments=[f"forecastbench:{key[0]}"],
            )
        )
    return out


def fetch_questions(
    n: int,
    as_of_after: date,
    resolved_before: date | None = None,
    fetch: Fetcher | None = None,
    today: date | None = None,
    max_horizon_days: int | None = 180,
) -> list[ResolvedQuestion]:
    """Baja preguntas resueltas de ForecastBench, sin repetir y mezclando fuentes."""
    fetch = fetch or http_json
    until = today or datetime.now(timezone.utc).date()
    by_id: dict[str, ResolvedQuestion] = {}
    for d in list_set_dates(fetch, as_of_after, until):
        qset = fetch(f"{RAW_BASE}/question_sets/{d.isoformat()}-llm.json")
        rset = fetch(f"{RAW_BASE}/resolution_sets/{d.isoformat()}_resolution_set.json")
        if not qset or not rset:
            continue
        for q in questions_from_set(qset, rset):
            if q.open_dt.date() < as_of_after:
                continue
            if resolved_before and q.resolve_dt.date() >= resolved_before:
                continue
            # Preguntas que se resolvieron en pocos meses, como las del torneo.
            if max_horizon_days and (q.resolve_dt - q.open_dt).days > max_horizon_days:
                continue
            key = q.url or str(q.question_id)
            # Si la misma pregunta aparece en varios sets, nos quedamos con la
            # fecha más temprana: es la más difícil.
            if key not in by_id or q.open_dt < by_id[key].open_dt:
                by_id[key] = q
    logger.info(f"ForecastBench: {len(by_id)} preguntas resueltas disponibles")
    return _round_robin(by_id.values(), n)


def _round_robin(questions: Iterable[ResolvedQuestion], n: int) -> list[ResolvedQuestion]:
    """Toma n preguntas alternando fuentes, para que no sean todas de Polymarket.

    Dentro de cada fuente el orden es por id (un número sacado del nombre de la
    pregunta): parece al azar, mezcla fechas y temas, pero siempre da lo mismo.
    """
    groups: dict[str, list[ResolvedQuestion]] = {}
    for q in sorted(questions, key=lambda q: q.question_id):
        groups.setdefault(q.tournaments[0] if q.tournaments else "", []).append(q)
    out: list[ResolvedQuestion] = []
    while len(out) < n and any(groups.values()):
        for name in sorted(groups):
            if groups[name] and len(out) < n:
                out.append(groups[name].pop(0))
    return sorted(out, key=lambda q: (q.open_time, q.question_id))
