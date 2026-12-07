"""Tests de la fuente ForecastBench con datos falsos: no baja nada de internet."""
from __future__ import annotations

import json
from datetime import date

import backtest
import fuente_forecastbench as fb
from test_bot_v0 import env  # noqa: F401 (fixture)


def _q(source, qid, question, value, url=None, criteria="N/A"):
    return {
        "id": qid,
        "source": source,
        "question": question,
        "resolution_criteria": f"Resolves to the outcome of {url}.",
        "background": "Contexto.",
        "market_info_resolution_criteria": criteria,
        "market_info_close_datetime": "2026-12-31T00:00:00+00:00",
        "url": url or f"https://{source}.example/{qid}",
        "freeze_datetime": "2026-03-01T00:00:00+00:00",
        "freeze_datetime_value": value,
    }


def _r(source, qid, resolved_to, resolved=True, when="2026-04-15"):
    return {"id": qid, "source": source, "resolution_date": when,
            "resolved_to": resolved_to, "resolved": resolved}


QSET = {
    "forecast_due_date": "2026-03-15",
    "questions": [
        _q("metaculus", "111", "¿Pasa A?", "0.8", criteria="Sí si pasa A."),
        _q("polymarket", "0xabc", "¿Pasa B?", 0.1),
        _q("manifold", "m1", "¿Pasa C?", "0.5"),  # sin resolver todavía
        _q("fred", "SERIE", "¿Sube la serie?", "1.2"),  # serie de datos: no la usamos
        _q("infer", "9", "¿Pasa D?", "0.3"),  # se resuelve en un año: muy larga
    ],
}
RSET = {
    "forecast_due_date": "2026-03-15",
    "resolutions": [
        _r("metaculus", "111", 1.0),
        _r("polymarket", "0xabc", 0.0),
        _r("manifold", "m1", 0.42, resolved=False),
        _r("fred", "SERIE", 1.0),
        _r("infer", "9", 1.0, when="2027-03-01"),
    ],
}


def fake_fetch(url):
    if url == fb.LIST_URL:
        return [{"name": "2026-03-15_resolution_set.json"}, {"name": "README.md"}]
    if url.endswith("2026-03-15-llm.json"):
        return QSET
    if url.endswith("2026-03-15_resolution_set.json"):
        return RSET
    return None


def test_solo_preguntas_de_mercado_ya_resueltas():
    qs = fb.questions_from_set(QSET, RSET)
    assert sorted(q.question_text for q in qs) == ["¿Pasa A?", "¿Pasa B?", "¿Pasa D?"]
    a = next(q for q in qs if q.question_text == "¿Pasa A?")
    assert a.resolution == "yes"
    assert a.community_prediction == 0.8
    assert a.resolution_criteria == "Sí si pasa A."  # el criterio real, no el puntero
    assert a.open_time.startswith("2026-03-01")  # fecha de congelamiento
    b = next(q for q in qs if q.question_text == "¿Pasa B?")
    assert b.resolution == "no"
    assert b.resolution_criteria.startswith("Resolves to the outcome")


def test_fetch_filtra_por_fecha_y_horizonte():
    qs = fb.fetch_questions(10, date(2025, 1, 1), fetch=fake_fetch, today=date(2026, 12, 7))
    assert sorted(q.question_text for q in qs) == ["¿Pasa A?", "¿Pasa B?"]
    # Si la fecha mínima es posterior al congelamiento, no queda nada.
    assert fb.fetch_questions(10, date(2026, 3, 2), fetch=fake_fetch, today=date(2026, 12, 7)) == []
    # Sin límite de horizonte entra la de INFER.
    assert len(fb.fetch_questions(10, date(2025, 1, 1), fetch=fake_fetch,
                                  today=date(2026, 12, 7), max_horizon_days=None)) == 3


def test_fechas_cada_14_dias_si_no_se_puede_listar():
    def no_list(url):
        raise RuntimeError("403")

    dates = fb.list_set_dates(no_list, date(2026, 1, 1), date(2026, 2, 1))
    assert dates == [date(2026, 1, 4), date(2026, 1, 18), date(2026, 2, 1)]


def test_alterna_fuentes():
    qs = [backtest.ResolvedQuestion.from_dict({
        "post_id": i, "question_id": i, "url": f"u{i}", "question_type": "binary",
        "question_text": "", "background_info": "", "resolution_criteria": "",
        "fine_print": "", "open_time": "2026-03-01T00:00:00+00:00", "close_time": None,
        "resolve_time": "2026-04-01T00:00:00+00:00", "resolution": "no",
        "tournaments": ["forecastbench:polymarket" if i < 8 else "forecastbench:metaculus"],
    }) for i in range(10)]
    picked = fb._round_robin(qs, 4)
    assert sum(q.tournaments[0].endswith("metaculus") for q in picked) == 2


def test_bajar_usa_forecastbench_por_defecto_y_sin_token(env, monkeypatch):
    monkeypatch.delenv("METACULUS_TOKEN")
    monkeypatch.setattr(fb, "http_json", fake_fetch)
    out = env / "preguntas.json"
    assert backtest.run(["bajar", "--n", "5", "--salida", str(out)]) == 0
    saved = backtest.load_dataset(out)
    assert len(saved) == 2
    report = json.loads(next((env / "bot_output").glob("backtest_*.json")).read_text())
    assert report["totales"]["con_comunidad"] == 2
