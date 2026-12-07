"""
Tests del banco de pruebas con un LLM falso y Metaculus falso: sin claves ni gasto.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone

import pytest

import backtest
from backtest import ResolvedQuestion
from forecasting_tools import BinaryQuestion, MetaculusClient, MultipleChoiceQuestion
from test_bot_v0 import COST_PER_CALL, FakeLlm, env, published  # noqa: F401 (fixtures)


def rq(n: int, opened: str, resolution: str = "yes", qtype: str = "binary", cp=None):
    return ResolvedQuestion(
        post_id=5000 + n,
        question_id=6000 + n,
        url=f"https://www.metaculus.com/questions/{5000 + n}/",
        question_type=qtype,
        question_text=f"¿Pregunta vieja {n}?" if qtype == "binary" else "¿Qué color gana?",
        background_info="Contexto.",
        resolution_criteria="Criterio.",
        fine_print="",
        open_time=f"{opened}T12:00:00+00:00",
        close_time=f"{opened[:4]}-12-01T00:00:00+00:00",
        resolve_time=f"{opened[:4]}-12-15T00:00:00+00:00",
        resolution=resolution,
        options=["Rojo", "Verde", "Azul"] if qtype == "multiple_choice" else [],
        community_prediction=cp,
    )


def write_dataset(tmp_path, questions) -> str:
    path = tmp_path / "preguntas.json"
    backtest.save_dataset(questions, path, {"test": True})
    return str(path)


def install_llm(monkeypatch, fake: FakeLlm) -> None:
    from forecasting_tools import GeneralLlm

    async def invoke(llm_self, prompt, system_prompt=None):
        return await fake.invoke(llm_self, prompt, system_prompt)

    monkeypatch.setattr(GeneralLlm, "invoke", invoke)


def read_report(tmp_path) -> dict:
    files = list((tmp_path / "bot_output").glob("backtest_*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text())


# ---------------------------------------------------------------- puntajes


def test_brier_y_puntaje_binaria():
    yes = rq(1, "2025-03-01", "yes")
    no = rq(2, "2025-03-01", "no")
    assert backtest.brier(yes, 0.8) == pytest.approx(0.04)
    assert backtest.brier(no, 0.8) == pytest.approx(0.64)
    assert backtest.brier(yes, 0.5) == pytest.approx(0.25)
    assert backtest.baseline_score(yes, 0.5) == pytest.approx(0.0)
    assert backtest.baseline_score(yes, 1.0) == pytest.approx(100.0)
    assert backtest.baseline_score(no, 0.75) == pytest.approx(100 * (1 + math.log2(0.25)))


def test_brier_y_puntaje_opcion_multiple():
    q = rq(3, "2025-03-01", "Verde", qtype="multiple_choice")
    f = {"Rojo": 0.5, "Verde": 0.3, "Azul": 0.2}
    assert backtest.brier(q, f) == pytest.approx(0.25 + 0.49 + 0.04)
    uniform = backtest.uniform_forecast(q)
    assert backtest.baseline_score(q, uniform) == pytest.approx(0.0)


# ---------------------------------------------------------------- fuga


def test_descarta_preguntas_anteriores_al_corte():
    old = rq(1, "2024-06-15")  # antes de 2024-05-31 + 60 días
    new = rq(2, "2025-03-01")
    kept, dropped = backtest.leak_safe([old, new], date(2024, 5, 31), 60)
    assert kept == [new]
    assert dropped[0][0] is old and "antes de" in dropped[0][1]


def test_modelo_sin_corte_conocido_no_corre():
    with pytest.raises(SystemExit):
        backtest.model_cutoff("openrouter/algun/modelo-raro")
    assert backtest.model_cutoff("openrouter/algun/modelo-raro", date(2025, 1, 1)) == date(2025, 1, 1)


def test_el_bot_no_ve_el_resultado():
    q = rq(1, "2025-03-01", "yes", cp=0.9).to_bot_question()
    assert isinstance(q, BinaryQuestion)
    assert q.resolution_string is None
    assert q.actual_resolution_time is None
    assert q.community_prediction_at_access_time is None
    assert q.api_json == {}


# ---------------------------------------------------------------- correr


def test_correr_puntua_y_usa_la_fecha_de_la_pregunta(env, monkeypatch, published):
    fake = FakeLlm([80])
    install_llm(monkeypatch, fake)
    path = write_dataset(env, [
        rq(1, "2024-06-15", "yes"),  # fuga: se descarta
        rq(2, "2025-03-01", "yes", cp=0.7),
        rq(3, "2025-04-10", "no"),
        rq(4, "2025-05-20", "Verde", qtype="multiple_choice"),
    ])
    code = backtest.run(["correr", "--preguntas", path])
    assert code == 0
    assert published == []  # nunca publica

    report = read_report(env)
    rows = {r["url"].rstrip("/").split("/")[-1]: r for r in report["preguntas"]}
    assert set(rows) == {"5002", "5003", "5004"}
    assert report["totales"]["descartadas_por_fuga"] == 1
    assert rows["5002"]["brier"] == pytest.approx(0.04)
    assert rows["5003"]["brier"] == pytest.approx(0.64)
    assert rows["5002"]["brier_community"] == pytest.approx(0.09)
    assert rows["5004"]["brier"] == pytest.approx(0.78)
    assert report["totales"]["costo_total_usd"] > 0
    assert all(r["cost_usd"] > 0 for r in report["preguntas"])

    # El modelo cree que "hoy" es el día en que se abrió cada pregunta.
    forecast_prompts = [c for c in fake.calls if "Today is" in c]
    assert any("Today is 2025-03-01" in c for c in forecast_prompts)
    assert any("Today is 2025-05-20" in c for c in forecast_prompts)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert not any(f"Today is {today}" in c for c in forecast_prompts)
    assert list((env / "bot_output").glob("backtest_*.md"))


def test_correr_respeta_el_tope_de_costo(env, monkeypatch, published):
    monkeypatch.setenv("BOT_MAX_COST_USD", "0.20")
    install_llm(monkeypatch, FakeLlm())
    path = write_dataset(env, [rq(i, f"2025-0{i}-01") for i in range(1, 6)])
    code = backtest.run(["correr", "--preguntas", path])
    report = read_report(env)
    assert code == 1
    assert report["totales"]["errores"] >= 1
    assert report["totales"]["costo_total_usd"] <= 0.20 + 15 * COST_PER_CALL
    assert any("Tope de costo" in r["error"] for r in report["preguntas"])


def test_correr_no_investiga_aunque_haya_asknews(env, monkeypatch, published):
    from forecasting_tools import AskNewsSearcher

    monkeypatch.setenv("ASKNEWS_CLIENT_ID", "x")
    monkeypatch.setenv("ASKNEWS_SECRET", "y")

    async def boom(*a, **k):
        raise AssertionError("no debería buscar noticias en el banco de pruebas")

    monkeypatch.setattr(AskNewsSearcher, "call_preconfigured_version", boom)
    install_llm(monkeypatch, FakeLlm())
    path = write_dataset(env, [rq(1, "2025-03-01")])
    assert backtest.run(["correr", "--preguntas", path]) == 0


def test_max_preguntas(env, monkeypatch, published):
    install_llm(monkeypatch, FakeLlm())
    path = write_dataset(env, [rq(i, f"2025-0{i}-01") for i in range(1, 5)])
    backtest.run(["correr", "--preguntas", path, "--max-preguntas", "2"])
    assert len(read_report(env)["preguntas"]) == 2


# ---------------------------------------------------------------- bajar


def _metaculus_resolved(n: int, resolution: str | None, opened: datetime) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"¿Resuelta {n}?",
        id_of_post=7000 + n,
        id_of_question=8000 + n,
        page_url=f"https://www.metaculus.com/questions/{7000 + n}/",
        resolution_criteria="Criterio.",
        fine_print="",
        background_info="",
        open_time=opened,
        close_time=datetime(2025, 11, 1, tzinfo=timezone.utc),
        actual_resolution_time=datetime(2025, 11, 2, tzinfo=timezone.utc),
        resolution_string=resolution,
        num_forecasters=40,
    )


def test_bajar_guarda_preguntas_y_referencias(env, monkeypatch):
    opened = datetime(2025, 6, 1, tzinfo=timezone.utc)
    mc = MultipleChoiceQuestion(
        question_text="¿Color?",
        id_of_post=7100,
        id_of_question=8100,
        page_url="https://www.metaculus.com/questions/7100/",
        options=["A", "B"],
        open_time=opened,
        actual_resolution_time=datetime(2025, 11, 2, tzinfo=timezone.utc),
        resolution_string="B",
    )
    raw = [
        _metaculus_resolved(1, "yes", opened),
        _metaculus_resolved(2, "no", opened),
        _metaculus_resolved(3, "annulled", opened),  # anulada: no sirve
        mc,
    ]
    seen = {}

    async def fake_get(self, api_filter, num_questions=None, **k):
        seen["filter"] = api_filter
        return raw

    monkeypatch.setattr(MetaculusClient, "get_questions_matching_filter", fake_get)
    out = env / "data" / "preguntas.json"
    assert backtest.run(["bajar", "--fuente", "metaculus", "--n", "10", "--salida", str(out)]) == 0

    assert seen["filter"].allowed_statuses == ["resolved"]
    assert seen["filter"].open_time_gt.date() == date(2024, 7, 30)  # corte + 60 días
    saved = backtest.load_dataset(out)
    assert [q.resolution for q in saved] == ["yes", "no", "B"]
    report = read_report(env)
    assert report["corrio_el_bot"] is False
    assert report["totales"]["brier_50"] == pytest.approx((0.25 + 0.25 + 0.5) / 3)


def test_bajar_sin_token_falla(env, monkeypatch):
    monkeypatch.delenv("METACULUS_TOKEN")
    with pytest.raises(SystemExit):
        backtest.run(["bajar", "--fuente", "metaculus"])


def test_bajar_pide_el_detalle_si_la_lista_no_trae_el_resultado(env, monkeypatch):
    opened = datetime(2025, 6, 1, tzinfo=timezone.utc)
    sin_resultado = _metaculus_resolved(1, None, opened)
    con_resultado = _metaculus_resolved(1, "no", opened)

    async def fake_get(self, api_filter, num_questions=None, **k):
        return [sin_resultado]

    pedidas = []

    def fake_detail(self, post_id, *a, **k):
        pedidas.append(post_id)
        return con_resultado

    monkeypatch.setattr(MetaculusClient, "get_questions_matching_filter", fake_get)
    monkeypatch.setattr(MetaculusClient, "get_question_by_post_id", fake_detail)
    out = env / "preguntas.json"
    assert backtest.run(["bajar", "--fuente", "metaculus", "--n", "5", "--salida", str(out)]) == 0
    assert pedidas == [7001]
    assert [q.resolution for q in backtest.load_dataset(out)] == ["no"]
