"""
Banco de pruebas (backtest): correr el bot sobre preguntas de Metaculus que ya
se resolvieron y medir qué tan bien le fue (puntaje) y cuánto costó.

Dos pasos:

    # 1) Bajar preguntas resueltas (gratis, sin claves; de ForecastBench).
    uv run python backtest.py bajar --n 30

    # 2) Correr el bot sobre ellas (necesita OPENROUTER_API_KEY, gasta centavos).
    uv run python backtest.py correr --preguntas backtest_data/preguntas.json

El paso 1 ya calcula el puntaje de dos referencias que no gastan nada:
"siempre 50%" y la comunidad o el mercado en esa fecha. El bot tiene que
ganarles para que valga la pena.

Cómo se evita la fuga de información (que el bot "sepa" el resultado):
- Solo se usan preguntas cuya fecha de pronóstico (apertura en Metaculus,
  congelamiento en ForecastBench) es posterior a la fecha de corte del modelo
  (lo último que el modelo leyó) más un margen. Si el modelo no tiene
  fecha de corte conocida, hay que pasarla con --corte o no corre.
- El bot ve la pregunta sin resultado ni predicción de la comunidad, y con
  "Today is" igual a esa fecha de pronóstico.
- No se usa investigación con noticias: el buscador actual (AskNews) no se
  puede limitar a noticias anteriores a la fecha de la pregunta. Cuando
  agreguemos investigación, tiene que respetar esa fecha.
- Nunca publica nada en Metaculus.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import bot_v0

logger = logging.getLogger(__name__)

# Fecha de corte de conocimiento de cada modelo (lo último que vio al entrenarse).
# Fuente gpt-5-mini / gpt-5-nano: https://developers.openai.com/api/docs/models/gpt-5-mini
# ("May 31, 2024 knowledge cutoff", revisado 2026-12-07).
KNOWN_CUTOFFS: dict[str, date] = {
    "openrouter/openai/gpt-5-mini": date(2024, 5, 31),
    "openrouter/openai/gpt-5-nano": date(2024, 5, 31),
}

# Margen de seguridad después del corte: algunos modelos ven un poco de datos
# posteriores a la fecha oficial.
DEFAULT_MARGIN_DAYS = 60

SUPPORTED_TYPES = ("binary", "multiple_choice")
DEFAULT_DATASET = Path("backtest_data") / "preguntas.json"


# ----------------------------------------------------------------------------
# Datos de una pregunta resuelta
# ----------------------------------------------------------------------------


@dataclass
class ResolvedQuestion:
    """Una pregunta resuelta, guardada en JSON para poder repetir la prueba."""

    post_id: int
    question_id: int
    url: str
    question_type: str  # "binary" o "multiple_choice"
    question_text: str
    background_info: str
    resolution_criteria: str
    fine_print: str
    open_time: str  # ISO, UTC
    close_time: str | None
    resolve_time: str  # cuándo se resolvió de verdad
    resolution: str  # "yes"/"no" o el nombre de la opción ganadora
    options: list[str] = field(default_factory=list)
    # Predicción de la comunidad poco después de abrir (solo como referencia;
    # el bot nunca la ve). Binarias: probabilidad de "Sí". None si no hay.
    community_prediction: float | None = None
    num_forecasters: int | None = None
    tournaments: list[str] = field(default_factory=list)

    @property
    def open_dt(self) -> datetime:
        return _parse_dt(self.open_time)

    @property
    def resolve_dt(self) -> datetime:
        return _parse_dt(self.resolve_time)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ResolvedQuestion":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_bot_question(self):
        """La pregunta como la veía el bot el día que se abrió: sin resultado."""
        from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion

        common = dict(
            question_text=self.question_text,
            id_of_post=self.post_id,
            id_of_question=self.question_id,
            page_url=self.url,
            background_info=self.background_info,
            resolution_criteria=self.resolution_criteria,
            fine_print=self.fine_print,
            open_time=self.open_dt,
            close_time=_parse_dt(self.close_time) if self.close_time else None,
            date_accessed=self.open_dt,
            already_forecasted=False,
            # Nada de lo que pasó después de abrir:
            resolution_string=None,
            actual_resolution_time=None,
            api_json={},
        )
        if self.question_type == "binary":
            return BinaryQuestion(community_prediction_at_access_time=None, **common)
        if self.question_type == "multiple_choice":
            return MultipleChoiceQuestion(options=list(self.options), **common)
        raise ValueError(f"Tipo de pregunta no soportado: {self.question_type}")


def _parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def from_metaculus_question(q: Any) -> ResolvedQuestion | None:
    """Convierte una pregunta de forecasting-tools. None si no sirve (anulada, etc.)."""
    from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion

    if q.open_time is None or q.actual_resolution_time is None:
        return None
    res = (q.resolution_string or "").strip()
    if isinstance(q, BinaryQuestion):
        qtype, options = "binary", []
        if res not in ("yes", "no"):
            return None  # anulada o ambigua
        cp = _community_prediction_near_open(q)
    elif isinstance(q, MultipleChoiceQuestion):
        qtype, options = "multiple_choice", list(q.options)
        if res not in options:
            return None
        cp = None
    else:
        return None
    return ResolvedQuestion(
        post_id=q.id_of_post,
        question_id=q.id_of_question,
        url=q.page_url,
        question_type=qtype,
        question_text=q.question_text,
        background_info=q.background_info or "",
        resolution_criteria=q.resolution_criteria or "",
        fine_print=q.fine_print or "",
        open_time=_iso(q.open_time),
        close_time=_iso(q.close_time),
        resolve_time=_iso(q.actual_resolution_time),
        resolution=res,
        options=options,
        community_prediction=cp,
        num_forecasters=q.num_forecasters,
        tournaments=[str(t) for t in (q.tournament_slugs or [])],
    )


def _community_prediction_near_open(q: Any) -> float | None:
    """Comunidad 2 días después de abrir (primero suele estar oculta)."""
    try:
        return q.get_cp_at_time(q.open_time + timedelta(days=2))
    except Exception:
        return None


def save_dataset(questions: Sequence[ResolvedQuestion], path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta, "questions": [asdict(q) for q in questions]}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def load_dataset(path: Path) -> list[ResolvedQuestion]:
    data = json.loads(Path(path).read_text())
    items = data["questions"] if isinstance(data, dict) else data
    return [ResolvedQuestion.from_dict(d) for d in items]


# ----------------------------------------------------------------------------
# Fuga de información
# ----------------------------------------------------------------------------


def model_cutoff(model: str, override: date | None = None) -> date:
    if override is not None:
        return override
    if model in KNOWN_CUTOFFS:
        return KNOWN_CUTOFFS[model]
    raise SystemExit(
        f"❌  No sé la fecha de corte de {model}. Agregala en KNOWN_CUTOFFS "
        "(backtest.py) o pasala con --corte AAAA-MM-DD. Sin eso la prueba no es confiable."
    )


def leak_safe(
    questions: Sequence[ResolvedQuestion], cutoff: date, margin_days: int
) -> tuple[list[ResolvedQuestion], list[tuple[ResolvedQuestion, str]]]:
    """Separa las preguntas usables de las que tienen riesgo de fuga (con el motivo)."""
    earliest = datetime.combine(cutoff + timedelta(days=margin_days), datetime.min.time(), timezone.utc)
    kept, dropped = [], []
    for q in questions:
        if q.question_type not in SUPPORTED_TYPES:
            dropped.append((q, f"tipo {q.question_type} todavía no soportado"))
        elif q.open_dt < earliest:
            dropped.append((q, f"se abrió antes de {earliest.date()} (corte del modelo + margen)"))
        elif q.resolve_dt <= q.open_dt:
            dropped.append((q, "se resolvió antes de abrirse"))
        else:
            kept.append(q)
    return kept, dropped


# ----------------------------------------------------------------------------
# Puntajes
# ----------------------------------------------------------------------------


def probability_of_outcome(q: ResolvedQuestion, forecast: float | dict[str, float]) -> float:
    if q.question_type == "binary":
        assert isinstance(forecast, float)
        return forecast if q.resolution == "yes" else 1 - forecast
    assert isinstance(forecast, dict)
    return float(forecast.get(q.resolution, 0.0))


def brier(q: ResolvedQuestion, forecast: float | dict[str, float]) -> float:
    """0 es perfecto. Binarias: 0,25 = decir siempre 50%. Más bajo es mejor."""
    if q.question_type == "binary":
        outcome = 1.0 if q.resolution == "yes" else 0.0
        return (float(forecast) - outcome) ** 2
    assert isinstance(forecast, dict)
    return sum(
        (float(forecast.get(opt, 0.0)) - (1.0 if opt == q.resolution else 0.0)) ** 2
        for opt in q.options
    )


def baseline_score(q: ResolvedQuestion, forecast: float | dict[str, float]) -> float:
    """Puntaje logarítmico al estilo Metaculus: 0 = adivinar al azar, más alto es mejor.

    Binarias: 100 · (1 + log2 p). Opción múltiple con N opciones: 100 · (1 + log_N p).
    """
    p = max(probability_of_outcome(q, forecast), 1e-4)
    n = 2 if q.question_type == "binary" else max(len(q.options), 2)
    return 100 * (1 + math.log(p) / math.log(n))


def uniform_forecast(q: ResolvedQuestion) -> float | dict[str, float]:
    if q.question_type == "binary":
        return 0.5
    return {opt: 1 / len(q.options) for opt in q.options}


# ----------------------------------------------------------------------------
# Informe
# ----------------------------------------------------------------------------


@dataclass
class Row:
    url: str
    question_type: str
    as_of: str
    resolution: str
    status: str = "ok"  # "ok" o "error"
    forecast: str = ""
    brier: float | None = None
    score: float | None = None
    brier_50: float | None = None
    score_50: float | None = None
    community: float | None = None
    brier_community: float | None = None
    cost_usd: float = 0.0
    error: str = ""


def _mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _fmt(v: float | None, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


@dataclass
class BacktestReport:
    run_id: str
    model: str
    cutoff: str
    margin_days: int
    dataset: str
    rows: list[Row] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    total_cost_usd: float = 0.0
    max_cost_usd: float | None = None
    bot_ran: bool = True

    def totals(self) -> dict[str, Any]:
        ok = [r for r in self.rows if r.status == "ok"]
        with_cp = [r for r in ok if r.brier_community is not None]
        return {
            "preguntas": len(self.rows),
            "ok": len(ok),
            "errores": len(self.rows) - len(ok),
            "descartadas_por_fuga": len(self.dropped),
            "brier_bot": _mean([r.brier for r in ok]),
            "brier_50": _mean([r.brier_50 for r in ok]),
            "puntaje_bot": _mean([r.score for r in ok]),
            "puntaje_50": _mean([r.score_50 for r in ok]),
            "con_comunidad": len(with_cp),
            "brier_bot_mismas_que_comunidad": _mean([r.brier for r in with_cp]),
            "brier_comunidad": _mean([r.brier_community for r in with_cp]),
            "costo_total_usd": round(self.total_cost_usd, 5),
            "costo_por_pregunta_usd": (
                round(self.total_cost_usd / len(self.rows), 5) if self.rows else None
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "modelo": self.model,
            "corte_modelo": self.cutoff,
            "margen_dias": self.margin_days,
            "dataset": self.dataset,
            "corrio_el_bot": self.bot_ran,
            "tope_usd": self.max_cost_usd,
            "totales": self.totals(),
            "preguntas": [asdict(r) for r in self.rows],
            "descartadas": self.dropped,
        }

    def to_markdown(self) -> str:
        t = self.totals()
        who = "Bot" if self.bot_ran else "Bot (no corrió: solo referencias)"
        lines = [
            f"## Banco de pruebas {self.run_id}",
            "",
            f"- Modelo: `{self.model}` · corte {self.cutoff} + {self.margin_days} días de margen",
            f"- Preguntas: {t['ok']} puntuadas, {t['errores']} con error, "
            f"{t['descartadas_por_fuga']} descartadas por riesgo de fuga",
            f"- Costo: US${self.total_cost_usd:.4f}"
            + (f" (US${t['costo_por_pregunta_usd']:.4f} por pregunta)" if self.rows else "")
            + (f", tope US${self.max_cost_usd:.2f}" if self.max_cost_usd is not None else ""),
            "",
            "| | Brier (más bajo mejor) | Puntaje log (más alto mejor) |",
            "|---|---|---|",
        ]
        if self.bot_ran:
            lines.append(f"| {who} | {_fmt(t['brier_bot'])} | {_fmt(t['puntaje_bot'], 1)} |")
        lines.append(f"| Siempre 50% / al azar | {_fmt(t['brier_50'])} | {_fmt(t['puntaje_50'], 1)} |")
        if t["con_comunidad"]:
            lines += [
                "",
                f"En las {t['con_comunidad']} binarias con predicción de la comunidad o precio de mercado "
                f"en esa fecha: Brier comunidad/mercado {_fmt(t['brier_comunidad'])}"
                + (f" vs bot {_fmt(t['brier_bot_mismas_que_comunidad'])}" if self.bot_ran else "")
                + ".",
            ]
        if self.rows:
            lines += [
                "",
                "| Pregunta | Fecha | Resultado | Bot | Comunidad/mercado | Brier bot | Costo US$ |",
                "|---|---|---|---|---|---|---|",
            ]
            for r in self.rows:
                bot = r.forecast if r.status == "ok" else "error: " + r.error[:100]
                bot = bot.replace("|", "/").replace("\n", " ")
                lines.append(
                    f"| {r.url} | {r.as_of} | {r.resolution} | {bot} | "
                    f"{_fmt(r.community, 2)} | {_fmt(r.brier)} | {r.cost_usd:.4f} |"
                )
        return "\n".join(lines) + "\n"

    def write(self) -> tuple[Path, Path]:
        out = bot_v0.OUTPUT_DIR
        out.mkdir(exist_ok=True)
        json_path = out / f"backtest_{self.run_id}.json"
        md_path = out / f"backtest_{self.run_id}.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))
        md_path.write_text(self.to_markdown())
        step_summary = os.getenv("GITHUB_STEP_SUMMARY")
        if step_summary:
            with open(step_summary, "a", encoding="utf-8") as f:
                f.write(self.to_markdown())
        return json_path, md_path


def reference_row(q: ResolvedQuestion) -> Row:
    """Fila con las referencias gratis (50% y comunidad), sin el bot."""
    u = uniform_forecast(q)
    row = Row(
        url=q.url,
        question_type=q.question_type,
        as_of=q.open_dt.date().isoformat(),
        resolution=q.resolution,
        brier_50=brier(q, u),
        score_50=baseline_score(q, u),
        community=q.community_prediction,
    )
    if q.question_type == "binary" and q.community_prediction is not None:
        row.brier_community = brier(q, float(q.community_prediction))
    return row


def forecast_as_python(q: ResolvedQuestion, prediction: Any) -> float | dict[str, float]:
    if q.question_type == "binary":
        return float(prediction)
    return {o.option_name: float(o.probability) for o in prediction.predicted_options}


def _readable(q: ResolvedQuestion, f: float | dict[str, float]) -> str:
    if isinstance(f, float):
        return f"{f:.0%}"
    return ", ".join(f"{k}: {v:.0%}" for k, v in f.items())


# ----------------------------------------------------------------------------
# Comandos
# ----------------------------------------------------------------------------


def fetch_questions(
    n: int,
    opened_after: date,
    resolved_before: date | None,
    tournament: str | None,
    min_forecasters: int,
) -> list[ResolvedQuestion]:
    from forecasting_tools import ApiFilter, MetaculusClient

    api_filter = ApiFilter(
        allowed_statuses=["resolved"],
        allowed_types=list(SUPPORTED_TYPES),
        open_time_gt=datetime.combine(opened_after, datetime.min.time(), timezone.utc),
        num_forecasters_gte=min_forecasters or None,
        allowed_tournaments=[tournament] if tournament else None,
        group_question_mode="exclude",
        order_by="-open_time",
    )
    raw = asyncio.run(
        MetaculusClient().get_questions_matching_filter(
            api_filter, num_questions=n * 2, error_if_question_target_missed=False
        )
    )
    client = MetaculusClient()
    out: list[ResolvedQuestion] = []
    hidden = 0
    for q in raw:
        if len(out) >= n:
            break
        if not q.resolution_string and hidden < 3 + len(out):
            # La lista de la API a veces no trae el resultado: lo pedimos a la
            # página de la pregunta (también trae el historial de la comunidad).
            try:
                q = client.get_question_by_post_id(q.id_of_post)
            except Exception as e:
                logger.warning(f"No pude bajar el detalle de {q.page_url}: {e}")
        rq = from_metaculus_question(q)
        if rq is None:
            qj = q.api_json.get("question", {}) if isinstance(q.api_json, dict) else {}
            if not q.resolution_string:
                hidden += 1
            logger.info(
                f"Descarto {q.page_url}: tipo={type(q).__name__} estado={q.state} "
                f"resolución={q.resolution_string!r} abre={q.open_time} "
                f"resuelta={q.actual_resolution_time} "
                f"claves_api={sorted(k for k in qj if 'resol' in k or 'time' in k)}"
            )
            continue
        if resolved_before and rq.resolve_dt.date() >= resolved_before:
            continue
        out.append(rq)
    if hidden and not out:
        logger.error(
            f"Metaculus no muestra el resultado de {hidden} preguntas resueltas. "
            "Desde marzo de 2026 una cuenta común solo ve resultados de preguntas que "
            "ella misma pronosticó; para el banco de pruebas hay que pedirle a "
            "Metaculus más acceso a la API (ver LEEME.md)."
        )
    out.sort(key=lambda q: q.question_id)
    return out[:n]


def cmd_bajar(args: argparse.Namespace) -> int:
    from bot_helpers import _is_real_env

    bot_v0.setup_logging(f"bajar_{bot_v0.new_run_id()}")
    config = bot_v0.V0Config.from_env()
    cutoff = model_cutoff(config.model, args.corte)
    opened_after = args.desde or cutoff + timedelta(days=args.margen_dias)
    if args.fuente == "metaculus":
        if not _is_real_env("METACULUS_TOKEN"):
            raise SystemExit("❌  Falta METACULUS_TOKEN para bajar preguntas de Metaculus.")
        questions = fetch_questions(
            args.n, opened_after, args.hasta, args.torneo, args.min_pronosticadores
        )
    else:
        import fuente_forecastbench

        questions = fuente_forecastbench.fetch_questions(
            args.n, opened_after, args.hasta, max_horizon_days=args.max_dias or None
        )
    meta = {
        "fuente": args.fuente,
        "bajado": datetime.now(timezone.utc).isoformat(),
        "abiertas_despues_de": opened_after.isoformat(),
        "resueltas_antes_de": args.hasta.isoformat() if args.hasta else None,
        "torneo": args.torneo,
        "min_pronosticadores": args.min_pronosticadores,
        "max_dias": args.max_dias,
    }
    save_dataset(questions, args.salida, meta)
    logger.info(f"Guardé {len(questions)} preguntas en {args.salida}")

    # Informe con las referencias gratis para ver que todo anda.
    report = BacktestReport(
        run_id=bot_v0.new_run_id(),
        model=config.model,
        cutoff=cutoff.isoformat(),
        margin_days=args.margen_dias,
        dataset=str(args.salida),
        bot_ran=False,
    )
    kept, dropped = leak_safe(questions, cutoff, args.margen_dias)
    report.rows = [reference_row(q) for q in kept]
    report.dropped = [{"url": q.url, "motivo": why} for q, why in dropped]
    report.write()
    print(report.to_markdown())
    return 0 if questions else 1


async def _forecast_all(bot, questions: list[ResolvedQuestion]) -> list[Any]:
    bot_questions = [q.to_bot_question() for q in questions]
    bot.as_of_dates = {q.question_id: q.open_dt.date() for q in questions}
    return await bot.forecast_questions(bot_questions, return_exceptions=True)


def cmd_correr(args: argparse.Namespace) -> int:
    import main
    from bot_helpers import check_environment
    from forecasting_tools import ForecastReport
    from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
        MonetaryCostManager,
    )

    run_id = bot_v0.new_run_id()
    bot_v0.setup_logging(f"backtest_{run_id}")
    config = bot_v0.V0Config.from_env()
    if config.use_asknews:
        logger.warning(
            "Banco de pruebas SIN investigación: AskNews no se puede limitar a "
            "noticias anteriores a la fecha de cada pregunta (habría fuga)."
        )
    config.use_asknews = False
    check_environment(strict=True)
    cutoff = model_cutoff(config.model, args.corte)
    bot_v0.register_model_prices([config.model, config.parser_model])

    if not Path(args.preguntas).exists():
        raise SystemExit(
            f"❌  No encuentro {args.preguntas}. Primero bajá preguntas: "
            "uv run python backtest.py bajar"
        )
    questions = load_dataset(args.preguntas)
    kept, dropped = leak_safe(questions, cutoff, args.margen_dias)
    for q, why in dropped:
        logger.info(f"Descarto {q.url}: {why}")
    if args.max_preguntas:
        kept = kept[: args.max_preguntas]
    logger.info(
        f"Banco de pruebas: {len(kept)} preguntas, modelo {config.model}, "
        f"corte {cutoff} + {args.margen_dias} días, tope US${config.max_cost_usd}"
    )

    bot = main.build_bot(
        config, publish=False, reports_folder=str(bot_v0.OUTPUT_DIR / "backtest_reports")
    )
    bot.skip_previously_forecasted_questions = False
    bot.max_questions = None

    with MonetaryCostManager(config.max_cost_usd) as run_cost:
        results = asyncio.run(_forecast_all(bot, kept))
        total_cost = run_cost.current_usage

    report = BacktestReport(
        run_id=run_id,
        model=config.model,
        cutoff=cutoff.isoformat(),
        margin_days=args.margen_dias,
        dataset=str(args.preguntas),
        total_cost_usd=total_cost,
        max_cost_usd=config.max_cost_usd,
        dropped=[{"url": q.url, "motivo": why} for q, why in dropped],
    )
    for q, result in zip(kept, results):
        row = reference_row(q)
        if isinstance(result, ForecastReport):
            f = forecast_as_python(q, result.prediction)
            row.forecast = _readable(q, f)
            row.brier = brier(q, f)
            row.score = baseline_score(q, f)
            row.cost_usd = float(result.price_estimate or 0)
        else:
            row.status = "error"
            msg = f"{type(result).__name__}: {result}"
            if "HardLimitExceededError" in msg:
                msg = "Tope de costo alcanzado. " + msg
            row.error = msg[:500]
        report.rows.append(row)

    json_path, _ = report.write()
    print(report.to_markdown())
    logger.info(f"Informe guardado en {json_path}")
    return 1 if any(r.status == "error" for r in report.rows) else 0


def _date(value: str) -> date:
    return date.fromisoformat(value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Banco de pruebas con preguntas resueltas")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--corte", type=_date, default=None,
                        help="Fecha de corte del modelo (AAAA-MM-DD) si no está en KNOWN_CUTOFFS.")
        sp.add_argument("--margen-dias", type=int, default=DEFAULT_MARGIN_DAYS,
                        help="Días de margen después del corte del modelo.")

    b = sub.add_parser("bajar", help="Bajar preguntas resueltas (gratis).")
    b.add_argument("--n", type=int, default=30, help="Cuántas preguntas bajar.")
    b.add_argument("--fuente", choices=["forecastbench", "metaculus"], default="forecastbench",
                   help="De dónde bajar preguntas resueltas. Metaculus oculta los resultados "
                        "a cuentas comunes desde 2026; ForecastBench es pública y gratis.")
    b.add_argument("--desde", type=_date, default=None,
                   help="Solo preguntas abiertas después de esta fecha (por defecto: corte + margen).")
    b.add_argument("--hasta", type=_date, default=None,
                   help="Solo preguntas resueltas antes de esta fecha (para repetir la misma prueba).")
    b.add_argument("--max-dias", type=int, default=180,
                   help="ForecastBench: solo preguntas que se resolvieron hasta N días después "
                        "de la fecha del pronóstico (0 = sin límite).")
    b.add_argument("--torneo", default=None, help="Slug o id de un torneo (opcional).")
    b.add_argument("--min-pronosticadores", type=int, default=10)
    b.add_argument("--salida", type=Path, default=DEFAULT_DATASET)
    common(b)
    b.set_defaults(func=cmd_bajar)

    c = sub.add_parser("correr", help="Correr el bot sobre preguntas bajadas (gasta).")
    c.add_argument("--preguntas", type=Path, default=DEFAULT_DATASET)
    c.add_argument("--max-preguntas", type=int, default=None)
    common(c)
    c.set_defaults(func=cmd_correr)
    return p


def run(argv: list[str] | None = None) -> int:
    from bot_helpers import silence_noisy_dependencies

    silence_noisy_dependencies()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(run())
