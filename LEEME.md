# Bot v0: cómo funciona y cómo usarlo

Este repositorio es un fork de la plantilla oficial de Metaculus
(`Metaculus/metac-bot-template`). La v0 agrega, sin cambiar la forma de pronosticar:

- **Modo ensayo por defecto**: el bot no publica nada en Metaculus salvo que se
  le pase `--publish`.
- **Tope de costo por corrida**: si se gasta más de `BOT_MAX_COST_USD` (US$1 por
  defecto), las preguntas que faltan fallan con "Tope de costo alcanzado" y no se publican.
- **Límite de preguntas por corrida** (`--max-questions` o `BOT_MAX_QUESTIONS`).
- **Errores por pregunta**: si una pregunta falla, las otras siguen. La corrida
  termina en rojo para que se note, pero lo que salió bien queda publicado/guardado.
- **Logs y resumen**: cada corrida deja `bot_output/` con el log completo, un
  resumen en JSON y en Markdown (una fila por pregunta: pronóstico, costo, error)
  y los reportes. En GitHub Actions se baja como artifact `bot-output-<id>` y el
  resumen aparece en la página de la corrida.
- **Tests con LLM falso** (`tests/`): prueban todo lo anterior sin claves ni gasto.

## Qué hace con cada pregunta (v0)

1. Lee la pregunta y sus criterios de resolución.
2. Investiga con AskNews si están `ASKNEWS_CLIENT_ID` y `ASKNEWS_SECRET`; si no,
   pronostica sin investigación (no usa el buscador caro de la plantilla).
3. Pide 5 pronósticos a un solo modelo (por defecto `openai/gpt-5-mini` vía OpenRouter).
4. Junta los 5 con la mediana y limita las binarias entre 1% y 99%.
5. Publica la probabilidad y el razonamiento como comentario privado (solo con `--publish`).

## Workflows de GitHub Actions

| Workflow | Cuándo corre | Publica |
|---|---|---|
| **Tests** | En cada push. Sin claves, gratis. | No |
| **Test Bot** | Solo a mano. Pide "publicar" (por defecto no) y máximo de preguntas (3). | Solo si marcás publicar |
| **Forecast on new AI tournament questions** | Cada 20 min, **solo si la variable `BOT_ENABLED` = `true`** | Sí |
| **Forecast on Metaculus Cup** | Cada 2 días, **solo si `CUP_ENABLED` = `true`** | Sí |
| **Review recent forecasts** | Lunes, solo si `REVIEW_BOT_ENABLED` = `true` | No |

Para prender o apagar el bot del torneo: `Settings → Secrets and variables →
Actions → Variables` y crear/editar `BOT_ENABLED`.

## Secretos (los carga Juanpi, nunca van al código)

`Settings → Secrets and variables → Actions → Secrets`:

- `METACULUS_TOKEN` (obligatorio)
- `OPENROUTER_API_KEY` (obligatorio)
- `ASKNEWS_CLIENT_ID` y `ASKNEWS_SECRET` (opcionales, para investigar)

## Ajustes opcionales (Variables, no secretos)

- `BOT_MODEL`: modelo de OpenRouter, p. ej. `openrouter/openai/gpt-5-mini`.
- `BOT_PARSER_MODEL`: modelo que convierte el texto en número (por defecto, el mismo).
- `BOT_MAX_COST_USD`: tope de gasto por corrida (por defecto `1`).

Si cambiás de modelo, agregá su precio en `KNOWN_PRICES_PER_MILLION` (`bot_v0.py`)
o el tope de costo no lo va a poder medir (el resumen avisa si el costo dio 0).

## Correr en tu computadora

```bash
uv sync
uv run pytest -q                                   # tests, sin claves
uv run python main.py --mode test_questions --max-questions 2   # ensayo real (gasta centavos)
```

## A tener en cuenta

- El tope se revisa antes de cada llamada; preguntas que ya estaban en curso
  pueden pasarse unos centavos.
- Los IDs de los torneos vienen de `forecasting-tools`. Cuando arranque la
  temporada 2027 hay que actualizar ese paquete (y las URLs en `main.py`).

## Banco de pruebas (preguntas ya resueltas)

Sirve para medir si un cambio mejora el bot **antes** de usarlo en el torneo:
corre el bot sobre preguntas de Metaculus que ya se resolvieron y calcula el
puntaje y el costo. Nunca publica nada.

**En GitHub:** `Actions → Banco de pruebas (preguntas resueltas) → Run workflow`.

- Sin marcar "Correr el bot": solo baja las preguntas (gratis, sin claves) y
  muestra el puntaje de dos referencias: "siempre 50%" y la comunidad o el
  mercado en esa fecha. Sirve para comprobar que todo anda.
- Marcando "Correr el bot": además las pronostica (gasta créditos de OpenRouter,
  con el tope que pongas; por defecto US$0,50).
- El resultado aparece en la página de la corrida y se baja como artifact
  `backtest-<id>` (incluye las preguntas usadas, para repetir la misma prueba).

**Cómo leer el resultado:**

- **Brier**: error al cuadrado, de 0 a 1. Más bajo es mejor. Decir siempre 50%
  da 0,25 en las binarias: el bot tiene que dar bastante menos.
- **Puntaje log** (como el de Metaculus): 0 = adivinar al azar, 100 = acertar con
  total seguridad. Más alto es mejor; puede ser muy negativo si el bot se equivoca
  con mucha seguridad.
- Con 20 o 30 preguntas el resultado tiene mucho ruido: diferencias chicas entre
  dos versiones no significan nada.

**Cómo evita la trampa (fuga de información):**

- Solo usa preguntas cuya fecha de pronóstico es posterior a la fecha de corte
  del modelo (lo último que leyó al entrenarse) más 60 días de margen. Las fechas de corte
  están en `KNOWN_CUTOFFS` (`backtest.py`); si cambiás a un modelo que no está
  ahí, no corre hasta que se agregue.
- El bot ve la pregunta sin el resultado ni la predicción de la comunidad, y
  creyendo que "hoy" es el día del pronóstico.
- Por ahora pronostica sin buscar noticias, porque AskNews no se puede limitar a
  noticias anteriores a esa fecha.
- Por ahora solo preguntas binarias y de opción múltiple.

**En tu computadora:**

```bash
uv run python backtest.py bajar --n 30          # gratis, sin claves
uv run python backtest.py correr                # necesita OPENROUTER_API_KEY, gasta centavos
```

**De dónde salen las preguntas:** por defecto de
[ForecastBench](https://www.forecastbench.org) (licencia CC BY-SA 4.0), que
publica cada dos semanas preguntas de Metaculus, Polymarket, Manifold e INFER y
después cómo se resolvieron. Es pública y gratis. Usamos solo las de sí/no ya
resueltas que se definieron en menos de 180 días, alternando las cuatro fuentes.
La referencia "comunidad/mercado" es el precio del mercado o la predicción de la
comunidad el día de la pregunta: es un rival difícil, parecido a lo que harán
los mejores bots.

Metaculus directo (`--fuente metaculus`) queda disponible, pero desde marzo de
2026 solo le muestra a una cuenta común el resultado de las preguntas que esa
cuenta pronosticó, así que con una cuenta común termina con un aviso y 0 preguntas.
