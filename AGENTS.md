# AGENTS.md

Guide for AI coding agents (and humans in a hurry) working on this repository.

## What this is

A FastAPI gateway that gathers the weather data [Vigie](https://github.com/Axellum/vigie-api) needs for
France: Open-Meteo (self-hosted or public), and the Météo-France portal (PIAF rain, radar images, PE-AROME
and PE-ARPEGE ensembles, AROME-PI, AROME-OM, daily station climatology, forest fire weather), plus the
radar composites of OPERA (Europe) and ECCC (Canada). Its only regular client is `vigie-api`; the site and
the apps never call it. [`README.md`](README.md) is the reference: the routes, the settings, what each
source costs and why each choice was made. Read the section of what you change before you change it.

| Where | What |
|---|---|
| `app/main.py`, `app/models.py`, `app/config.py` | routes, answers, settings (environment variables) |
| `app/collectors/` | one module per source |
| `app/services/weather.py` | the merge of the sources |
| `app/quota.py`, `app/cache.py` | the shared request limiter, the SQLite cache and circuit breakers |
| `app/radar_*.py`, `app/piaf_*.py`, `app/tile_store.py`, `app/computed_tiles.py` | grids, tiles, tiles on disk |
| `deploy/oracle/` | the compose file, Caddy and the scripts of the server |
| `tools/` | measurements to run by hand: they reach the network, and some use the same portal key without the limiter of rule 2, so ask the owner first |

## Commands

```
python -m pip install -r requirements.txt -e ".[dev]"   # Python 3.12 or later
python -m ruff check .
python -m pytest -q
uvicorn app.main:app --reload --port 8000
```

CI runs ruff and pytest on Python 3.12 and 3.13. The branch `main` requires both and the secret scan
(`Python 3.12`, `Python 3.13`, `Gitleaks, full history`): never merge a red pull request. On Windows, a checkout with CRLF
line endings makes a
test of `tests/test_deploy_config.py` fail on a shell script; it passes in CI.

## Rules

1. **Never fabricate data.** A value a source did not give is `null`. No default number, no estimate, no
   copy of another field. The radar and rain images that are computed rather than measured keep their own
   addresses, are announced apart in the list of images, and are never called measurements.
2. **The Météo-France quota is shared.** One key, 50 requests per minute for all products and all processes.
   Every request of the gateway to the portal goes through the limiter of `app/quota.py` (45 per minute, 15
   of them kept for the urgent products). Never send a request around it, and state in the pull request how
   many requests a change adds.
3. **Two processes serve the API** (`--workers 2`). State held in memory belongs to one process only: share
   it through the disk or SQLite, with a lock. Only one process reads an ensemble from the portal (the
   `.reader` lock in `app/collectors/ensemble.py`).
4. **Never block the event loop.** Decoding a grid or drawing a tile runs in a thread; a failing source
   never makes the API fail (cache, circuit breaker, fallback, or a clear 503).
5. **The answers are a contract** read by `vigie-api`: routes, field names, units, UTC times, status codes
   and the errors the routes raise (RFC 9457). Add rather than change. A change of meaning needs a matching
   pull request there.
6. **An immutable address never changes content.** A tile served as immutable is cached by clients and
   proxies: another palette, blur or method needs another address.
7. **Tests never touch the network.** `tests/conftest.py` refuses the real requests of `httpx.AsyncClient`,
   the client the app uses (a synchronous client is not blocked, so do not use one); use recorded or
   generated files. A new source comes with its failures: refused, late, truncated, out of the area.
8. **Measure, then write it down.** A claim about speed, memory or accuracy comes with its measurement in
   the pull request, and in `README.md` when it explains a choice.
9. **No secret in the repository.** Keys are environment variables; anything logged that may hold one goes
   through `redact_secret` (`app/config.py`). No address, account or path of a private machine either.
10. **Credit every source** as its licence asks (Licence Ouverte for Météo-France, the terms of OPERA, ECCC
    and Open-Meteo). A new answer carries an `attribution` field.
11. **Language.** Commits and pull requests are in English. The README and most comments are in French: keep
    the language of the file you edit.
12. **Git.** One branch and one commit per topic, files staged one by one, a pull request against `main`;
    never push to `main`. A pull request is read by someone other than its author before it is merged.
13. **Deploying is the owner's decision**, every time. A merge does not deploy. Compare the settings in
    service with the repository's before replacing them.
