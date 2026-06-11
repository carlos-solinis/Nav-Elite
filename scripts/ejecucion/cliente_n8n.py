# -*- coding: utf-8 -*-
"""
cliente_n8n.py
==============
Cliente HTTP que conecta Streamlit con el webhook de n8n.

Eventos que envía:
    iniciar_navegacion   → arranca la sesión, devuelve instrucción tramo 1
    checkpoint_superado  → avanza al siguiente tramo
    input_usuario        → localización conversacional (texto libre del usuario)

Respuestas posibles de n8n:
    accion: "instruccion"   → partes 1/2/3 del tramo actual
    accion: "localizado"    → waypoint_id confirmado
    accion: "pregunta"      → pregunta de refinamiento al usuario
    accion: "fuera_de_ruta" → el usuario se ha perdido, mensaje de recuperación
"""

from __future__ import annotations

import json
import logging
import requests
from pathlib import Path
from typing import Optional

N8N_URL  = "http://localhost:5678/webhook/nav-elite"
TIMEOUT  = 30   # segundos

# ---------------------------------------------------------------------------
#  Logger — escribe en nav_elite.log junto al script, y también en consola
# ---------------------------------------------------------------------------
_LOG_PATH = Path(__file__).parent / "nav_elite.log"

logging.basicConfig(
    level=logging.INFO,                       # root a INFO: evita que PIL/matplotlib inunden el log con DEBUG
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(_LOG_PATH, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
# Nuestro logger sí en DEBUG, para conservar los marcadores SEND/RESP/EVAL.
log = logging.getLogger("nav_elite")
log.setLevel(logging.DEBUG)
# Silenciar librerías ruidosas que escribían miles de líneas DEBUG por render.
for _ruidoso in ("PIL", "matplotlib", "urllib3", "httpx", "httpcore",
                 "fontTools", "watchdog", "asyncio", "numexpr"):
    logging.getLogger(_ruidoso).setLevel(logging.WARNING)


# ============================================================================
#  LLAMADA BASE
# ============================================================================

def _post(payload: dict) -> dict:
    """Envía el payload al webhook y devuelve el JSON de respuesta.
    Nunca lanza excepción: si hay error devuelve {ok: False, error: ...}."""
    event = payload.get("event_type", "?")
    log.debug(">>> SEND [%s]  %s", event, json.dumps(payload, ensure_ascii=False))
    try:
        r = requests.post(N8N_URL, json=payload, timeout=TIMEOUT)
        log.debug("<<< HTTP %s  body=%r", r.status_code, r.text[:400])
        r.raise_for_status()
        body = r.text.strip()
        if not body:
            result = {
                "ok": False,
                "error": (
                    "n8n respondió vacío (HTTP 200 sin body). "
                    "El workflow falló antes del nodo Respond. "
                    "Abre n8n → Executions y mira el último error."
                ),
            }
            log.error("EMPTY BODY: %s", result["error"])
            return result
        data = r.json()
        log.debug("<<< RESP [%s]  %s", event, json.dumps(data, ensure_ascii=False)[:600])
        return data
    except requests.exceptions.ConnectionError as exc:
        log.error("CONNECTION ERROR: %s", exc)
        return {
            "ok": False,
            "error": "No se puede conectar con n8n. Comprueba que el contenedor Docker está corriendo.",
        }
    except requests.exceptions.Timeout:
        log.error("TIMEOUT after %ss", TIMEOUT)
        return {
            "ok": False,
            "error": "Tiempo de espera agotado. El LLM o Neo4j tardaron demasiado.",
        }
    except ValueError:
        body_preview = r.text[:200] if hasattr(r, "text") else "?"
        log.error("NON-JSON response (HTTP %s): %r", r.status_code, body_preview)
        return {
            "ok": False,
            "error": f"n8n devolvió respuesta no-JSON (status {r.status_code}): {body_preview!r}",
        }
    except Exception as e:
        log.exception("UNEXPECTED ERROR")
        return {"ok": False, "error": str(e)}


# ============================================================================
#  API PÚBLICA
# ============================================================================

def iniciar_navegacion(sesion_id: Optional[str] = None) -> dict:
    """Arranca la navegación. Devuelve instrucción del tramo 1."""
    return _post({
        "event_type": "iniciar_navegacion",
        "sesion_id":  sesion_id,
    })


def checkpoint_superado(sesion_id: str, tramo_siguiente: int,
                         contexto: Optional[dict] = None) -> dict:
    """El usuario confirmó haber llegado al checkpoint. Devuelve siguiente instrucción."""
    return _post({
        "event_type":      "checkpoint_superado",
        "sesion_id":       sesion_id,
        "tramo_siguiente": tramo_siguiente,
        "contexto":        contexto or {},
    })


def input_usuario(sesion_id: str, texto: str, contexto: dict) -> dict:
    """El usuario describe lo que ve (texto libre). n8n lanza el flujo de localización."""
    return _post({
        "event_type": "input_usuario",
        "sesion_id":  sesion_id,
        "texto":      texto,
        "contexto":   contexto,
    })


# ============================================================================
#  HELPERS DE CONTEXTO
# ============================================================================

def contexto_vacio() -> dict:
    """Estructura inicial del contexto que se manda a n8n."""
    return {
        "hitos_confirmados":  [],
        "hitos_descartados":  [],
        "candidatos_waypoint": [],
        "checkpoints_superados": [],
    }


def actualizar_contexto(ctx: dict, respuesta: dict) -> dict:
    """
    Integra la respuesta de n8n en el contexto local para el próximo turno.
    El contexto se acumula: los hitos confirmados nunca se borran entre turnos.
    """
    ctx = dict(ctx)   # copia para no mutar el original

    accion = respuesta.get("accion")

    if accion == "pregunta":
        # Acumular hitos confirmados que n8n devuelve
        ya = {h["nombre"] for h in ctx["hitos_confirmados"]}
        for h in (respuesta.get("hitos_confirmados") or []):
            if h["nombre"] not in ya:
                ctx["hitos_confirmados"].append(h)
        ctx["candidatos_waypoint"] = respuesta.get("candidatos") or []

    elif accion == "localizado":
        ctx["candidatos_waypoint"] = [respuesta.get("waypoint_id")]
        for h in (respuesta.get("hitos_confirmados") or []):
            ya = {h2["nombre"] for h2 in ctx["hitos_confirmados"]}
            if h["nombre"] not in ya:
                ctx["hitos_confirmados"].append(h)

    elif accion == "instruccion":
        # Al avanzar al siguiente tramo, limpiamos los hitos de localización
        ctx["hitos_confirmados"]   = []
        ctx["hitos_descartados"]   = []
        ctx["candidatos_waypoint"] = []

    return ctx


def ping() -> bool:
    """Comprueba si n8n responde. Devuelve True si está vivo."""
    try:
        r = requests.get("http://localhost:5678/healthz", timeout=3)
        return r.status_code < 500
    except Exception:
        return False
