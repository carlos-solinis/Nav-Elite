# -*- coding: utf-8 -*-
"""
memoria_sesion.py
=================
Gestiona el estado y el historial de una sesión de navegación.

Responsabilidades:
  - Persistir el estado completo en sesiones/<id>.json
  - Construir el bloque de contexto estructurado que se inyecta en cada
    llamada al LLM (system prompt)
  - Exponer el historial de diálogo reciente (últimos N turnos) listo para
    el array de mensajes de la API

Estructura del fichero JSON:
  {
    "sesion_id":            str (UUID corto),
    "timestamp_inicio":     str (ISO),
    "timestamp_ultimo":     str (ISO),
    "situacion":            "en_ruta" | "localizando" | "fuera_de_ruta" | "completada",
    "turno":                int,
    "tramo_actual":         int | null,
    "checkpoints_superados": [str, ...],
    "candidatos_waypoint":  [str, ...],
    "waypoint_confirmado":  str | null,
    "hitos_confirmados":    [{"nombre": str, "sector": str, "turno": int}, ...],
    "hitos_descartados":    [{"nombre": str, "turno": int}, ...],
    "historial_dialogo":    [{"turno": int, "rol": str, "texto": str}, ...],
    "eventos":              [{"turno": int, "tipo": str, ...}, ...]
  }
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

_SESIONES_DIR = Path(__file__).parent / "sesiones"
_SESIONES_DIR.mkdir(exist_ok=True)

# Situaciones posibles de la sesión
SITUACION_EN_RUTA      = "en_ruta"
SITUACION_LOCALIZANDO  = "localizando"
SITUACION_FUERA_RUTA   = "fuera_de_ruta"
SITUACION_COMPLETADA   = "completada"


# ============================================================================
#  CLASE PRINCIPAL
# ============================================================================

class SesionNavegacion:
    """
    Representa una sesión de navegación activa.
    Toda la información se serializa a JSON para que el LLM pueda acceder
    al estado completo en cualquier momento.
    """

    def __init__(self, datos: dict):
        self._d = datos

    # ------------------------------------------------------------------
    # Constructores
    # ------------------------------------------------------------------

    @classmethod
    def nueva(cls) -> "SesionNavegacion":
        """Crea una sesión vacía y la guarda en disco."""
        sid = uuid.uuid4().hex[:8]
        ahora = _iso_now()
        datos = {
            "sesion_id":             sid,
            "timestamp_inicio":      ahora,
            "timestamp_ultimo":      ahora,
            "situacion":             SITUACION_EN_RUTA,
            "turno":                 0,
            "tramo_actual":          None,
            "checkpoints_superados": [],
            "candidatos_waypoint":   [],
            "waypoint_confirmado":   None,
            "hitos_confirmados":     [],
            "hitos_descartados":     [],
            "historial_dialogo":     [],
            "eventos":               [],
        }
        s = cls(datos)
        s.guardar()
        return s

    @classmethod
    def cargar(cls, sesion_id: str) -> "SesionNavegacion":
        """Carga una sesión existente desde disco."""
        path = _SESIONES_DIR / f"{sesion_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Sesion '{sesion_id}' no encontrada en {_SESIONES_DIR}")
        with open(path, encoding="utf-8") as f:
            datos = json.load(f)
        return cls(datos)

    @classmethod
    def listar(cls) -> list[dict]:
        """Devuelve metadatos de todas las sesiones guardadas."""
        resultado = []
        for p in sorted(_SESIONES_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            resultado.append({
                "sesion_id":    d["sesion_id"],
                "situacion":    d["situacion"],
                "turno":        d["turno"],
                "inicio":       d["timestamp_inicio"],
                "ultimo":       d["timestamp_ultimo"],
            })
        return resultado

    # ------------------------------------------------------------------
    # Propiedades de lectura
    # ------------------------------------------------------------------

    @property
    def sesion_id(self) -> str:
        return self._d["sesion_id"]

    @property
    def situacion(self) -> str:
        return self._d["situacion"]

    @property
    def turno(self) -> int:
        return self._d["turno"]

    @property
    def candidatos(self) -> list[str]:
        return self._d["candidatos_waypoint"]

    @property
    def waypoint_confirmado(self) -> Optional[str]:
        return self._d["waypoint_confirmado"]

    @property
    def checkpoints_superados(self) -> list[str]:
        return self._d["checkpoints_superados"]

    @property
    def hitos_confirmados(self) -> list[dict]:
        return self._d["hitos_confirmados"]

    @property
    def hitos_descartados(self) -> list[dict]:
        return self._d["hitos_descartados"]

    # ------------------------------------------------------------------
    # Mutaciones de estado
    # ------------------------------------------------------------------

    def avanzar_turno(self) -> None:
        self._d["turno"] += 1
        self._d["timestamp_ultimo"] = _iso_now()

    def set_situacion(self, situacion: str) -> None:
        self._d["situacion"] = situacion
        self._registrar_evento({"tipo": "cambio_situacion", "situacion": situacion})

    def set_tramo(self, indice: int) -> None:
        self._d["tramo_actual"] = indice

    def superar_checkpoint(self, checkpoint_id: str) -> None:
        if checkpoint_id not in self._d["checkpoints_superados"]:
            self._d["checkpoints_superados"].append(checkpoint_id)
            self._registrar_evento({"tipo": "checkpoint_superado", "checkpoint": checkpoint_id})

    def actualizar_candidatos(self, ids: list[str]) -> None:
        anteriores = set(self._d["candidatos_waypoint"])
        nuevos     = set(ids)
        self._d["candidatos_waypoint"] = ids
        if nuevos != anteriores:
            self._registrar_evento({
                "tipo":       "candidatos_actualizados",
                "n":          len(ids),
                "candidatos": ids,
            })

    def confirmar_waypoint(self, waypoint_id: str) -> None:
        self._d["waypoint_confirmado"] = waypoint_id
        self._d["candidatos_waypoint"] = [waypoint_id]
        self._registrar_evento({"tipo": "waypoint_confirmado", "id": waypoint_id})

    def confirmar_hito(self, nombre: str, sector: str) -> None:
        """El usuario confirma que ve 'nombre' en la dirección 'sector'."""
        # Evitar duplicados
        for h in self._d["hitos_confirmados"]:
            if h["nombre"] == nombre:
                h["sector"] = sector   # actualiza si el sector cambió
                return
        self._d["hitos_confirmados"].append({
            "nombre": nombre,
            "sector": sector,
            "turno":  self._d["turno"],
        })
        self._registrar_evento({"tipo": "hito_confirmado", "nombre": nombre, "sector": sector})

    def descartar_hito(self, nombre: str) -> None:
        """El usuario confirma que NO ve este hito."""
        for h in self._d["hitos_descartados"]:
            if h["nombre"] == nombre:
                return
        self._d["hitos_descartados"].append({
            "nombre": nombre,
            "turno":  self._d["turno"],
        })
        self._registrar_evento({"tipo": "hito_descartado", "nombre": nombre})

    # ------------------------------------------------------------------
    # Historial de diálogo
    # ------------------------------------------------------------------

    def agregar_mensaje(self, rol: str, texto: str) -> None:
        """
        Añade un turno al historial.
        rol: "sistema" | "usuario"
        """
        self._d["historial_dialogo"].append({
            "turno": self._d["turno"],
            "rol":   rol,
            "texto": texto,
        })

    # ------------------------------------------------------------------
    # Construcción del contexto para el LLM
    # ------------------------------------------------------------------

    def construir_contexto_llm(self) -> str:
        """
        Devuelve el bloque de texto estructurado que se inyecta como
        system prompt en cada llamada al LLM.
        Contiene el estado completo de la sesión en lenguaje natural compacto.
        """
        d = self._d
        lineas = [
            "=== CONTEXTO DE NAVEGACIÓN (sesión {}) ===".format(d["sesion_id"]),
            "",
            f"Situación actual    : {d['situacion']}",
            f"Turno de diálogo    : {d['turno']}",
            f"Tramo actual        : {d['tramo_actual'] or 'desconocido'}",
            f"Checkpoints pasados : {', '.join(d['checkpoints_superados']) or 'ninguno'}",
            f"Waypoint confirmado : {d['waypoint_confirmado'] or 'sin confirmar'}",
            f"Candidatos actuales : {', '.join(d['candidatos_waypoint']) or 'ninguno'}",
            "",
        ]

        if d["hitos_confirmados"]:
            lineas.append("Hitos que el usuario VE:")
            for h in d["hitos_confirmados"]:
                lineas.append(f"  - {h['nombre']} -> {h['sector']} (turno {h['turno']})")
        else:
            lineas.append("Hitos que el usuario VE: ninguno confirmado aún")

        lineas.append("")

        if d["hitos_descartados"]:
            lineas.append("Hitos que el usuario NO ve (descartados):")
            for h in d["hitos_descartados"]:
                lineas.append(f"  - {h['nombre']} (turno {h['turno']})")
        else:
            lineas.append("Hitos descartados: ninguno")

        lineas += [
            "",
            "=== FIN DEL CONTEXTO ===",
        ]

        return "\n".join(lineas)

    def construir_historial_llm(self, n_ultimos: int = 6) -> list[dict]:
        """
        Devuelve los últimos n_ultimos turnos del diálogo en el formato
        de mensajes que espera la API del LLM:
          [{"role": "assistant"|"user", "content": str}, ...]
        """
        rol_map = {"sistema": "assistant", "usuario": "user"}
        historial = self._d["historial_dialogo"][-n_ultimos:]
        return [
            {"role": rol_map.get(m["rol"], "user"), "content": m["texto"]}
            for m in historial
        ]

    def construir_payload_llm(self, system_prompt_base: str,
                               n_historial: int = 6) -> list[dict]:
        """
        Combina system_prompt_base + contexto de sesión + historial de diálogo
        en el array de mensajes completo para la llamada a la API.
        """
        system_completo = system_prompt_base.strip() + "\n\n" + self.construir_contexto_llm()
        mensajes = [{"role": "system", "content": system_completo}]
        mensajes += self.construir_historial_llm(n_ultimos=n_historial)
        return mensajes

    # ------------------------------------------------------------------
    # Persistencia
    # ------------------------------------------------------------------

    def guardar(self) -> Path:
        """Serializa el estado completo a sesiones/<id>.json."""
        self._d["timestamp_ultimo"] = _iso_now()
        path = _SESIONES_DIR / f"{self._d['sesion_id']}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._d, f, ensure_ascii=False, indent=2)
        return path

    def exportar_dict(self) -> dict:
        """Devuelve una copia del estado completo como diccionario."""
        return dict(self._d)

    # ------------------------------------------------------------------
    # Interno
    # ------------------------------------------------------------------

    def _registrar_evento(self, datos: dict) -> None:
        datos["turno"] = self._d["turno"]
        self._d["eventos"].append(datos)

    def __repr__(self) -> str:
        return (f"SesionNavegacion(id={self.sesion_id!r}, "
                f"situacion={self.situacion!r}, turno={self.turno})")


# ============================================================================
#  UTILIDADES
# ============================================================================

def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sesion_activa_o_nueva(sesion_id: Optional[str] = None) -> SesionNavegacion:
    """
    Carga la sesión indicada si existe, o crea una nueva.
    Punto de entrada habitual desde otros módulos.
    """
    if sesion_id:
        try:
            return SesionNavegacion.cargar(sesion_id)
        except FileNotFoundError:
            pass
    return SesionNavegacion.nueva()
