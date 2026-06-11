#!/usr/bin/env python3
"""
visor_analizador.py
================================================================================
Streamlit de comprobación del analizador geométrico del entorno.
Carga Mapa.geojson + Ruta.geojson, ejecuta el analizador y muestra todo:
    · Resumen global de la ruta
    · Tabla de tramos entre checkpoints (distancia, tiempo, hitos)
    · Detalle del entorno por checkpoint (los 4 sectores, los 3 barridos)
    · Mapa visual del campus con la ruta y los CPs marcados

USO:
    py -m streamlit run visor_analizador.py

Requiere: streamlit, pandas, matplotlib
    py -m pip install streamlit pandas matplotlib
"""

import io
import json
import math
import re
import socket
import time
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

import analizador_entorno_geometrico as A
import cliente_n8n as N8N
import generador_instrucciones as G
from memoria_sesion import SesionNavegacion, sesion_activa_o_nueva

_PROJ_DIR = Path(__file__).parent
FOTOS_DIR   = _PROJ_DIR / "fotos_streetview"
FOTOS_INDEX = FOTOS_DIR / "index.json"


# ============================================================================
#  CONFIGURACIÓN
# ============================================================================

st.set_page_config(
    page_title="Navegación semántica EITE",
    layout="wide",
)

# Sustituye el icono "runner/silla de ruedas" del status widget de Streamlit
# por un spinner circular clásico. Mantiene el SVG original ocupando su
# espacio (opacity:0) y superpone el spinner con position:absolute para
# no romper el layout del widget.
st.markdown("""
<style>
[data-testid="stStatusWidget"] {
    position: relative;
}
[data-testid="stStatusWidget"] svg,
[data-testid="stStatusWidget"] img {
    opacity: 0 !important;
}
[data-testid="stStatusWidget"]::before {
    content: "";
    position: absolute;
    left: 2px;
    top: calc(50% - 7px);
    width: 14px;
    height: 14px;
    border: 2px solid rgba(250, 250, 250, 0.25);
    border-top-color: rgba(250, 250, 250, 0.95);
    border-radius: 50%;
    animation: navelite-spin 0.8s linear infinite;
    z-index: 2;
    pointer-events: none;
}
@keyframes navelite-spin {
    to { transform: rotate(360deg); }
}
/* Insignias y banners propios (sin emojis) */
.ne-ok, .ne-info, .ne-lost {
    border-radius: 10px; padding: 14px 18px; margin: 14px 0; color: #1a1a1a;
    font-size: 1rem; line-height: 1.45;
}
.ne-ok   { background:#e7f4ea; border-left:5px solid #2e7d32; }
.ne-info { background:#e8f0fe; border-left:5px solid #1565c0; }
.ne-lost { background:#fff4e5; border:2px solid #e65100; border-radius:14px;
           padding:22px 26px; }
.ne-lost .ne-lost-title { font-size:1.5rem; font-weight:700; color:#bf360c;
           display:flex; align-items:center; gap:10px; margin-bottom:6px; }
.ne-dot  { display:inline-block; width:12px; height:12px; border-radius:50%;
           margin-right:9px; vertical-align:middle; }
.ne-dot-green { background:#2e7d32; box-shadow:0 0 0 4px rgba(46,125,50,.18); }
.ne-dot-amber { background:#e65100; box-shadow:0 0 0 4px rgba(230,81,0,.18); }
</style>
""", unsafe_allow_html=True)


# ============================================================================
#  CARGA DE DATOS  (cacheada)
# ============================================================================

@st.cache_data(show_spinner=False)
def _cargar_grid_desde_geojson(path_mapa: str) -> dict:
    """Construye el grid (col, fila) → Celda directamente desde Mapa.geojson.

    Si hay varias features apiladas en la misma celda (caso típico cuando
    polígonos se solapan en QGIS), las fusiona priorizando los atributos
    más informativos: cualquier feature con nombre_objeto se queda con su
    nombre, y si CUALQUIERA marca es_obstaculo=1, la celda final es
    obstáculo. Lo mismo para transitable y es_ruta.
    """
    with open(path_mapa, encoding="utf-8") as f:
        mapa = json.load(f)

    raw_por_celda: dict = {}   # (col, fila) -> dict propiedades fusionadas
    for feat in mapa["features"]:
        p = feat["properties"]
        # Mismo filtro que el Script 1 v3
        if not (p.get("nombre_objeto")
                or p.get("transitable") == 1
                or p.get("es_ruta") == 1
                or p.get("es_landmark") == 1
                or p.get("es_obstaculo") == 1):
            continue
        clave = (p["col"], p["fila"])
        if clave not in raw_por_celda:
            raw_por_celda[clave] = dict(p)
        else:
            existente = raw_por_celda[clave]
            # Conservar nombre si existe en alguna de las features
            if not existente.get("nombre_objeto") and p.get("nombre_objeto"):
                existente["nombre_objeto"] = p["nombre_objeto"]
                existente["prioridad_objeto"] = p.get("prioridad_objeto")
            # OR lógico para flags binarios
            for flag in ("es_obstaculo", "transitable", "es_ruta",
                         "es_landmark", "es_inicial", "es_final"):
                if p.get(flag) == 1:
                    existente[flag] = 1
            # tipo_superficie: el más específico gana
            if p.get("tipo_superficie") and not existente.get("tipo_superficie"):
                existente["tipo_superficie"] = p["tipo_superficie"]
            # numero_ruta y es_checkpoint: el más bajo o el primero no nulo
            if p.get("numero_ruta") and not existente.get("numero_ruta"):
                existente["numero_ruta"] = p["numero_ruta"]
            if p.get("es_checkpoint") and not existente.get("es_checkpoint"):
                existente["es_checkpoint"] = p["es_checkpoint"]

    grid: dict = {}
    for clave, props in raw_por_celda.items():
        celda = A._normalizar_celda(props)
        grid[clave] = celda
    return grid


@st.cache_data(show_spinner=False)
def _cargar_camino_desde_geojson(path_ruta: str) -> list:
    return A.cargar_camino_desde_geojson(Path(path_ruta))


@st.cache_data(show_spinner=False)
def _generar_instrucciones_cache(path_mapa: str, path_ruta: str,
                                   groq_keys_json: str = "",
                                   usar_llm: bool = False) -> list[dict]:
    """Pre-genera todas las instrucciones de navegación una sola vez.
    En runtime el tab de simulación sólo lee esta lista; no recalcula nada."""
    tramos_l, grid_l, camino_l = G.construir_tramos_desde_geojson(
        Path(path_mapa), Path(path_ruta)
    )
    keys = json.loads(groq_keys_json) if groq_keys_json and usar_llm else None
    return G.generar_todas_instrucciones(tramos_l, grid_l, camino_l, groq_keys=keys)


@st.cache_data(show_spinner=False)
def _construir_tramos_cache(path_mapa: str, path_ruta: str,
                            velocidad: float, intervalo: float,
                            umbral: float, bloqueo: bool) -> list:
    """Construye los tramos una sola vez por combinación de parámetros.

    `A.construir_tramos` hace el análisis geométrico de los 9 tramos (5 muestras
    cada uno), que es costoso; sin cachearlo se repetía en CADA interacción y
    ralentizaba toda la aplicación. La clave de caché incluye los parámetros del
    analizador para recomputar solo cuando cambian de verdad."""
    g = _cargar_grid_desde_geojson(path_mapa)
    c = _cargar_camino_desde_geojson(path_ruta)
    A.VELOCIDAD_M_S = velocidad
    A.INTERVALO_CHECK_IN_S = intervalo
    A.TIEMPO_TRAMO_MAX_S = umbral
    A.BLOQUEO_VISUAL_ACTIVO = bloqueo
    return A.construir_tramos(g, c)


@st.cache_data(show_spinner=False)
def _malla_base(path_mapa: str):
    """Precalcula UNA sola vez (por mapa) la capa de fondo de la malla: los hitos
    por prioridad (x, y, nombre) y un índice nombre→celdas. Es independiente de la
    casilla central, así que la malla deja de recorrer las ~41k celdas en cada
    interacción. Devuelve (capas, indice_nombre)."""
    g = _cargar_grid_desde_geojson(path_mapa)
    capas = {1: {"x": [], "y": [], "nom": []},
             2: {"x": [], "y": [], "nom": []},
             3: {"x": [], "y": [], "nom": []}}
    indice: dict = {}
    for (col, fila), celda in g.items():
        nom = (celda.nombre_objeto or "").strip()
        if not nom or nom.lower() == "camino":
            continue
        pri = celda.prioridad if celda.prioridad in (1, 2, 3) else 3
        capas[pri]["x"].append(col)
        capas[pri]["y"].append(fila)
        capas[pri]["nom"].append(nom)
        indice.setdefault(nom, []).append((col, fila))
    return capas, indice


@st.cache_data(show_spinner=False)
def _cargar_fotos_index() -> dict:
    if not FOTOS_INDEX.exists():
        return {"celdas": []}
    with open(FOTOS_INDEX, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False, max_entries=512)
def _foto_bytes(ruta_str: str) -> bytes | None:
    """Lee una foto JPG y la cachea en memoria por ruta. Permite que
    st.image() la pinte instantáneamente la 2ª vez que se solicita."""
    p = Path(ruta_str)
    if not p.exists():
        return None
    return p.read_bytes()


@st.cache_resource(show_spinner="Cargando modelo de localización visual…")
def _get_localizador():
    from localizador import LocalizadorVisual
    groq_keys: list[str] = []
    p = _PROJ_DIR / "groq_keys.json"
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            ks = raw.get("keys", [])
            if ks:
                # Rotamos para empezar por la marcada como current_index
                idx = raw.get("current_index", 0) % len(ks)
                groq_keys = list(ks[idx:]) + list(ks[:idx])
        except Exception:
            pass
    return LocalizadorVisual(groq_api_keys=groq_keys)


@st.cache_data(show_spinner=False)
def _cargar_corredor_completo(path_ruta: str) -> list[tuple[int, int]]:
    """Para pintar el corredor entero (no sólo el camino caminado)."""
    with open(path_ruta, encoding="utf-8") as f:
        rg = json.load(f)
    return [(f["properties"]["col"], f["properties"]["fila"])
            for f in rg["features"]]


@st.cache_data(ttl=15, show_spinner=False)
def _estado_sistema() -> dict:
    """Comprueba el estado de los cuatro componentes del sistema.

    Cacheado 15 s para no saturar los servicios en cada rerun de Streamlit.
    """
    estado = {}

    # n8n: ping HTTP rápido
    try:
        r = requests.get("http://localhost:5678", timeout=1.0)
        estado["n8n"] = ("on", f"HTTP {r.status_code}")
    except Exception:
        estado["n8n"] = ("off", "sin respuesta")

    # LM Studio: ping al endpoint OpenAI-compatible
    try:
        r = requests.get("http://127.0.0.1:1234/v1/models", timeout=1.0)
        if r.status_code == 200:
            estado["lm_studio"] = ("on", "Qwen 2.5-VL-7B")
        else:
            estado["lm_studio"] = ("off", f"HTTP {r.status_code}")
    except Exception:
        estado["lm_studio"] = ("off", "no responde")

    # Neo4j: socket TCP al puerto Bolt (sin autenticar)
    try:
        with socket.create_connection(("127.0.0.1", 7687), timeout=0.5):
            pass
        estado["neo4j"] = ("on", "puerto 7687")
    except Exception:
        estado["neo4j"] = ("off", "puerto 7687")

    # Descripciones visuales
    _desc_path = FOTOS_DIR / "descripciones.json"
    try:
        _data = json.loads(_desc_path.read_text(encoding="utf-8"))
        _n = len(_data)
        _total = 6023
        if _n >= _total:
            estado["descripciones"] = ("on", f"{_n}/{_total}")
        else:
            estado["descripciones"] = ("partial", f"{_n}/{_total}")
    except Exception:
        estado["descripciones"] = ("off", "no encontrado")

    # Embeddings DINOv2
    _emb_path = FOTOS_DIR / "embeddings.npz"
    try:
        _z = np.load(_emb_path)
        _n = _z["ids"].shape[0] if "ids" in _z.files else 0
        _total = 6023
        if _n >= _total:
            estado["embeddings"] = ("on", f"{_n}/{_total}")
        else:
            estado["embeddings"] = ("partial", f"{_n}/{_total}")
    except Exception:
        estado["embeddings"] = ("off", "no encontrado")

    return estado


# ============================================================================
#  UTILIDADES DE REORIENTACIÓN
# ============================================================================

def _col_fila_de_celda_id(celda_id: str):
    """Extrae (col, fila) de un celda_id.
    Acepta 'C_0136_0073' y 'col136_fila73'."""
    m = re.match(r"C_(\d+)_(\d+)", celda_id or "")
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"col(\d+)_fila(\d+)", celda_id or "")
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def _pintar_mapa_reorientacion(grid: dict, corredor: list,
                                col_u: int, fila_u: int,
                                dir_ruta: str = "",
                                show_arrow: bool = False,
                                radio_celdas: int = 18,
                                waypoint_destino: tuple | None = None,
                                waypoints_camino: list | None = None,
                                bearing_grados: float | None = None,
                                celdas_zona: list | None = None,
                                figsize: tuple = (5.5, 5.5)):
    """Malla centrada en la celda del usuario para la pantalla de reorientación.
    Norte arriba (fila crece al norte en este grid).

    Si se pasa celdas_zona (lista de celda_id), pinta todas esas celdas como
    "zona del usuario" en azul claro (Caso 1/2 del Cap 7: localización por zona).
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Parsear celdas_zona a (col, fila)
    celdas_zona_xy = []
    if celdas_zona:
        for cid in celdas_zona:
            c, f = _col_fila_de_celda_id(cid)
            if c is not None and f is not None:
                celdas_zona_xy.append((c, f))

    # Ajustar radio si el waypoint destino o las celdas de la zona quedan fuera
    if waypoint_destino is not None:
        col_d, fila_d = waypoint_destino
        if col_d is not None and fila_d is not None:
            radio_celdas = max(radio_celdas,
                               int(abs(col_d - col_u)) + 4,
                               int(abs(fila_d - fila_u)) + 4)
    if waypoints_camino:
        for w in waypoints_camino:
            wc, wf = w[0], w[1]
            if wc is None or wf is None:
                continue
            radio_celdas = max(radio_celdas,
                               int(abs(wc - col_u)) + 4,
                               int(abs(wf - fila_u)) + 4)
    for c, f in celdas_zona_xy:
        radio_celdas = max(radio_celdas,
                           int(abs(c - col_u)) + 4,
                           int(abs(f - fila_u)) + 4)

    # Corredor de ruta
    if corredor:
        cc = [(col, fila) for col, fila in corredor
              if abs(col - col_u) <= radio_celdas
              and abs(fila - fila_u) <= radio_celdas]
        if cc:
            ax.scatter([p[0] for p in cc], [p[1] for p in cc],
                       c="#cdd5e0", s=14, marker="s", alpha=0.6,
                       linewidths=0, zorder=1)

    # Hitos coloreados por prioridad
    col_pri = {1: "#d94545", 2: "#e3a44a", 3: "#7fb069"}
    for (col, fila), celda in grid.items():
        if abs(col - col_u) > radio_celdas or abs(fila - fila_u) > radio_celdas:
            continue
        if not celda.nombre_objeto or celda.nombre_objeto.lower() == "camino":
            continue
        ax.scatter(col, fila, c=col_pri.get(celda.prioridad, "#aaa"),
                   s=18, marker="s", alpha=0.55, linewidths=0, zorder=2)

    # Zona del usuario (todas las celdas que comparten panorama Street View)
    # se pintan en azul claro para que el usuario vea el área aproximada.
    if celdas_zona_xy:
        ax.scatter([c for c, _ in celdas_zona_xy],
                   [f for _, f in celdas_zona_xy],
                   c="#90caf9", s=120, marker="s", alpha=0.55,
                   edgecolor="#1976d2", linewidth=0.6, zorder=3)

    # Línea discontinua azul: del waypoint destino a los waypoints intermedios
    # hasta el siguiente checkpoint. La estrella azul marca el checkpoint final.
    if (waypoint_destino is not None and waypoints_camino
            and waypoint_destino[0] is not None
            and waypoint_destino[1] is not None):
        col_d, fila_d = waypoint_destino
        xs = [col_d]
        ys = [fila_d]
        wp_validos = [(w[0], w[1], w) for w in waypoints_camino
                      if w[0] is not None and w[1] is not None]
        for wc, wf, _ in wp_validos:
            xs.append(wc)
            ys.append(wf)
        if len(xs) > 1:
            ax.plot(xs, ys, color="#1976d2", linestyle=(0, (4, 3)),
                    linewidth=2.2, alpha=0.9, zorder=6)
            # Estrella en el último (checkpoint)
            ax.scatter([xs[-1]], [ys[-1]], s=240, c="#1976d2", marker="*",
                       edgecolor="white", linewidth=1.5, zorder=8)
            ax.annotate("CP", (xs[-1], ys[-1]), xytext=(0, 12),
                        textcoords="offset points", fontsize=8,
                        color="#1976d2", ha="center", fontweight="bold",
                        zorder=9)

    # Waypoint destino: punto azul fuerte (debajo de la flecha y el usuario)
    if (waypoint_destino is not None
            and waypoint_destino[0] is not None
            and waypoint_destino[1] is not None):
        col_d, fila_d = waypoint_destino
        ax.scatter([col_d], [fila_d], s=280, c="#1976d2", marker="o",
                   zorder=7, edgecolor="white", linewidth=2)
        ax.annotate("Destino", (col_d, fila_d), xytext=(0, 12),
                    textcoords="offset points", fontsize=9,
                    color="#1976d2", ha="center", fontweight="bold",
                    zorder=9)

    # Posición del usuario: aro azul grande que cubre el área aproximada
    # de la zona (radio proporcional al tamaño). Indica "estás por esta zona"
    # con honestidad: el sistema no sabe la celda exacta, sí la zona.
    n_celdas_zona = max(1, len(celdas_zona_xy) or 1)
    radio_aro = max(3, int(math.ceil(math.sqrt(n_celdas_zona))))
    aro = mpatches.Circle((col_u, fila_u), radio_aro,
                          fill=False, edgecolor="#1976d2",
                          linewidth=2.8, alpha=0.85, zorder=10)
    ax.add_patch(aro)
    # Punto central pequeño para indicar el centroide
    ax.scatter([col_u], [fila_u], s=80, c="#1976d2", marker="o",
               zorder=11, edgecolor="white", linewidth=1.5)
    ax.annotate("Tú", (col_u, fila_u), xytext=(0, radio_aro * 5 + 6),
                textcoords="offset points", fontsize=10,
                color="#1976d2", ha="center", fontweight="bold", zorder=12)

    # Etiquetas N/E/S/W en los bordes
    off = radio_celdas * 0.85
    compass = {
        "N": (col_u,       fila_u + off, "N ↑"),
        "S": (col_u,       fila_u - off, "S ↓"),
        "E": (col_u + off, fila_u,       "E →"),
        "W": (col_u - off, fila_u,       "← W"),
    }
    for d, (cx, cy, lbl) in compass.items():
        ax.annotate(lbl, (cx, cy), fontsize=9,
                    color="#455a64", ha="center", va="center",
                    fontweight="normal", zorder=4)

    # Flecha de reorientación: hacia el waypoint exacto (modo nuevo) o
    # a una cardinal (modo antiguo, fallback).
    if show_arrow:
        if (waypoint_destino is not None
                and waypoint_destino[0] is not None
                and waypoint_destino[1] is not None):
            ax.annotate("",
                        xy=(waypoint_destino[0], waypoint_destino[1]),
                        xytext=(col_u, fila_u),
                        arrowprops=dict(arrowstyle="-|>", color="#c62828",
                                        lw=3.5, mutation_scale=28),
                        zorder=9)
        elif dir_ruta in ("N", "S", "E", "W"):
            lng = radio_celdas * 0.45
            deltas = {"N": (0, lng), "S": (0, -lng),
                      "E": (lng, 0), "W": (-lng, 0)}
            ddx, ddy = deltas[dir_ruta]
            ax.annotate("",
                        xy=(col_u + ddx, fila_u + ddy),
                        xytext=(col_u, fila_u),
                        arrowprops=dict(arrowstyle="-|>", color="#c62828",
                                        lw=3.5, mutation_scale=28),
                        zorder=9)

    ax.set_xlim(col_u - radio_celdas, col_u + radio_celdas)
    ax.set_ylim(fila_u - radio_celdas, fila_u + radio_celdas)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.13)
    titulo = "Tu posición · Norte ↑"
    if bearing_grados is not None:
        titulo += f"  ·  bearing {bearing_grados:.0f}°"
    ax.set_title(titulo, fontsize=9, color="#455a64")
    plt.tight_layout()
    return fig


# ============================================================================
#  PINTURA DEL MAPA
# ============================================================================

def _pintar_mapa(grid: dict, camino: list,
                 corredor: list[tuple[int, int]],
                 idx_resaltar: int | None = None):
    """Mapa global: edificios coloreados por nombre, corredor en gris,
    camino caminado en línea, anclajes resaltados."""
    fig, ax = plt.subplots(figsize=(6, 5))

    # 1. Hitos del campus por nombre, coloreados según prioridad
    color_por_prioridad = {1: "#d94545", 2: "#e3a44a", 3: "#7fb069"}
    cols, filas, colores = [], [], []
    for (col, fila), celda in grid.items():
        if not celda.nombre_objeto or celda.nombre_objeto.lower() == "camino":
            continue
        cols.append(col)
        filas.append(fila)
        colores.append(color_por_prioridad.get(celda.prioridad, "#aaaaaa"))
    ax.scatter(cols, filas, c=colores, s=4, alpha=0.4, marker="s", linewidths=0)

    # 2. Corredor de ruta (las 300 celdas) en gris claro
    if corredor:
        cc = [c[0] for c in corredor]
        cf = [c[1] for c in corredor]
        ax.scatter(cc, cf, c="#cdd5e0", s=8, marker="s", alpha=0.7, linewidths=0)

    # 3. Camino caminado (inicial + waypoints + final) como línea
    cx = [c.col for c in camino]
    cy = [c.fila for c in camino]
    ax.plot(cx, cy, color="#3a6ea5", linewidth=2.0, alpha=0.85, zorder=4)

    # 4. Anclajes (inicial / CPs / final)
    for i, c in enumerate(camino):
        if c.es_inicial:
            ax.scatter(c.col, c.fila, s=220, c="#2a9d8f",
                       marker="o", zorder=6, edgecolor="white", linewidth=2.5)
            ax.annotate("INI", (c.col, c.fila), xytext=(8, 8),
                        textcoords="offset points", fontsize=10,
                        fontweight="bold", color="#2a9d8f")
        elif c.es_final:
            ax.scatter(c.col, c.fila, s=220, c="#e76f51",
                       marker="s", zorder=6, edgecolor="white", linewidth=2.5)
            ax.annotate("FIN", (c.col, c.fila), xytext=(8, 8),
                        textcoords="offset points", fontsize=10,
                        fontweight="bold", color="#e76f51")
        elif c.numero_checkpoint is not None:
            ax.scatter(c.col, c.fila, s=140, c="#264653",
                       marker="o", zorder=6, edgecolor="white", linewidth=1.5)
            ax.annotate(f"CP{c.numero_checkpoint}", (c.col, c.fila),
                        xytext=(7, 7), textcoords="offset points",
                        fontsize=9, fontweight="bold", color="#264653")

    # 5. Punto seleccionado (vista detalle)
    if idx_resaltar is not None and 0 <= idx_resaltar < len(camino):
        c = camino[idx_resaltar]
        ax.scatter(c.col, c.fila, s=350, facecolors="none",
                   edgecolors="#f4a261", linewidth=3.0, zorder=7)

    ax.set_aspect("equal")
    # Eje Y en orden natural (matemático): fila baja abajo, fila alta arriba.
    # Esto hace que el INI (fila 15) salga abajo-izquierda y FIN (fila 80)
    # arriba-derecha, igual que la orientación real del campus.
    ax.set_xlabel("col (oeste ← → este)")
    ax.set_ylabel("fila (sur ↓ ↑ norte)")
    ax.grid(True, alpha=0.15)
    ax.set_title("Campus EITE — ruta y checkpoints")

    plt.tight_layout()
    return fig


def _pintar_zoom_checkpoint(grid: dict, camino: list,
                             idx: int, radio_celdas: int = 20,
                             corredor: list | None = None,
                             figsize: tuple = (7, 7)):
    """Zoom de un anclaje: sectores coloreados, anillos B1/B2/B3,
    corredor en gris, hitos como cuadritos, rombos para detectados,
    punto actual + siguiente + flecha de avance."""
    if not (0 <= idx < len(camino)):
        return None
    c = camino[idx]
    res = A.analizar_entorno(grid, camino, idx)
    fig, ax = plt.subplots(figsize=figsize)

    # 0. Corredor de ruta en gris claro
    if corredor:
        _cc = [(col, fila) for col, fila in corredor
               if abs(col - c.col) <= radio_celdas
               and abs(fila - c.fila) <= radio_celdas]
        if _cc:
            ax.scatter([p[0] for p in _cc], [p[1] for p in _cc],
                       c="#cdd5e0", s=10, marker="s", alpha=0.55,
                       linewidths=0, zorder=1)

    # 1. Hitos cercanos coloreados por prioridad (cuadritos pequeños)
    color_por_prioridad = {1: "#d94545", 2: "#e3a44a", 3: "#7fb069"}
    for (col, fila), celda in grid.items():
        if abs(col - c.col) > radio_celdas or abs(fila - c.fila) > radio_celdas:
            continue
        if not celda.nombre_objeto or celda.nombre_objeto.lower() == "camino":
            continue
        ax.scatter(col, fila, c=color_por_prioridad.get(celda.prioridad, "#aaa"),
                   s=16, marker="s", alpha=0.55, linewidths=0, zorder=2)

    # 2. Sectores (4 cuñas — delante azul fuerte, lados amarillo/verde, atrás gris)
    vx, vy = A.vector_movimiento(camino, idx)
    ang_av = math.degrees(math.atan2(vy, vx))
    for _nombre, (_a_min, _a_max), _col, _alpha in [
        ("DELANTE",   (-70,   70), "#1565c0", 0.14),
        ("DERECHA",   ( 70,  110), "#e3a44a", 0.16),
        ("IZQUIERDA", (-110, -70), "#27ae60", 0.16),
        ("DETRAS",    (110,  250), "#888888", 0.07),
    ]:
        a1 = ang_av + _a_min * A.SIGNO_DERECHA
        a2 = ang_av + _a_max * A.SIGNO_DERECHA
        ax.add_patch(mpatches.Wedge(
            (c.col, c.fila), radio_celdas, min(a1, a2), max(a1, a2),
            facecolor=_col, alpha=_alpha, edgecolor=_col, linewidth=1.2,
        ))

    # 3. Anillos de barrido B1, B2, B3
    for _radio_m, _label, _ls, _lw in [
        (A.RADIOS_M[0], f"B1 {A.RADIOS_M[0]:.0f}m", "--", 1.8),
        (A.RADIOS_M[1], f"B2 {A.RADIOS_M[1]:.0f}m", "-.", 1.3),
        (A.RADIOS_M[2], f"B3 {A.RADIOS_M[2]:.0f}m", ":",  1.0),
    ]:
        _r = _radio_m / A.CELL_SIZE_M
        ax.add_patch(mpatches.Circle(
            (c.col, c.fila), _r, fill=False,
            edgecolor="#264653", linewidth=_lw, linestyle=_ls, alpha=0.55, zorder=3,
        ))
        ax.annotate(_label, (c.col + _r + 0.3, c.fila),
                    fontsize=6.5, color="#264653", va="center", zorder=3)

    # 4. Rombos para hitos detectados por sector
    _sector_col = {
        "delante":           "#1565c0",
        "delante_derecha":   "#f9a825",
        "delante_izquierda": "#27ae60",
        "derecha":           "#e3a44a",
        "izquierda":         "#2ecc71",
        "detras":            "#888888",
    }
    for _sector, _hitos in res["entorno"].items():
        _scol = _sector_col.get(_sector, "#aaa")
        for _h in (_hitos or []):
            _best, _best_d = None, float("inf")
            for (col, fila), celda in grid.items():
                if celda.nombre_objeto != _h["objeto"]:
                    continue
                if abs(col - c.col) > radio_celdas or abs(fila - c.fila) > radio_celdas:
                    continue
                _d = math.hypot(col - c.col, fila - c.fila)
                if _d < _best_d:
                    _best_d, _best = _d, (col, fila)
            if _best:
                ax.scatter(_best[0], _best[1], c=_scol, s=110, marker="D",
                           alpha=0.85, edgecolors="white", linewidths=1.3, zorder=5)
                ax.annotate(f"B{_h['barrido']}", _best, xytext=(4, 4),
                            textcoords="offset points",
                            fontsize=6, color=_scol, zorder=5)

    # 5. Punto actual + siguiente + flecha
    ax.scatter([c.col], [c.fila], s=200, c="#264653", marker="o",
               zorder=6, edgecolor="white", linewidth=2)
    if idx + 1 < len(camino):
        sig = camino[idx + 1]
        ax.scatter([sig.col], [sig.fila], s=90, c="#82c5dc", marker="o",
                   zorder=5, edgecolor="white", linewidth=1.5)
        ax.annotate("", xy=(sig.col, sig.fila), xytext=(c.col, c.fila),
                    arrowprops=dict(arrowstyle="->", color="#264653", lw=2.5),
                    zorder=7)

    ax.set_xlim(c.col - radio_celdas - 2, c.col + radio_celdas + 2)
    ax.set_ylim(c.fila - radio_celdas - 2, c.fila + radio_celdas + 2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.15)
    titulo = (f"CP{c.numero_checkpoint}" if c.numero_checkpoint is not None
              else ("INICIAL" if c.es_inicial
                    else ("FINAL" if c.es_final else f"idx {idx}")))
    ax.set_title(f"Zoom: {titulo}  ·  ({c.col}, {c.fila})  ·  avance {ang_av:+.0f}°")
    plt.tight_layout()
    return fig


# === FIG20 TEST START =======================================================
# Sección TEMPORAL para capturar la Figura 20 del TFG. Borrar tras la captura.
def _pintar_figura20(grid: dict, camino: list, idx: int,
                     ang_av_deg: float | None = None,
                     radio_celdas: int = 22, corredor: list | None = None,
                     figsize: tuple = (8, 8)):
    """[TEST temporal] Recreación de la Figura 20: 6 sectores angulares en
    colores distintos + 3 anillos B1/B2/B3 + líneas de borde nítidas en el
    anillo exterior (±45°, ±77°, ±110°). Reutiliza la cuadrícula de trazas."""
    if not (0 <= idx < len(camino)):
        return None
    c = camino[idx]
    cx, cy = c.col, c.fila
    if ang_av_deg is None:
        vx, vy = A.vector_movimiento(camino, idx)
        ang_av = math.degrees(math.atan2(vy, vx))
    else:
        ang_av = float(ang_av_deg)

    fig, ax = plt.subplots(figsize=figsize)
    r_out = A.RADIOS_M[2] / A.CELL_SIZE_M   # anillo exterior B3 (en celdas)

    # 0. Cuadrícula de contexto (corredor + hitos por prioridad), tenue
    if corredor:
        _cc = [(col, fila) for col, fila in corredor
               if abs(col - cx) <= radio_celdas and abs(fila - cy) <= radio_celdas]
        if _cc:
            ax.scatter([p[0] for p in _cc], [p[1] for p in _cc],
                       c="#cdd5e0", s=9, marker="s", alpha=0.45, linewidths=0, zorder=1)
    _col_pri = {1: "#d94545", 2: "#e3a44a", 3: "#7fb069"}
    for (col, fila), celda in grid.items():
        if abs(col - cx) > radio_celdas or abs(fila - cy) > radio_celdas:
            continue
        if not celda.nombre_objeto or celda.nombre_objeto.lower() == "camino":
            continue
        ax.scatter(col, fila, c=_col_pri.get(celda.prioridad, "#aaa"),
                   s=14, marker="s", alpha=0.40, linewidths=0, zorder=2)

    # 1. Seis sectores, cada uno con color distinto (rangos relativos al avance)
    sectores = [
        ("Delante",            (-45.0,   45.0), "#1f77b4"),   # azul
        ("Delante-derecha",    ( 45.0,   77.0), "#ff7f0e"),   # naranja
        ("Delante-izquierda",  (-77.0,  -45.0), "#2ca02c"),   # verde
        ("Derecha",            ( 77.0,  110.0), "#9467bd"),   # morado
        ("Izquierda",          (-110.0, -77.0), "#17becf"),   # turquesa
        ("Trasero",            (110.0,  250.0), "#8c8c8c"),   # gris (resto)
    ]
    leyenda = []
    for nombre, (a_min, a_max), col in sectores:
        a1 = ang_av + a_min * A.SIGNO_DERECHA
        a2 = ang_av + a_max * A.SIGNO_DERECHA
        ax.add_patch(mpatches.Wedge((cx, cy), r_out, min(a1, a2), max(a1, a2),
                                    facecolor=col, alpha=0.30, edgecolor=col,
                                    linewidth=1.0, zorder=2))
        leyenda.append(mpatches.Patch(facecolor=col, alpha=0.55, edgecolor=col, label=nombre))

    # 2. Tres anillos B1/B2/B3 + etiquetas
    for k, (r_m, ls, lw) in enumerate(
            [(A.RADIOS_M[0], "--", 1.8), (A.RADIOS_M[1], "-.", 1.4),
             (A.RADIOS_M[2], "-", 1.8)], start=1):
        r = r_m / A.CELL_SIZE_M
        ax.add_patch(mpatches.Circle((cx, cy), r, fill=False, edgecolor="#264653",
                                     linewidth=lw, linestyle=ls, alpha=0.75, zorder=4))
        ax.annotate(f"B{k} {r_m:.0f}m", (cx + r + 0.3, cy - 0.9),
                    fontsize=8, color="#264653", va="center", zorder=5)

    # 3. Líneas de borde nítidas + etiqueta del grado en el anillo exterior (B3)
    for rel in (45, -45, 77, -77, 110, -110):
        th = math.radians(ang_av + rel * A.SIGNO_DERECHA)
        ax.plot([cx, cx + r_out * math.cos(th)], [cy, cy + r_out * math.sin(th)],
                color="#1b2a36", linewidth=2.2, alpha=0.9, zorder=6,
                solid_capstyle="round")
        _rlab = r_out + 2.2
        ax.annotate(f"{rel:+d}°",
                    (cx + _rlab * math.cos(th), cy + _rlab * math.sin(th)),
                    fontsize=9.5, fontweight="bold", color="#1b2a36",
                    ha="center", va="center", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white",
                              ec="#1b2a36", lw=0.8, alpha=0.92))

    # 4. Centro + flecha de avance
    th_av = math.radians(ang_av)
    ax.annotate("", xy=(cx + 6 * math.cos(th_av), cy + 6 * math.sin(th_av)),
                xytext=(cx, cy),
                arrowprops=dict(arrowstyle="-|>", color="#1b2a36", lw=2.5), zorder=7)
    ax.scatter([cx], [cy], s=180, c="#264653", marker="o",
               edgecolor="white", linewidth=2, zorder=8)

    ax.set_xlim(cx - radio_celdas - 4, cx + radio_celdas + 4)
    ax.set_ylim(cy - radio_celdas - 4, cy + radio_celdas + 4)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.12)
    ax.legend(handles=leyenda, loc="upper left", fontsize=8, framealpha=0.9,
              title="Sectores")
    ax.set_title(f"Figura 20 · 6 sectores y 3 anillos · avance {ang_av:+.0f}°")
    plt.tight_layout()
    return fig


def _pintar_bresenham(grid: dict, camino: list, idx_origen: int = 0,
                      destino: tuple | None = None, figsize: tuple = (8, 8)):
    """[TEST temporal] Figura 21: trazado de Bresenham del tramo 1. El camino que
    recorre el peatón (origen → destino del tramo) se rasteriza celda a celda con
    Bresenham: los extremos (origen y destino) en AZUL grande y las celdas
    intermedias que se caminan en ROJO."""
    if not camino:
        return None

    # tramo 1: desde el origen (INICIAL) hasta el primer checkpoint (destino)
    cp1 = next((i for i in range(1, len(camino))
                if camino[i].numero_checkpoint is not None), len(camino) - 1)
    ruta_t1 = camino[:cp1 + 1]

    # cadena de celdas recorridas: Bresenham entre waypoints consecutivos
    cells = [(ruta_t1[0].col, ruta_t1[0].fila)]
    for a, b in zip(ruta_t1, ruta_t1[1:]):
        cells.extend(A._celdas_en_rayo(a.col, a.fila, b.col, b.fila))
        cells.append((b.col, b.fila))
    seq = []
    for c in cells:                       # quitar duplicados consecutivos
        if not seq or seq[-1] != c:
            seq.append(c)
    (ox, oy), (dx, dy) = seq[0], seq[-1]
    inter = seq[1:-1]

    fig, ax = plt.subplots(figsize=figsize)
    xs = [c[0] for c in seq]
    ys = [c[1] for c in seq]
    xmin, xmax = min(xs) - 3, max(xs) + 3
    ymin, ymax = min(ys) - 3, max(ys) + 3

    # cuadrícula de contexto, muy tenue
    _col_pri = {1: "#d94545", 2: "#e3a44a", 3: "#7fb069"}
    for (col, fila), celda in grid.items():
        if not (xmin <= col <= xmax and ymin <= fila <= ymax):
            continue
        if not celda.nombre_objeto or celda.nombre_objeto.lower() == "camino":
            continue
        ax.scatter(col, fila, c=_col_pri.get(celda.prioridad, "#aaa"),
                   s=12, marker="s", alpha=0.15, linewidths=0, zorder=1)

    # línea del camino + celdas intermedias (rojas) + extremos (azul grande)
    ax.plot(xs, ys, color="#264653", lw=1.8, alpha=0.6, zorder=2)
    if inter:
        ax.scatter([c[0] for c in inter], [c[1] for c in inter], c="#d94545",
                   s=90, marker="o", edgecolors="white", linewidths=1.1, zorder=4)
    ax.scatter([ox, dx], [oy, dy], c="#1565c0", s=380, marker="o",
               edgecolors="white", linewidths=2.4, zorder=6)
    ax.annotate("origen", (ox, oy), xytext=(9, -16), textcoords="offset points",
                fontsize=10, color="#1565c0", fontweight="bold", zorder=7)
    ax.annotate("destino", (dx, dy), xytext=(9, 9), textcoords="offset points",
                fontsize=10, color="#1565c0", fontweight="bold", zorder=7)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.12)
    from matplotlib.lines import Line2D
    _leg = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1565c0",
               markeredgecolor="white", markersize=15, label="Origen / destino"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#d94545",
               markeredgecolor="white", markersize=11, label="Celdas del camino"),
    ]
    ax.legend(handles=_leg, loc="lower left", fontsize=9, framealpha=0.92)
    ax.set_title("Figura 21 · Trazado de Bresenham del tramo 1")
    plt.tight_layout()
    return fig
# === FIG20 TEST END =========================================================


# ============================================================================
#  HELPERS DE FORMATO
# ============================================================================

def _df_tramos(tramos: list[dict]) -> pd.DataFrame:
    filas = []
    for t in tramos:
        delante_dest = t["entorno_destino"].get("delante") or []
        primer_hito = delante_dest[0]["objeto"] if delante_dest else "—"
        filas.append({
            "#":             t["indice"],
            "Origen":        t["origen"]["tipo"],
            "Destino":       t["destino"]["tipo"],
            "Distancia (m)": t["distancia_metros"],
            "Tiempo (s)":    int(t["tiempo_estimado_s"]),
            "Waypoints":     len(t["waypoints_intermedios"]),
            "Check-ins":     ", ".join(f"{c['segundo']}s" for c in t["check_ins"]) or "—",
            "Al llegar verás": primer_hito,
        })
    return pd.DataFrame(filas)


def _df_entorno(entorno: dict) -> pd.DataFrame:
    """Una fila POR cada hito detectado en cada sector."""
    filas = []
    for sector in A.SECTORES:
        hitos = entorno.get(sector) or []
        if not hitos:
            filas.append({
                "Sector":        sector, "Objeto": "—",
                "Distancia (m)": "—",     "Ángulo (°)": "—",
                "Prioridad":     "—",     "Barrido":   "—",
            })
            continue
        for info in hitos:
            etiqueta = f"B{info['barrido']}"
            filas.append({
                "Sector":        sector,
                "Objeto":        info["objeto"],
                "Distancia (m)": f"{info['distancia_m']:.1f}",
                "Ángulo (°)":    f"{info['angulo_grados']:+.1f}",
                "Prioridad":     f"P{info['prioridad']}",
                "Barrido":       etiqueta,
            })
    return pd.DataFrame(filas)


def _df_vista(vista: dict) -> pd.DataFrame:
    """Vista del recorrido: una fila por hito persistente en cada sector."""
    filas = []
    for sector in A.SECTORES:
        hitos = vista.get(sector) or []
        if not hitos:
            filas.append({
                "Sector": sector, "Objeto": "—",
                "Distancia (m)": "—", "Persistencia": "—", "Prioridad": "—",
            })
            continue
        for info in hitos:
            d_min = info["distancia_min_m"]
            d_max = info["distancia_max_m"]
            rango = f"{d_min:.0f}–{d_max:.0f}" if d_min != d_max else f"{d_min:.0f}"
            filas.append({
                "Sector":        sector,
                "Objeto":        info["objeto"],
                "Distancia (m)": rango,
                "Persistencia":  f"{int(info['persistencia']*100)}%",
                "Prioridad":     f"P{info['prioridad']}",
            })
    return pd.DataFrame(filas)


@st.cache_data(show_spinner="Preparando malla de simulación...")
def _prerenderizar_frames_simulacion(path_mapa: str, path_ruta: str,
                                       n_celdas: int) -> list[bytes]:
    """Genera una lista de PNGs (uno por celda del camino) para la
    simulación. Cacheado para evitar regenerar matplotlib en cada paso."""
    grid     = _cargar_grid_desde_geojson(path_mapa)
    camino   = _cargar_camino_desde_geojson(path_ruta)
    corredor = _cargar_corredor_completo(path_ruta)
    frames: list[bytes] = []
    for i in range(n_celdas):
        fig = _pintar_zoom_checkpoint(grid, camino, i,
                                       corredor=corredor,
                                       radio_celdas=22, figsize=(9, 9))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        frames.append(buf.getvalue())
    return frames


# ============================================================================
#  MALLA INTERACTIVA  (Plotly, con clic)
# ============================================================================

def _pintar_malla_interactiva(grid: dict, camino: list, idx: int,
                               radio_celdas: int = 18, base=None) -> go.Figure:
    """Malla cuadriculada centrada en camino[idx], con:
       · cuadrícula de celdas (cada cuadrito = 2m × 2m)
       · los hitos del entorno coloreados por prioridad
       · la casilla actual y la siguiente (el segmento entre ellas = "0°")
       · los tres anillos de barrido B1/B2/B3
       · TODOS los hitos detectados en cada sector resaltados con un borde
         de color del sector y una etiqueta indicando el sector y el barrido
       · 6 cuñas de sector pintadas en colores tenues para ver dónde acaba
         cada uno
    """
    c = camino[idx]
    vx, vy = A.vector_movimiento(camino, idx)
    res = A.analizar_entorno(grid, camino, idx)

    fig = go.Figure()

    # Color de cada sector (mismo en todo el visor)
    color_sector = {
        "delante":            "#1565c0",   # azul fuerte
        "delante_derecha":    "#f9a825",   # ámbar (flank derecho)
        "delante_izquierda":  "#27ae60",   # verde (flank izquierdo)
        "derecha":            "#e3a44a",   # amarillo
        "izquierda":          "#2ecc71",   # verde claro
        "detras":             "#888888",   # gris
    }

    # ---- 1. Cuñas de sector (fondo tenue) ----
    # Para pintar cada cuña usamos atan2 absoluto. Convertimos los rangos
    # relativos al ángulo del vector de avance.
    ang_avance_abs = math.degrees(math.atan2(vy, vx))
    sector_rangos = {
        "delante":            A.SECTOR_DELANTE,
        "delante_derecha":    A.SECTOR_DELANTE_DERECHA,
        "delante_izquierda":  A.SECTOR_DELANTE_IZQUIERDA,
        "derecha":            A.SECTOR_DERECHA,
        "izquierda":          A.SECTOR_IZQUIERDA,
        # detrás: dos arcos (-180,-110) y (110,180) — los pintamos juntos
    }
    for nombre, (a_min, a_max) in sector_rangos.items():
        # SIGNO_DERECHA invierte el sentido en mundo real → en pantalla
        # con eje invertido el signo se vuelve a invertir, así que lo
        # aplicamos aquí explícitamente para que la cuña dibujada en
        # pantalla coincida con lo que el peatón llamaría su derecha.
        a1 = ang_avance_abs - a_min * A.SIGNO_DERECHA
        a2 = ang_avance_abs - a_max * A.SIGNO_DERECHA
        if a2 < a1: a1, a2 = a2, a1
        n_pts = 30
        thetas = [math.radians(a1 + (a2 - a1) * k / n_pts) for k in range(n_pts + 1)]
        r = A.RADIOS_M[-1] / A.CELL_SIZE_M
        xs = [c.col] + [c.col + r * math.cos(t) for t in thetas] + [c.col]
        ys = [c.fila] + [c.fila + r * math.sin(t) for t in thetas] + [c.fila]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            fill="toself",
            fillcolor=color_sector[nombre],
            opacity=0.16,
            line=dict(width=0),
            name=f"sector {nombre}",
            hoverinfo="skip",
            showlegend=True,
            legendgroup="sectores",
            legendgrouptitle=dict(text="Sectores"),
        ))

    # Sector "detras": dos arcos (uno por cada lado del peatón)
    for a_min, a_max in [(110, 180), (-180, -110)]:
        a1 = ang_avance_abs - a_min * A.SIGNO_DERECHA
        a2 = ang_avance_abs - a_max * A.SIGNO_DERECHA
        if a2 < a1: a1, a2 = a2, a1
        n_pts = 30
        thetas = [math.radians(a1 + (a2 - a1) * k / n_pts) for k in range(n_pts + 1)]
        r = A.RADIOS_M[-1] / A.CELL_SIZE_M
        xs = [c.col] + [c.col + r * math.cos(t) for t in thetas] + [c.col]
        ys = [c.fila] + [c.fila + r * math.sin(t) for t in thetas] + [c.fila]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", fill="toself",
            fillcolor=color_sector["detras"],
            opacity=0.05, line=dict(width=0),
            name="sector detras",
            hoverinfo="skip", showlegend=False,
            legendgroup="sectores",
        ))

    # ---- 2. Anillos de los tres barridos (B1, B2, B3) ----
    colores_barrido = ["#264653", "#264653", "#264653"]
    grosor_barrido = [2, 1.5, 1]
    nombre_barrido = [f"B1 {A.RADIOS_M[0]:.0f} m",
                      f"B2 {A.RADIOS_M[1]:.0f} m",
                      f"B3 {A.RADIOS_M[2]:.0f} m"]
    for radio_m, color, ancho, nombre in zip(A.RADIOS_M, colores_barrido,
                                              grosor_barrido, nombre_barrido):
        r_celdas = radio_m / A.CELL_SIZE_M
        theta = [i * math.pi / 60 for i in range(121)]
        fig.add_trace(go.Scatter(
            x=[c.col + r_celdas * math.cos(t) for t in theta],
            y=[c.fila + r_celdas * math.sin(t) for t in theta],
            mode="lines",
            line=dict(color=color, width=ancho, dash="dot"),
            name=nombre,
            hoverinfo="skip",
            showlegend=True,
            legendgroup="barridos",
            legendgrouptitle=dict(text="Barridos"),
        ))

    # ---- 3. Hitos del campus (capa de FONDO, todo el mapa) ----
    # Datos precalculados en _malla_base (no se recorren las 41k celdas en cada
    # render) y Scattergl (WebGL) para desplazamiento fluido. SIN borde: son el
    # fondo sobre el que destacan barridos, rombos y puntos.
    color_por_prioridad = {1: "#d94545", 2: "#e3a44a", 3: "#7fb069"}
    nombre_prioridad = {1: "P1 (cartel/escalera/rotonda)",
                        2: "P2 (edificio)",
                        3: "P3 (vegetación)"}
    if base is not None:
        capas, _idx_nom = base
    else:
        capas, _idx_nom = {}, {}
        for (col, fila), celda in grid.items():
            nom = (celda.nombre_objeto or "").strip()
            if not nom or nom.lower() == "camino":
                continue
            pri = celda.prioridad if celda.prioridad in (1, 2, 3) else 3
            capas.setdefault(pri, {"x": [], "y": [], "nom": []})
            capas[pri]["x"].append(col); capas[pri]["y"].append(fila)
            capas[pri]["nom"].append(nom)
            _idx_nom.setdefault(nom, []).append((col, fila))
    for pri in (1, 2, 3):
        cap = capas.get(pri)
        if not cap or not cap["x"]:
            continue
        fig.add_trace(go.Scattergl(
            x=cap["x"], y=cap["y"], mode="markers",
            marker=dict(symbol="square", color=color_por_prioridad[pri],
                        size=14, opacity=0.45, line=dict(width=0)),
            name=nombre_prioridad[pri],
            customdata=cap["nom"],
            hovertemplate="<b>%{customdata}</b><extra></extra>",
            legendgroup="prioridades",
            legendgrouptitle=dict(text="Hitos del campus"),
        ))

    # ---- 4. Resaltado de TODOS los hitos detectados por sector ----
    # Para cada sector, cogemos sus hitos y dibujamos un círculo grande
    # alrededor de la celda más cercana del hito (con el color del sector
    # y etiquetando con sector + barrido).
    abrev_sector = {
        "delante":           "DEL",
        "delante_derecha":   "DEL-DER",
        "delante_izquierda": "DEL-IZQ",
        "derecha":           "DER",
        "izquierda":         "IZQ",
        "detras":            "DET",
    }
    for sector, hitos in res["entorno"].items():
        if not hitos:
            continue
        for h in hitos:
            # Para localizar el centro de la entidad en el sector buscamos
            # la celda del grid que coincide con el nombre y está más cerca.
            best = None
            best_d = float('inf')
            _rdet = int(A.RADIOS_M[-1] / A.CELL_SIZE_M) + 3
            for (col, fila) in _idx_nom.get(h["objeto"], []):
                if abs(col - c.col) > _rdet or abs(fila - c.fila) > _rdet:
                    continue
                celda = grid.get((col, fila))
                if celda is None:
                    continue
                ang_check = A.angulo_relativo(c, celda, (vx, vy))
                if A.clasificar_sector(ang_check) != sector:
                    continue
                d = math.hypot(col - c.col, fila - c.fila)
                if d < best_d:
                    best_d = d
                    best = (col, fila)
            if best is None:
                continue
            etq = f"{abrev_sector[sector]} B{h['barrido']}"
            fig.add_trace(go.Scatter(
                x=[best[0]], y=[best[1]], mode="markers+text",
                marker=dict(symbol="diamond-open", size=22,
                            color=color_sector[sector],
                            line=dict(width=3, color=color_sector[sector])),
                text=[etq], textposition="top center",
                textfont=dict(size=9, color=color_sector[sector]),
                hovertemplate=(f"<b>{h['objeto']}</b><br>"
                               f"sector: {sector}<br>"
                               f"d = {h['distancia_m']:.1f} m<br>"
                               f"ang = {h['angulo_grados']:+.0f}°<br>"
                               f"barrido = B{h['barrido']}"
                               "<extra></extra>"),
                showlegend=False,
            ))

    # ---- 5. Casilla actual y siguiente ----
    fig.add_trace(go.Scatter(
        x=[c.col], y=[c.fila], mode="markers",
        marker=dict(symbol="circle", size=26, color="#264653",
                    line=dict(width=3, color="white")),
        name="casilla actual",
        hovertemplate=f"<b>{c.celda_id}</b><br>({c.col}, {c.fila})<extra></extra>",
        showlegend=True,
    ))
    if idx + 1 < len(camino):
        sig = camino[idx + 1]
        fig.add_trace(go.Scatter(
            x=[sig.col], y=[sig.fila], mode="markers",
            marker=dict(symbol="circle", size=20, color="#82c5dc",
                        line=dict(width=2, color="white")),
            name="siguiente casilla",
            hovertemplate=f"<b>{sig.celda_id}</b><br>"
                          f"siguiente del camino<extra></extra>",
            showlegend=True,
        ))
        # línea actual → siguiente (vector "0°")
        fig.add_trace(go.Scatter(
            x=[c.col, sig.col], y=[c.fila, sig.fila],
            mode="lines",
            line=dict(color="#264653", width=3),
            name="0° (avance)",
            hoverinfo="skip",
        ))

    # ---- 6. Camino entero (toda la ruta sombreada) ----
    fig.add_trace(go.Scatter(
        x=[w.col for w in camino], y=[w.fila for w in camino],
        mode="lines",
        line=dict(color="#cdd5e0", width=4),
        name="ruta completa",
        hoverinfo="skip",
        opacity=0.55,
    ))

    # ---- Layout ----
    fig.update_layout(
        title=dict(
            text=(f"Casilla actual: <b>{c.celda_id}</b>  ·  "
                  f"({c.col}, {c.fila})  ·  avance "
                  f"{res['angulo_avance_deg']:+.0f}°"),
            font=dict(size=13),
        ),
        xaxis=dict(
            title="col (oeste ← → este)",
            range=[c.col - radio_celdas - 1, c.col + radio_celdas + 1],
            constrain="domain",
            showgrid=True, gridcolor="#e0e4ec",
            zeroline=False,
            dtick=1,
        ),
        yaxis=dict(
            title="fila (sur ↓ ↑ norte)",
            range=[c.fila - radio_celdas - 1, c.fila + radio_celdas + 1],
            scaleanchor="x", scaleratio=1,
            constrain="domain",
            showgrid=True, gridcolor="#e0e4ec",
            zeroline=False,
            dtick=1,
        ),
        height=660,
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="#fafbfc",
        legend=dict(orientation="v", y=0.99, x=1.02,
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#cccccc", borderwidth=1,
                    groupclick="toggleitem"),
        clickmode="event+select",
    )
    return fig


# ============================================================================
#  RESALTADO DE PRIORIDADES EN INSTRUCCIONES
# ============================================================================

def _resaltar_prioridad(texto: str, hitos: list) -> str:
    """Envuelve los nombres de hitos en <span> con color según su prioridad.

    P1 (Alta) → azul fuerte + MAYÚSCULAS
    P2 (Media) → rojo
    P3 (Baja)  → verde
    """
    estilos = {
        1: ("color:#0d47a1;font-weight:bold;background:#bbdefb;"
            "border-radius:3px;padding:0 4px;", True),
        2: ("color:#b71c1c;font-weight:bold;background:#ffcdd2;"
            "border-radius:3px;padding:0 4px;", True),
        3: ("color:#1b5e20;font-weight:bold;background:#c8e6c9;"
            "border-radius:3px;padding:0 4px;", True),
    }
    # Ordenar de mayor a menor longitud para evitar sustituciones parciales
    for h in sorted(hitos, key=lambda x: len(x.get("nombre", "")), reverse=True):
        nombre = h.get("nombre", "").strip()
        pri    = h.get("prioridad", 3)
        if not nombre or pri not in estilos:
            continue
        estilo, uppercase = estilos[pri]
        display = nombre.upper() if uppercase else nombre.title()
        texto = texto.replace(nombre,
                              f'<span style="{estilo}">{display}</span>')
    return texto


# ============================================================================
#  HELPERS DE SIMULACIÓN GUIADA
# ============================================================================

def _render_chat(msgs: list):
    """Burbujas de chat: sistema a la izquierda, usuario a la derecha."""
    for m in (msgs or []):
        if m["tipo"] == "sistema":
            st.markdown(
                f'<div style="background:#e8f0fe;border-radius:12px 12px 12px 2px;'
                f'padding:10px 14px;margin:5px 0;max-width:88%;'
                f'font-size:0.91rem;color:#111111;">'
                f'<strong style="color:#1565c0;">Sistema</strong>&nbsp; {m["texto"]}'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="background:#e8f5e9;border-radius:12px 12px 2px 12px;'
                f'padding:10px 14px;margin:5px 0;max-width:88%;margin-left:12%;'
                f'font-size:0.91rem;color:#111111;text-align:right;">'
                f'<strong style="color:#2e7d32;">Tú</strong>&nbsp; {m["texto"]}'
                f'</div>',
                unsafe_allow_html=True,
            )


def _leyenda_prioridad():
    """Leyenda P1/P2/P3 con cápsulas de color (mismo estilo que la simulación).

    Refuerza visualmente la convención del proyecto: P1 carteles/rotondas/escaleras
    en azul, P2 edificios en rojo, P3 vegetación en verde.
    """
    st.markdown(
        '<div style="display:flex;gap:10px;align-items:center;padding:7px 12px;'
        'background:#1e293b;border-radius:8px;margin-bottom:8px;flex-wrap:wrap;">'
        '<span style="font-size:0.75rem;color:#94a3b8;font-weight:600;'
        'white-space:nowrap;">COLORES:</span>'
        '<span style="background:#bbdefb;color:#0d47a1;border-radius:4px;'
        'padding:2px 10px;font-size:0.75rem;font-weight:700;">'
        'P1 &mdash; Rotondas, carteles, escaleras</span>'
        '<span style="background:#ffcdd2;color:#b71c1c;border-radius:4px;'
        'padding:2px 10px;font-size:0.75rem;font-weight:700;">'
        'P2 &mdash; Edificios</span>'
        '<span style="background:#c8e6c9;color:#1b5e20;border-radius:4px;'
        'padding:2px 10px;font-size:0.75rem;font-weight:700;">'
        'P3 &mdash; Vegetación</span>'
        '</div>',
        unsafe_allow_html=True,
    )


def _render_instruccion_cards(inst: dict, hitos: list):
    """Tres tarjetas ➊➋➌ con resaltado de prioridad."""
    _h = hitos or []
    st.markdown(
        f'<div style="background:#ffffff;border-left:5px solid #1565c0;'
        f'border-radius:7px;padding:12px 16px;margin:8px 0;font-size:0.95rem;">'
        f'<strong style="color:#1565c0;">Desde donde estás verás</strong><br>'
        f'<span style="color:#111111;line-height:1.7;">'
        f'{_resaltar_prioridad(inst["parte1"], _h)}</span></div>'
        f'<div style="background:#ffffff;border-left:5px solid #2e7d32;'
        f'border-radius:7px;padding:12px 16px;margin:8px 0;font-size:0.95rem;">'
        f'<strong style="color:#2e7d32;">Mientras avanzas</strong><br>'
        f'<span style="color:#111111;line-height:1.7;">'
        f'{_resaltar_prioridad(inst["parte2"], _h)}</span></div>'
        f'<div style="background:#ffffff;border-left:5px solid #e65100;'
        f'border-radius:7px;padding:12px 16px;margin:8px 0;font-size:0.95rem;">'
        f'<strong style="color:#e65100;">Al llegar tendrás</strong><br>'
        f'<span style="color:#111111;line-height:1.7;">'
        f'{_resaltar_prioridad(inst["parte3"], _h)}</span></div>',
        unsafe_allow_html=True,
    )


@st.fragment
def _sim_fragment(path_mapa: str, path_ruta: str,
                   instrucciones_f: list, tramos_f: list):
    """Simulación guiada completa.
    Usa st.rerun(scope='fragment') para animar sólo este bloque,
    sin recargar toda la página (sin el parpadeo gris)."""
    _camino   = _cargar_camino_desde_geojson(path_ruta)
    _n        = len(_camino)
    _frames_sim = _prerenderizar_frames_simulacion(path_mapa, path_ruta, _n)

    for _k, _v in [("sim_fase", 0), ("sim_celda", 0),
                    ("sim_animando", False), ("sim_mensajes", [])]:
        if _k not in st.session_state:
            st.session_state[_k] = _v

    _fase  = st.session_state.sim_fase
    _celda = st.session_state.sim_celda
    _anim  = st.session_state.sim_animando

    def _add(tipo, texto):
        st.session_state.sim_mensajes.append({"tipo": tipo, "texto": texto})

    def _tramo_idx(cel):
        _idx = 0
        for _ti, _t in enumerate(tramos_f):
            _ts = next((i for i, c in enumerate(_camino)
                        if c.celda_id == _t["origen"]["celda_id"]), 0)
            if cel >= _ts:
                _idx = _ti
        return _idx

    def _inst_y_hitos(cel):
        ti   = _tramo_idx(cel)
        inst = instrucciones_f[ti]
        hits = (inst.get("_inventario") or {}).get("hitos") or []
        return inst, hits, ti

    _leyenda_sim = _leyenda_prioridad  # alias por compatibilidad con el fragment

    _SIM_RADIO = 22   # celdas — muestra B3 completo (40 m = 20 celdas)
    _SIM_FIG   = (9, 9)

    # ── IDLE ──────────────────────────────────────────────────────────────────
    if _fase == 0:
        st.markdown(
            '<div style="background:#f0f4fa;border-radius:14px;padding:36px;'
            'text-align:center;margin:24px 0;">'
            '<h3 style="color:#1565c0;margin-top:0;">Simulación de guiado</h3>'
            '<p style="color:#333;font-size:1.02rem;max-width:480px;margin:0 auto;">'
            'Pulsa <strong>Iniciar</strong> para ver cómo el sistema guía a un usuario '
            'por el Campus EITE: mensajes de navegación, instrucciones paso a paso '
            'y malla actualizada en cada casilla.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("▶ Iniciar simulación", type="primary", key="sim_btn_start"):
            _add("sistema",
                 "Navegación iniciada. Bienvenido a la navegación semántica del campus de Tafira. "
                 "Te guiaré desde la entrada hasta tu destino.")
            _inst0, _h0, _ti0 = _inst_y_hitos(0)
            _add("sistema",
                 f"<strong>Tramo 1 de {len(instrucciones_f)}:</strong> "
                 f"{_inst0['instruccion_completa']}")
            st.session_state.sim_fase  = 1
            st.session_state.sim_celda = 0
            st.rerun(scope="fragment")

    # ── INSTRUCCIÓN INICIAL ────────────────────────────────────────────────────
    elif _fase == 1:
        _inst1, _h1, _ = _inst_y_hitos(0)
        _sl, _sr = st.columns([3, 2])
        with _sl:
            _leyenda_sim()
            _render_instruccion_cards(_inst1, _h1)
            st.image(_frames_sim[0], width=1000)
        with _sr:
            _render_chat(st.session_state.sim_mensajes)
            st.markdown("---")
            if st.button("He leído las instrucciones, voy a caminar",
                         type="primary", key="sim_btn_ok1"):
                _add("usuario", "Instrucciones recibidas. Comienzo a caminar.")
                st.session_state.sim_fase     = 2
                st.session_state.sim_animando = True
                st.rerun(scope="fragment")

    # ── CAMINANDO ──────────────────────────────────────────────────────────────
    elif _fase == 2:
        _inst2, _h2, _ti2 = _inst_y_hitos(_celda)
        _vl = st.select_slider("Velocidad de simulación",
                               ["Lenta", "Normal", "Rápida"],
                               value="Normal", key="anim_vel_frag")
        _delay = {"Lenta": 1.2, "Normal": 0.65, "Rápida": 0.3}[_vl]

        _sl, _sr = st.columns([3, 2])
        with _sl:
            _leyenda_sim()
            _render_instruccion_cards(_inst2, _h2)
            st.progress(
                _celda / max(_n - 1, 1),
                text=f"Casilla {_celda + 1}/{_n} · Tramo {_ti2 + 1}/{len(instrucciones_f)}",
            )
        
            st.image(_frames_sim[_celda], width=1000)
        with _sr:
            _render_chat(st.session_state.sim_mensajes)
            st.markdown("---")
            _bc1, _bc2 = st.columns(2)
            with _bc1:
                if _anim:
                    if st.button("⏸ Pausar", key="sim_btn_pausar"):
                        st.session_state.sim_animando = False
                        st.rerun(scope="fragment")
                else:
                    if st.button("▶ Continuar", type="primary",
                                 key="sim_btn_reanudar"):
                        st.session_state.sim_animando = True
                        st.rerun(scope="fragment")
            with _bc2:
                if st.button("↩ Reiniciar", key="sim_btn_reset2"):
                    st.session_state.update(sim_fase=0, sim_celda=0,
                                            sim_animando=False, sim_mensajes=[])
                    st.rerun(scope="fragment")

        if _anim:
            if _celda < _n - 1:
                _next = _camino[_celda + 1]
                time.sleep(_delay)
                st.session_state.sim_celda = _celda + 1
                if _next.es_final:
                    _add("sistema",
                         "Has llegado a tu destino final. "
                         "Navegación completada con éxito.")
                    st.session_state.sim_animando = False
                    st.session_state.sim_fase     = 4
                elif _next.numero_checkpoint is not None:
                    _cp = _next.numero_checkpoint
                    _inst_cp, _, _ti_cp = _inst_y_hitos(_celda + 1)
                    _add("sistema",
                         f"Punto de control {_cp} alcanzado. Nueva instrucción lista.")
                    _add("sistema",
                         f"<strong>Tramo {_ti_cp + 1}/{len(instrucciones_f)}:</strong> "
                         f"{_inst_cp['instruccion_completa']}")
                    st.session_state.sim_animando = False
                    st.session_state.sim_fase     = 3
                st.rerun(scope="fragment")
            else:
                _add("sistema", "Navegación completada.")
                st.session_state.sim_animando = False
                st.session_state.sim_fase     = 4
                st.rerun(scope="fragment")

    # ── EN CHECKPOINT ──────────────────────────────────────────────────────────
    elif _fase == 3:
        _inst3, _h3, _ = _inst_y_hitos(_celda)
        _sl, _sr = st.columns([3, 2])
        with _sl:
            _leyenda_sim()
            _render_instruccion_cards(_inst3, _h3)
            st.image(_frames_sim[_celda], width=1000)
        with _sr:
            _render_chat(st.session_state.sim_mensajes)
            st.markdown("---")
            _b3a, _b3b = st.columns([3, 2])
            with _b3a:
                if st.button("Entendido, continúo caminando",
                             type="primary", key="sim_btn_continuar"):
                    _add("usuario",
                         "Nueva instrucción recibida. Continúo caminando.")
                    st.session_state.sim_fase     = 2
                    st.session_state.sim_animando = True
                    st.rerun(scope="fragment")
            with _b3b:
                if st.button("↩ Reiniciar", key="sim_btn_reset3"):
                    st.session_state.update(sim_fase=0, sim_celda=0,
                                            sim_animando=False, sim_mensajes=[])
                    st.rerun(scope="fragment")

    # ── COMPLETADO ─────────────────────────────────────────────────────────────
    elif _fase == 4:
        _sl, _sr = st.columns([3, 2])
        with _sl:
            st.image(_frames_sim[_celda], width=1000)
        with _sr:
            _render_chat(st.session_state.sim_mensajes)
            st.markdown("---")
            st.success(
                "Simulación completada. El usuario ha llegado a su destino.")
            st.balloons()
            if st.button("Nueva simulación", type="primary",
                         key="sim_btn_nueva"):
                st.session_state.update(sim_fase=0, sim_celda=0,
                                        sim_animando=False, sim_mensajes=[])
                st.rerun(scope="fragment")


# ============================================================================
#  INTERFAZ
# ============================================================================

st.title("Navegación semántica EITE")

# --- Sidebar: rutas a los GeoJSON
with st.sidebar:
    st.header("Datos")
    path_mapa = st.text_input(
        "Mapa.geojson",
        value=r"C:\Users\carlo\OneDrive\Escritorio\proyectos\nav-elite\Mapa.geojson",
        help="Ruta absoluta al Mapa.geojson actual.",
    )
    path_ruta = st.text_input(
        "Ruta.geojson",
        value=r"C:\Users\carlo\OneDrive\Escritorio\proyectos\nav-elite\Ruta.geojson",
        help="Ruta absoluta al Ruta.geojson actual.",
    )

    st.markdown("---")
    st.header("Parámetros del analizador")

    velocidad = st.slider("Velocidad de caminata (m/s)", 0.5, 1.5,
                          float(A.VELOCIDAD_M_S), 0.1)
    intervalo = st.slider("Check-in cada N segundos", 15, 60,
                          int(A.INTERVALO_CHECK_IN_S), 5)
    umbral    = st.slider("Umbral de aviso por tramo (s)", 30, 120,
                          int(A.TIEMPO_TRAMO_MAX_S), 5)

    bloqueo = st.toggle(
        "Bloqueo visual por obstáculos",
        value=A.BLOQUEO_VISUAL_ACTIVO,
        help="Si está activo: cuando entre el peatón y un hito hay un edificio "
             "(es_obstaculo=1) entre medias, ese hito se considera oculto y no "
             "aparece en los barridos. Más realista pero requiere que es_obstaculo "
             "esté bien marcado en QGIS.",
    )

    st.markdown("---")
    st.header("LLM (Groq)")
    usar_llm = st.toggle(
        "Mejorar instrucciones con LLM",
        value=False,
        help="Usa la API de Groq para refinar las instrucciones de navegación. "
             "Requiere groq_keys.json en el mismo directorio que los GeoJSON.",
    )
    _groq_keys_json = ""
    if usar_llm:
        _groq_keys_path = Path(path_mapa).parent / "groq_keys.json"
        if _groq_keys_path.exists():
            try:
                _raw = json.loads(_groq_keys_path.read_text(encoding="utf-8"))
                _keys = _raw.get("keys", [])
                _idx  = _raw.get("current_index", 0) % max(len(_keys), 1)
                _keys_rotadas = _keys[_idx:] + _keys[:_idx]
                _groq_keys_json = json.dumps(_keys_rotadas)
                st.success(f"{len(_keys_rotadas)} clave(s) Groq cargadas.")
            except Exception as e:
                st.error(f"Error leyendo groq_keys.json: {e}")
                usar_llm = False
        else:
            st.warning("No se encontró groq_keys.json junto al Mapa.geojson.")
            usar_llm = False

    umbral_2do = st.slider(
        "Umbral para 2º macro-sector (%)",
        min_value=20, max_value=80, value=40, step=5,
        help="Cuando una entidad ocupa varios macro-sectores, aparece en el "
             "segundo si tiene al menos este % de las celdas del primero. "
             "Bajar el umbral = más entidades aparecen en 2 sectores. "
             "Subirlo = sólo se duplican las que envuelven mucho al peatón.",
    )

    st.markdown("---")
    st.caption(f"Tamaño de celda: {A.CELL_SIZE_M} m  ·  "
               f"Radios: {A.RADIOS_M} m")

# Aplicar parámetros (afectan al módulo importado)
A.VELOCIDAD_M_S         = velocidad
A.INTERVALO_CHECK_IN_S  = intervalo
A.TIEMPO_TRAMO_MAX_S    = umbral
A.BLOQUEO_VISUAL_ACTIVO = bloqueo

# --- Carga
if not Path(path_mapa).exists() or not Path(path_ruta).exists():
    st.error("No encuentro alguno de los archivos GeoJSON. Comprueba las rutas en la sidebar.")
    st.stop()

with st.spinner("Cargando GeoJSON..."):
    grid     = _cargar_grid_desde_geojson(path_mapa)
    camino   = _cargar_camino_desde_geojson(path_ruta)
    corredor = _cargar_corredor_completo(path_ruta)
    tramos        = _construir_tramos_cache(path_mapa, path_ruta,
                                             velocidad, intervalo, umbral, bloqueo)
    instrucciones = _generar_instrucciones_cache(
        path_mapa, path_ruta,
        groq_keys_json=_groq_keys_json,
        usar_llm=usar_llm,
    )

    # Mapeo celda_id → índice de tramo (1-based). Sirve para detectar
    # saltos de checkpoint: cuando se localiza al usuario en una zona,
    # miramos el tramo máximo entre sus celdas y lo comparamos con el
    # tramo activo. Caso 3 del Cap 7 (salto de checkpoints).
    _celda_a_tramo: dict[str, int] = {}
    for _ti, _t in enumerate(tramos):
        _ori = next((i for i, c in enumerate(camino)
                     if c.celda_id == _t["origen"]["celda_id"]), None)
        _dst = next((i for i, c in enumerate(camino)
                     if c.celda_id == _t["destino"]["celda_id"]), None)
        if _ori is None or _dst is None:
            continue
        for _i in range(_ori, _dst + 1):
            _celda_a_tramo[camino[_i].celda_id] = _ti + 1

# --- Resumen global
total_m = sum(t["distancia_metros"] for t in tramos)
total_s = sum(t["tiempo_estimado_s"] for t in tramos)
n_cps   = sum(1 for c in camino if c.numero_checkpoint is not None)
n_largos = sum(1 for t in tramos if t["supera_umbral"])

# --- Sidebar: Estado del sistema (mini-card de ruta + 4 checks)
with st.sidebar:
    st.markdown("---")
    st.header("Estado del sistema")

    st.markdown(
        f"""
<div style="background:#1e293b;border-radius:8px;padding:10px 12px;margin-bottom:10px;">
  <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#cbd5e1;">
    <span>Distancia</span><span style="color:#fff;font-weight:600;">{total_m:.0f} m</span>
  </div>
  <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#cbd5e1;">
    <span>Tiempo estimado</span><span style="color:#fff;font-weight:600;">{total_s/60:.1f} min</span>
  </div>
  <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#cbd5e1;">
    <span>Checkpoints</span><span style="color:#fff;font-weight:600;">{n_cps}</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    _est = _estado_sistema()
    _emoji = {
        "on":      "<span class='ne-dot ne-dot-green'></span>",
        "off":     "<span class='ne-dot' style='background:#c62828'></span>",
        "partial": "<span class='ne-dot' style='background:#e6a700'></span>",
    }
    for _nombre, _clave in [
        ("n8n",            "n8n"),
        ("Neo4j",          "neo4j"),
        ("LM Studio",      "lm_studio"),
        ("Descripciones",  "descripciones"),
        ("Embeddings",     "embeddings"),
    ]:
        _st, _detalle = _est[_clave]
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;"
            f"font-size:0.82rem;padding:2px 0;'>"
            f"<span>{_emoji[_st]} {_nombre}</span>"
            f"<span style='color:#94a3b8;font-size:0.75rem;'>{_detalle}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

# --- Tabs
tab_nav, tab_mapa, tab_malla, tab_trazas, tab_sim = st.tabs([
    "Navegación",
    "Mapa",
    "Malla interactiva",
    "Trazas de movimiento",
    "Simulación",
])

# ----- Tab NAVEGACIÓN
with tab_nav:
    st.subheader("Navegación asistida por IA")

    # --- Estado persistente de la sesión de navegación ---
    def _nav_reset():
        st.session_state.nav_estado            = "idle"
        st.session_state.nav_sesion_id         = None
        st.session_state.nav_tramo             = 1
        st.session_state.nav_inst              = {}
        st.session_state.nav_ctx               = N8N.contexto_vacio()
        st.session_state.nav_mensajes          = []
        st.session_state.nav_sesion            = None
        st.session_state.nav_foto_recuperacion = None
        st.session_state.nav_reor_dir          = None
        st.session_state.nav_reor_arrow        = False
        st.session_state.nav_inicio_ts         = None
        st.session_state.nav_avance_ts         = None

    for k in ("nav_estado", "nav_sesion_id", "nav_tramo", "nav_inst",
              "nav_ctx", "nav_mensajes", "nav_sesion", "nav_foto_recuperacion"):
        if k not in st.session_state:
            _nav_reset()
            break
    for k in ("nav_reor_dir", "nav_reor_arrow"):
        if k not in st.session_state:
            st.session_state[k] = None if k == "nav_reor_dir" else False
    for k in ("nav_inicio_ts", "nav_avance_ts"):
        if k not in st.session_state:
            st.session_state[k] = None
    if "nav_caso_validacion" not in st.session_state:
        st.session_state.nav_caso_validacion = 1

    estado = st.session_state.nav_estado

    # --- Helper: registrar veredicto humano sobre la última respuesta del
    # sistema (botones de validación del Cap 7). Cada clic deja dos rastros:
    #   1. Una línea ">>> EVAL …" en nav_elite.log (intercalada con los
    #      marcadores SEND/RESP de cliente_n8n) para reconstruir la sesión.
    #   2. Una fila estructurada en logs/validacion_cap7.csv con columnas:
    #      timestamp_utc;caso;tramo;tiempo_respuesta_ms;veredicto
    #      Esta segunda salida es la que alimenta el resumen del Cap 7.
    def _log_validacion(resultado: str, nota: str = "") -> None:
        from datetime import datetime, timezone
        ts        = datetime.now(timezone.utc).isoformat(timespec="seconds")
        tramo     = st.session_state.get("nav_tramo", "?")
        caso      = st.session_state.get("nav_caso_validacion", 1)
        ms        = st.session_state.get("nav_last_response_ms")
        ms_txt    = f"{int(ms)}" if isinstance(ms, (int, float)) else ""

        # 1. Marcador en el log general
        linea = (f"{ts} >>> EVAL {resultado} caso={caso} "
                 f"tramo={tramo} t_ms={ms_txt}\n")
        with open(_PROJ_DIR / "nav_elite.log", "a", encoding="utf-8") as f:
            f.write(linea)

        # 2. CSV estructurado para agregar
        csv_path = _PROJ_DIR / "logs" / "validacion_cap7.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists()
        with open(csv_path, "a", encoding="utf-8") as f:
            if write_header:
                f.write("timestamp_utc;caso;tramo;"
                        "tiempo_respuesta_ms;veredicto\n")
            f.write(f"{ts};{caso};{tramo};{ms_txt};{resultado}\n")

    # --- Helper: cronómetro para la última respuesta del sistema.
    # Guarda los milisegundos transcurridos desde `t0` en
    # st.session_state.nav_last_response_ms, que _log_validacion luego
    # emparejará con el veredicto del usuario.
    def _set_resp_ms(t0: float) -> None:
        import time as _time
        st.session_state.nav_last_response_ms = (_time.perf_counter() - t0) * 1000.0

    # --- Helper: añadir mensaje al historial visual y a la sesión ---
    def _msg(rol: str, texto: str, tipo: str = "normal",
             replace_tipo: str = None, foto: str = None,
             fotos_360: dict = None, dir_ruta: str = "",
             extra: dict = None):
        if replace_tipo:
            st.session_state.nav_mensajes = [
                m for m in st.session_state.nav_mensajes if m.get("tipo") != replace_tipo
            ]
        entry = {"rol": rol, "texto": texto, "tipo": tipo}
        if foto:
            entry["foto"] = foto
        if fotos_360:
            entry["fotos_360"] = fotos_360
            entry["dir_ruta"]  = dir_ruta
        if extra:
            entry.update(extra)
        st.session_state.nav_mensajes.append(entry)
        if st.session_state.nav_sesion:
            st.session_state.nav_sesion.agregar_mensaje(rol, texto)
            st.session_state.nav_sesion.guardar()

    # --- Helper: procesar respuesta de n8n y actualizar session_state ---
    def _procesar_respuesta_n8n(resp: dict):
        if not resp.get("ok"):
            st.session_state.nav_mensajes.append({
                "rol": "sistema",
                "texto": f"Error: {resp.get('error', 'respuesta inesperada de n8n')}",
                "tipo": "fuera_ruta",
            })
            return

        accion = resp.get("accion")
        st.session_state.nav_ctx = N8N.actualizar_contexto(st.session_state.nav_ctx, resp)

        if accion == "localizado":
            waypoint = resp.get("waypoint_id", "")
            st.session_state.nav_mensajes.append({
                "rol": "sistema",
                "texto": (f"Te he localizado: estás en el punto <strong>{waypoint}</strong>. "
                          "Retoma la instrucción del tramo actual."),
                "tipo": "localizado",
            })
            if st.session_state.nav_sesion:
                st.session_state.nav_sesion.confirmar_waypoint(waypoint)
                st.session_state.nav_sesion.set_situacion("en_ruta")
                st.session_state.nav_sesion.guardar()
            st.session_state.nav_estado = "navegando"

        elif accion == "pregunta":
            pregunta = resp.get("pregunta", "")
            st.session_state.nav_mensajes.append({
                "rol": "sistema", "texto": pregunta, "tipo": "pregunta"
            })
            if st.session_state.nav_sesion:
                st.session_state.nav_sesion.agregar_mensaje("sistema", pregunta)
                st.session_state.nav_sesion.actualizar_candidatos(resp.get("candidatos", []))
                st.session_state.nav_sesion.guardar()
            st.session_state.nav_estado = "localizando"

        elif accion == "fuera_de_ruta":
            mensaje = resp.get("mensaje", "No encuentro tu posición. Vuelve sobre tus pasos.")
            st.session_state.nav_mensajes.append({
                "rol": "sistema", "texto": mensaje, "tipo": "fuera_ruta"
            })
            if st.session_state.nav_sesion:
                st.session_state.nav_sesion.set_situacion("fuera_de_ruta")
                st.session_state.nav_sesion.guardar()
            st.session_state.nav_estado = "localizando"

        elif accion == "instruccion":
            # Los hitos para resaltar prioridades NO llegan por n8n (solo
            # parte1/parte2/parte3). Los sacamos del catálogo local de
            # instrucciones generado al cargar el visor, indexando por tramo.
            _tramo_idx = resp.get("tramo", st.session_state.nav_tramo) or 1
            _hits = []
            if isinstance(instrucciones, list) and 1 <= _tramo_idx <= len(instrucciones):
                _hits = ((instrucciones[_tramo_idx - 1].get("_inventario") or {})
                         .get("hitos") or [])
            _msg("sistema", "", tipo="instruccion", replace_tipo="instruccion",
                 extra={
                     "parte1": resp.get("parte1", ""),
                     "parte2": resp.get("parte2", ""),
                     "parte3": resp.get("parte3", ""),
                     "hitos":  _hits,
                 })
            st.session_state.nav_inst   = resp
            st.session_state.nav_tramo  = _tramo_idx
            st.session_state.nav_estado = "navegando"

    # --- Helper: procesar foto de localización (foto → CLIP → recovery_sweep) ---
    def _procesar_foto_localizacion(foto_file):
        import time as _time
        from PIL import Image as _PIL
        img = _PIL.open(foto_file).convert("RGB")
        _t0 = _time.perf_counter()

        with st.spinner("Localizando por foto…"):
            try:
                loc = _get_localizador()
            except Exception as e:
                _msg("sistema", f"Error al cargar el modelo de localización: {e}", tipo="fuera_ruta")
                st.session_state.nav_estado = "navegando"
                _set_resp_ms(_t0)
                return

            resultado = loc.localizar(img)

        if not resultado["ok"]:
            _msg("sistema",
                 f"No pude localizarte: {resultado.get('error', '?')}",
                 tipo="fuera_ruta")
            st.session_state.nav_estado = "navegando"
            _set_resp_ms(_t0)
            return

        zona_id        = resultado.get("zona_id", "")
        celdas_zona    = resultado.get("celdas", [])
        celda_centroide = resultado.get("celda_centroide") or resultado.get("celda_id", "")
        similitud      = resultado["similitud_clip"]
        es_ruta_zona   = resultado.get("es_ruta_zona", resultado.get("es_ruta", 0))
        n_celdas_ruta  = resultado.get("n_celdas_ruta", 0)
        idx_json       = _cargar_fotos_index()

        if es_ruta_zona:
            # Detectar tramo máximo entre las celdas de la zona localizada.
            # Si > tramo activo → Caso 3 (salto de checkpoints): el usuario
            # ya está N tramos por delante.
            tramos_zona = [_celda_a_tramo[c] for c in celdas_zona
                           if c in _celda_a_tramo]
            tramo_max_zona = max(tramos_zona) if tramos_zona else None
            tramo_actual = st.session_state.get("nav_tramo", 1)
            n_tramos_total = len(instrucciones) if isinstance(instrucciones, list) else 9

            st.session_state.nav_ctx = N8N.contexto_vacio()
            if st.session_state.nav_sesion:
                st.session_state.nav_sesion.set_situacion("en_ruta")
                st.session_state.nav_sesion.guardar()

            if tramo_max_zona and tramo_max_zona > tramo_actual:
                # CASO 3 — Salto de checkpoints.
                with st.spinner(f"Actualizando guía al tramo {tramo_max_zona}…"):
                    resp = N8N.checkpoint_superado(
                        st.session_state.nav_sesion_id,
                        tramo_max_zona,
                        st.session_state.nav_ctx,
                    )
                if resp.get("ok"):
                    st.session_state.nav_tramo = tramo_max_zona
                    st.session_state.nav_inst  = resp
                    st.session_state.nav_ctx   = N8N.actualizar_contexto(
                        st.session_state.nav_ctx, resp
                    )
                    if st.session_state.nav_sesion:
                        for _ti in range(tramo_actual, tramo_max_zona):
                            _cp = f"CP{_ti}"
                            st.session_state.nav_sesion.superar_checkpoint(_cp)
                    _hits = []
                    if isinstance(instrucciones, list) and 1 <= tramo_max_zona <= len(instrucciones):
                        _hits = ((instrucciones[tramo_max_zona - 1].get("_inventario") or {})
                                 .get("hitos") or [])
                    # Reemplazar tarjetas con la nueva instrucción
                    _msg("sistema", "", tipo="instruccion", replace_tipo="instruccion",
                         extra={
                             "parte1": resp.get("parte1", ""),
                             "parte2": resp.get("parte2", ""),
                             "parte3": resp.get("parte3", ""),
                             "hitos":  _hits,
                         })
                    _msg("sistema",
                         f"<strong>Saltaste {tramo_max_zona - tramo_actual} "
                         f"checkpoint(s).</strong> Ahora estás en el tramo "
                         f"{tramo_max_zona} de {n_tramos_total} (zona "
                         f"<code>{zona_id}</code>, similitud {similitud:.0%}). "
                         f"Aquí tienes la instrucción desde tu posición actual.",
                         tipo="localizado", replace_tipo="localizado")
                else:
                    _msg("sistema",
                         f"Detecté que estás en el tramo {tramo_max_zona} "
                         f"pero no pude actualizar la guía. Continúa con la "
                         f"instrucción actual.",
                         tipo="localizado", replace_tipo="localizado")
            else:
                # CASO 2 — Misma posición esperada del tramo activo.
                _msg("sistema",
                     f"<strong>Estás actualmente en la ruta</strong>, sigue "
                     f"en esta dirección (zona <code>{zona_id}</code>, "
                     f"similitud {similitud:.0%}).",
                     tipo="localizado", replace_tipo="localizado")
            st.session_state.nav_estado = "navegando"
        else:
            # CASO 2 — Fuera de ruta, activar plan de reorientación
            with st.spinner("Calculando camino de regreso…"):
                sweep = loc.recovery_sweep(zona_id, idx_json)
            if sweep["ok"]:
                nombres_es = {"N": "norte", "E": "este",
                              "S": "sur",   "W": "oeste"}
                dirs_mirar = sweep.get("dirs_para_mirar") or [sweep["dir_ruta"]]
                if len(dirs_mirar) == 2:
                    dir_es_txt = (f"entre el {nombres_es.get(dirs_mirar[0], dirs_mirar[0])} "
                                  f"y el {nombres_es.get(dirs_mirar[1], dirs_mirar[1])}")
                else:
                    dir_es_txt = nombres_es.get(dirs_mirar[0], dirs_mirar[0])
                texto = (
                    f"Estás a <strong>{sweep['dist_ruta_m']:.0f} m</strong> de la ruta "
                    f"(zona {zona_id}, {len(celdas_zona)} celdas, "
                    f"similitud {similitud:.0%}). "
                    f"La ruta está hacia el <strong>{dir_es_txt}</strong>. "
                    f"Mira el panel para ver dónde reengancharte y qué encontrarás al llegar."
                )
                # Notificar a n8n que el usuario está fuera de ruta
                if st.session_state.get("nav_sesion_id"):
                    N8N.input_usuario(
                        sesion_id=st.session_state.nav_sesion_id,
                        texto=f"[foto] Localizado fuera de ruta en zona {zona_id} "
                              f"(centroide {celda_centroide}), "
                              f"a {sweep['dist_ruta_m']:.0f} m hacia el {dir_es_txt}.",
                        contexto=st.session_state.nav_ctx,
                    )
                # Al entrar en modo reorientación, eliminamos las tarjetas
                # del tramo (instrucción ➊➋➌) del chat: no aportan información
                # útil mientras el usuario está fuera de ruta.
                st.session_state.nav_mensajes = [
                    m for m in st.session_state.nav_mensajes
                    if m.get("tipo") not in ("instruccion",)
                ]
                _msg("sistema", texto, tipo="fuera_ruta",
                     fotos_360=sweep.get("fotos_360"),
                     dir_ruta=sweep.get("dir_ruta", ""),
                     extra={
                         "zona_id":              zona_id,
                         "celdas_zona":          celdas_zona,
                         "celda_centroide":      celda_centroide,
                         "bearing_grados":       sweep.get("bearing_grados"),
                         "dirs_para_mirar":      sweep.get("dirs_para_mirar") or [],
                         "celda_ruta_col":       sweep.get("celda_ruta_col"),
                         "celda_ruta_fila":      sweep.get("celda_ruta_fila"),
                         "waypoints_siguientes": sweep.get("waypoints_siguientes") or [],
                         "fotos_destino":        sweep.get("fotos_destino") or {},
                         "descripcion_origen":   sweep.get("descripcion", ""),
                         "descripcion_destino":  sweep.get("descripcion_destino", ""),
                         "dist_ruta_m":          sweep.get("dist_ruta_m"),
                     })
            else:
                _msg("sistema",
                     "Localizado, pero no pude calcular la ruta de regreso. "
                     "Intenta volver sobre tus pasos.",
                     tipo="fuera_ruta")
            # Caso 2: pantalla aparte de reorientación (no la pantalla
            # normal de navegación).
            st.session_state.nav_estado = "reorientando"

        # Cerrar el cronómetro de la respuesta (DINOv2 + Groq + sweep
        # cuando aplique). El veredicto que el usuario marque después lo
        # emparejará con este tiempo.
        _set_resp_ms(_t0)

    # --- Helper: panel interactivo de reorientación 360° ---
    @st.fragment
    def _panel_reorientacion():
        """Busca el último mensaje con fotos_360 y renderiza el panel interactivo.

        Está decorado como fragment para que pulsar 'Reoriéntame' actualice
        solo el panel (malla + flecha + galería) sin recargar la página entera.
        """
        msg = next((m for m in reversed(st.session_state.nav_mensajes)
                    if m.get("fotos_360")), None)
        if not msg:
            return

        fotos_360 = msg["fotos_360"]
        dir_ruta  = msg.get("dir_ruta", "")

        # Nuevos campos (pueden no existir si el mensaje es de una sesión previa)
        dirs_para_mirar      = msg.get("dirs_para_mirar") or []
        bearing_grados       = msg.get("bearing_grados")
        wp_destino_col       = msg.get("celda_ruta_col")
        wp_destino_fila      = msg.get("celda_ruta_fila")
        waypoints_siguientes = msg.get("waypoints_siguientes") or []
        fotos_destino        = msg.get("fotos_destino") or {}
        descripcion_origen   = msg.get("descripcion_origen", "")
        descripcion_destino  = msg.get("descripcion_destino", "")
        dist_ruta_m          = msg.get("dist_ruta_m")
        # Campos zona-céntricos (catálogo Street View)
        zona_id          = msg.get("zona_id", "")
        celdas_zona      = msg.get("celdas_zona") or []
        celda_centroide  = msg.get("celda_centroide", "")

        # Posición del usuario en el grid: usar la celda centroide de la zona
        col_u, fila_u, celda_id = None, None, celda_centroide
        if celda_centroide:
            col_u, fila_u = _col_fila_de_celda_id(celda_centroide)
        # Fallback al nombre del fichero (compat con mensajes antiguos)
        if col_u is None:
            for _d in ("N", "E", "S", "W"):
                _fname = fotos_360.get(_d, "")
                if _fname:
                    _stem = Path(_fname).stem
                    _parts = _stem.rsplit("_", 1)
                    if len(_parts) == 2:
                        _cid = _parts[0]
                        _c, _f = _col_fila_de_celda_id(_cid)
                        if _c is not None:
                            col_u, fila_u, celda_id = _c, _f, _cid
                            break

        # Info de diagnóstico de la zona
        _tfg_celda = zona_id or "?"
        _dist_m    = f"{len(celdas_zona)} celdas" if celdas_zona else "?"

        etiquetas = {"N": "Norte ↑", "E": "Este →", "S": "Sur ↓", "W": "← Oeste"}
        nombres_es = {"N": "norte", "E": "este", "S": "sur", "W": "oeste"}
        show_arrow = st.session_state.nav_reor_arrow
        dir_sel    = st.session_state.nav_reor_dir

        st.markdown(
            f'<div style="background:#1e293b;border-radius:10px;padding:10px 14px;'
            f'margin:10px 0 4px 0;display:flex;gap:20px;align-items:center;flex-wrap:wrap;">'
            f'<span style="color:#94a3b8;font-size:0.78rem;font-weight:600;">PANEL DE REORIENTACIÓN</span>'
            f'<span style="color:#64748b;font-size:0.72rem;">Zona: '
            f'<code style="color:#e2e8f0;">{zona_id or "?"}</code> · '
            f'{_dist_m}</span>'
            f'<span style="color:#64748b;font-size:0.72rem;">Centroide: '
            f'<code style="color:#e2e8f0;">{celda_id or "?"}</code> '
            f'(col={col_u}, fila={fila_u})</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        _pc, _pd = st.columns([3, 2])

        with _pc:
            # Toda la columna izquierda comparte el mismo sub-column [5, 1]
            # para que los banners de mensaje y la malla queden alineados a
            # idéntico ancho (~83% de la columna), sin que el banner se
            # estire más que el plot.
            _mc_l, _mc_r = st.columns([5, 1])
            with _mc_l:
                # Mensajes de orientación PRIMERO (encima de la malla)
                if dirs_para_mirar:
                    if len(dirs_para_mirar) == 1:
                        _dir_txt = f"hacia el **{nombres_es.get(dirs_para_mirar[0], dirs_para_mirar[0])}**"
                    else:
                        _d1, _d2 = dirs_para_mirar[0], dirs_para_mirar[1]
                        _dir_txt = (f"**entre el {nombres_es.get(_d1, _d1)} "
                                    f"y el {nombres_es.get(_d2, _d2)}**")
                    _dist_txt = f"~{dist_ruta_m:.0f} m" if isinstance(dist_ruta_m, (int, float)) else ""
                    _bearing_txt = f" (bearing {bearing_grados:.0f}°)" if isinstance(bearing_grados, (int, float)) else ""

                    st.markdown(
                        f'<div style="background:#fff3e0;border-left:3px solid #e65100;'
                        f'border-radius:5px;padding:6px 10px;margin:6px 0 4px 0;'
                        f'color:#1a1a1a;font-size:0.82rem;line-height:1.35;">'
                        f'<strong>Dirección a seguir</strong><br>'
                        f'Camina {_dist_txt} {_dir_txt}{_bearing_txt} para llegar al punto azul. '
                        + ("Ve por en medio de las dos vistas inferiores." if len(dirs_para_mirar) == 2 else "")
                        + '</div>',
                        unsafe_allow_html=True,
                    )

                if descripcion_origen:
                    st.markdown(
                        f'<div style="background:#e8f0fe;border-left:3px solid #1565c0;'
                        f'border-radius:5px;padding:6px 10px;margin:4px 0 8px 0;'
                        f'color:#1a1a1a;font-size:0.82rem;line-height:1.35;'
                        f'white-space:pre-line;">'
                        f'<strong>Tu entorno ahora</strong><br>{descripcion_origen}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                if col_u is not None and fila_u is not None:
                    wp_destino_tuple = None
                    if wp_destino_col is not None and wp_destino_fila is not None:
                        wp_destino_tuple = (wp_destino_col, wp_destino_fila)
                    _fig_r = _pintar_mapa_reorientacion(
                        grid, corredor, col_u, fila_u,
                        dir_ruta=dir_ruta,
                        show_arrow=show_arrow,
                        waypoint_destino=wp_destino_tuple,
                        waypoints_camino=waypoints_siguientes,
                        bearing_grados=bearing_grados,
                        celdas_zona=celdas_zona,
                    )
                    # use_container_width=False fija el tamaño al figsize
                    # del propio plot (5.5 x 5.5 pulgadas, ~550 px) para que
                    # NO se reajuste a cada cambio de viewport. Así el zoom
                    # del navegador escala la malla como una imagen normal.
                    st.pyplot(_fig_r, use_container_width=False)
                    plt.close(_fig_r)
                else:
                    st.info("No se pudo determinar la posición en la malla.")

        with _pd:
            # Selector N/E/S/W SIEMPRE visible — el usuario puede explorar
            # las 4 direcciones antes y después de pulsar Reoriéntame.
            # En fragment para que cambiar dirección no rerendee toda la página.
            @st.fragment
            def _selector_direccion():
                _bd = st.columns(4)
                for i, d in enumerate(["N", "E", "S", "W"]):
                    with _bd[i]:
                        label = etiquetas[d].split()[0]
                        _activo = st.session_state.nav_reor_dir == d
                        if st.button(
                            label,
                            key=f"reor_btn_{d}",
                            type="primary" if _activo else "secondary",
                            use_container_width=True,
                        ):
                            # Toggle: si vuelves a pulsar la cardinal activa,
                            # se oculta la foto; si pulsas otra, se cambia.
                            if _activo:
                                st.session_state.nav_reor_dir = None
                            else:
                                st.session_state.nav_reor_dir = d
                            st.rerun(scope="fragment")
                _sel = st.session_state.nav_reor_dir
                if _sel and _sel in fotos_360:
                    foto_p = FOTOS_DIR / fotos_360[_sel]
                    if foto_p.exists():
                        cap = etiquetas.get(_sel, _sel)
                        if _sel in dirs_para_mirar:
                            cap += " ← HACIA LA RUTA"
                        st.image(_foto_bytes(str(foto_p)), caption=cap,
                                 use_container_width=True)
            st.markdown("**Explora las direcciones:**")
            _selector_direccion()

            # Tras pulsar "Reoriéntame": "Mira entre estas dos vistas"
            # + galería del destino + dirección a seguir.
            if show_arrow:
                st.markdown("---")
                if dirs_para_mirar and len(dirs_para_mirar) == 2:
                    _d1, _d2 = dirs_para_mirar[0], dirs_para_mirar[1]
                    st.markdown("**Mira entre estas dos vistas — la ruta está en medio:**")
                    _cols = st.columns(2)
                    for _i, _d in enumerate([_d1, _d2]):
                        _fp = FOTOS_DIR / fotos_360.get(_d, "") if fotos_360.get(_d) else None
                        with _cols[_i]:
                            if _fp and _fp.exists():
                                st.image(_foto_bytes(str(_fp)),
                                         caption=etiquetas.get(_d, _d),
                                         use_container_width=True)
                    st.success(f"Dirígete **entre el {nombres_es.get(_d1, _d1)} "
                                f"y el {nombres_es.get(_d2, _d2)}** para volver a la ruta.")
                elif dirs_para_mirar:
                    _d = dirs_para_mirar[0]
                    st.markdown(f"**Mira hacia el {nombres_es.get(_d, _d)}:**")
                    _fp = FOTOS_DIR / fotos_360.get(_d, "") if fotos_360.get(_d) else None
                    if _fp and _fp.exists():
                        st.image(_foto_bytes(str(_fp)),
                                 caption=etiquetas.get(_d, _d),
                                 use_container_width=True)
                    st.success(f"Dirígete hacia el **{nombres_es.get(_d, _d)}** para volver a la ruta.")

                # Galería del destino: colapsable por defecto. Solo se muestra
                # si el usuario despliega el expander.
                if fotos_destino:
                    with st.expander("Imágenes: lo que verás al llegar",
                                     expanded=False):
                        _cols = st.columns(2)
                        _i = 0
                        for _d in ["N", "E", "S", "W"]:
                            _fname = fotos_destino.get(_d)
                            if not _fname:
                                continue
                            _fp = FOTOS_DIR / _fname
                            if not _fp.exists():
                                continue
                            with _cols[_i % 2]:
                                st.image(_foto_bytes(str(_fp)),
                                         caption=f"Destino · {etiquetas.get(_d, _d)}",
                                         use_container_width=True)
                            _i += 1

            st.markdown("---")
            if not show_arrow:
                _bcol, _scol = st.columns([1, 1])
                with _bcol:
                    _clicked = st.button("Reoriéntame", type="primary",
                                          key="reor_btn_orientar",
                                          use_container_width=True)
                if _clicked:
                    with _scol:
                        with st.spinner("Calculando la ruta para reorientarte…"):
                            st.session_state.nav_reor_arrow = True
                            st.session_state.nav_reor_dir   = (
                                dirs_para_mirar[0] if dirs_para_mirar
                                else (dir_ruta or dir_sel)
                            )
                    st.rerun(scope="fragment")

    # --- Helper: pintar historial de mensajes ---
    def _pintar_chat():
        for m in st.session_state.nav_mensajes:
            rol   = m["rol"]
            texto = m["texto"]
            tipo  = m.get("tipo", "normal")
            if rol == "sistema":
                # Instrucción de tramo: estilo simulación (leyenda P1/P2/P3
                # + tres tarjetas ➊➋➌ con resaltado de prioridad)
                if tipo == "instruccion" and (m.get("parte1") or m.get("parte2") or m.get("parte3")):
                    _leyenda_prioridad()
                    _inst_render = {
                        "parte1": m.get("parte1", ""),
                        "parte2": m.get("parte2", ""),
                        "parte3": m.get("parte3", ""),
                    }
                    _render_instruccion_cards(_inst_render, m.get("hitos") or [])
                    continue

                # Resto de mensajes del sistema: burbujas coloreadas por tipo
                bg = {"pregunta": "#fff8e1", "localizado": "#e6f4ea",
                      "fuera_ruta": "#fce4ec", "normal": "#f5f5f5"}.get(tipo, "#f5f5f5")
                borde = {"pregunta": "#f9a825", "localizado": "#2e7d32",
                         "fuera_ruta": "#c62828", "normal": "#aaa"}.get(tipo, "#aaa")
                st.markdown(
                    f'<div style="background:{bg};border-left:4px solid {borde};'
                    f'border-radius:6px;padding:12px 16px;margin:6px 0;'
                    f'color:#1a1a1a;font-size:0.97rem;">{texto}</div>',
                    unsafe_allow_html=True,
                )
                if m.get("foto"):
                    foto_p = FOTOS_DIR / m["foto"]
                    if foto_p.exists():
                        st.image(str(foto_p), caption="Vista hacia la ruta", width=320)
                # fotos_360 → el panel interactivo se renderiza debajo del chat
            else:
                st.markdown(
                    f'<div style="background:#ede7f6;border-left:4px solid #7e57c2;'
                    f'border-radius:6px;padding:12px 16px;margin:6px 0;'
                    f'color:#1a1a1a;font-size:0.97rem;">'
                    f'<strong>Tu:</strong> {texto}</div>',
                    unsafe_allow_html=True,
                )

    # =====================================================================
    #  ESTADO: idle — pantalla de inicio
    # =====================================================================
    if estado == "idle":
        n8n_vivo = N8N.ping()
        if not n8n_vivo:
            st.error("Las aplicaciones externas no responden todavía. Comprueba que los "
                     "servicios estén en marcha y vuelve a intentarlo.")

        st.markdown(
            '<div class="ne-info">'
            '<h3 style="color:#1a1a1a;margin-top:0">Bienvenido a la navegación semántica</h3>'
            'Bienvenido a la navegación semántica dentro del campus de Tafira. Este asistente '
            'te ayudará a guiarte en la ruta ya predefinida desde el inicio hasta el final.</div>',
            unsafe_allow_html=True,
        )

        if st.button("Comenzar a navegar", type="primary", disabled=not n8n_vivo):
            import time as _time
            with st.spinner("Preparando la ruta..."):
                sesion = SesionNavegacion.nueva()
                sesion.set_tramo(1)
                _t0 = _time.perf_counter()
                resp = N8N.iniciar_navegacion(sesion.sesion_id)
                _set_resp_ms(_t0)

            if not resp.get("ok"):
                st.error(f"Error: {resp.get('error', 'respuesta inesperada')}")
            else:
                st.session_state.nav_sesion_id = sesion.sesion_id
                st.session_state.nav_sesion    = sesion
                st.session_state.nav_tramo     = resp.get("tramo", 1)
                st.session_state.nav_inst      = resp
                st.session_state.nav_estado    = "navegando"
                st.session_state.nav_inicio_ts = _time.time()   # banner de conexión (10 s)
                st.session_state.nav_avance_ts = None
                _tramo_idx = st.session_state.nav_tramo or 1
                _hits = []
                if isinstance(instrucciones, list) and 1 <= _tramo_idx <= len(instrucciones):
                    _hits = ((instrucciones[_tramo_idx - 1].get("_inventario") or {})
                             .get("hitos") or [])
                _msg("sistema", "", tipo="instruccion", replace_tipo="instruccion",
                     extra={
                         "parte1": resp.get("parte1", ""),
                         "parte2": resp.get("parte2", ""),
                         "parte3": resp.get("parte3", ""),
                         "hitos":  _hits,
                     })
                st.rerun()

    # =====================================================================
    #  ESTADO: navegando — instrucción activa, avance por checkpoints
    # =====================================================================
    elif estado == "navegando":
        inst  = st.session_state.nav_inst
        tramo = st.session_state.nav_tramo

        # Banner de conexión: visible los primeros 10 s tras arrancar la navegación.
        @st.fragment(run_every=2)
        def _banner_conexion():
            import time as _t
            _ts = st.session_state.get("nav_inicio_ts")
            if _ts is not None and _t.time() - _ts < 10:
                st.markdown(
                    '<div class="ne-ok"><span class="ne-dot ne-dot-green"></span>'
                    'Todas las aplicaciones externas están bien conectadas, '
                    'se puede empezar con la navegación.</div>',
                    unsafe_allow_html=True,
                )
        _banner_conexion()

        # Barra de progreso
        n_tramos = len(instrucciones) if instrucciones else 9
        st.progress(tramo / n_tramos,
                    text=f"Tramo {tramo} de {n_tramos}  ·  "
                         f"{inst.get('origen','')} → {inst.get('destino','')}")

        # 1. Mensajes del tramo (las tres tarjetas + posibles confirmaciones)
        _pintar_chat()

        # Aviso de ánimo, ~12 s después de pulsar "OK, comienzo a avanzar".
        @st.fragment(run_every=2)
        def _banner_vasbien():
            import time as _t
            _ts = st.session_state.get("nav_avance_ts")
            if _ts is not None and _t.time() - _ts >= 12:
                st.markdown(
                    '<div class="ne-ok"><span class="ne-dot ne-dot-green"></span>'
                    'Vas bien en la ruta. Ya has llegado al punto de control. Si no lo tienes '
                    'claro, abajo tienes el apartado de «¿Te has perdido?» para subir una imagen '
                    'y saber por dónde estás.</div>',
                    unsafe_allow_html=True,
                )
        _banner_vasbien()

        st.markdown("---")

        # 2. Botones principales de avance
        col_ok, col_lleg = st.columns(2)
        with col_ok:
            if st.button("OK, comienzo a avanzar", use_container_width=True):
                import time as _time
                st.session_state.nav_avance_ts = _time.time()
                st.rerun()
        with col_lleg:
            if st.button("He llegado al punto de control", type="primary",
                         use_container_width=True):
                import time as _time
                tramo_sig = tramo + 1
                if tramo_sig > n_tramos:
                    st.session_state.nav_estado = "completado"
                    _msg("sistema", "Has llegado a tu destino. ¡Enhorabuena!", tipo="localizado")
                    st.rerun()
                else:
                    with st.spinner("Cargando el siguiente punto de control..."):
                        _t0 = _time.perf_counter()
                        resp = N8N.checkpoint_superado(
                            st.session_state.nav_sesion_id,
                            tramo_sig,
                            st.session_state.nav_ctx,
                        )
                        _set_resp_ms(_t0)
                    if not resp.get("ok"):
                        st.error(resp.get("error"))
                    else:
                        if st.session_state.nav_sesion:
                            cp_id = inst.get("destino", f"CP{tramo}")
                            st.session_state.nav_sesion.superar_checkpoint(cp_id)
                        st.session_state.nav_tramo = tramo_sig
                        st.session_state.nav_inst  = resp
                        st.session_state.nav_ctx   = N8N.actualizar_contexto(
                            st.session_state.nav_ctx, resp
                        )
                        st.session_state.nav_avance_ts = None
                        _hits = []
                        if isinstance(instrucciones, list) and 1 <= tramo_sig <= len(instrucciones):
                            _hits = ((instrucciones[tramo_sig - 1].get("_inventario") or {})
                                     .get("hitos") or [])
                        _msg("sistema", "", tipo="instruccion", replace_tipo="instruccion",
                             extra={
                                 "parte1": resp.get("parte1", ""),
                                 "parte2": resp.get("parte2", ""),
                                 "parte3": resp.get("parte3", ""),
                                 "hitos":  _hits,
                             })
                        st.rerun()

        if st.button("Reiniciar navegación", type="secondary"):
            _nav_reset()
            st.rerun()

        # 3. "¿Te has perdido?" — aviso grande y visible + uploader de foto
        st.markdown("---")
        st.markdown(
            '<div class="ne-lost"><div class="ne-lost-title">'
            '<span class="ne-dot ne-dot-amber"></span>¿Te has perdido?</div>'
            'Sube una foto de donde te encuentres actualmente para localizarte automáticamente '
            'y redirigirte a la ruta.</div>',
            unsafe_allow_html=True,
        )
        foto_nav = st.file_uploader(
            "Sube una foto de tu posición actual",
            type=["jpg", "jpeg", "png"],
            key="foto_loc_nav",
            help="El sistema identificará tu posición y te indicará cómo volver a la ruta.",
        )
        if foto_nav:
            _fid = f"{foto_nav.name}_{foto_nav.size}"
            if st.session_state.get("_ultima_foto_nav") != _fid:
                st.session_state["_ultima_foto_nav"] = _fid
                st.session_state.nav_reor_dir   = None
                st.session_state.nav_reor_arrow = False
                _procesar_foto_localizacion(foto_nav)
                st.rerun()

    # =====================================================================
    #  ESTADO: reorientando — pantalla dedicada al "estoy perdido".
    #  Tras subir una foto fuera de ruta, el visor cambia a este modo
    #  con malla + reorientación. Cuando el usuario diga "He llegado",
    #  vuelve al estado "navegando" con la instrucción del tramo actual.
    # =====================================================================
    elif estado == "reorientando":
        st.markdown(
            '<div style="background:#fce4ec;border-left:4px solid #c62828;'
            'border-radius:6px;padding:12px 16px;margin:10px 0;'
            'color:#1a1a1a;font-size:0.98rem;">'
            '<strong>Modo reorientación</strong> — '
            'sigue la flecha de la malla hasta el punto azul.</div>',
            unsafe_allow_html=True,
        )

        # El panel interactivo de reorientación (malla + botones)
        _panel_reorientacion()

        st.markdown("---")
        _ll, _rr = st.columns([1, 2])
        with _ll:
            if st.button("He llegado al punto",
                          type="primary", key="reor_btn_llegado",
                          use_container_width=True):
                import time as _time
                # El "punto de estima" es el waypoint de retorno (Destino azul).
                # Cuando el usuario afirma haber llegado a él, las tarjetas
                # ➊➋➌ deben REFLEJAR EL TRAMO DE ESE WAYPOINT, no el del
                # tramo donde el usuario estaba perdido antes de reorientar.
                #
                # Pasos:
                #   1. Recuperar el waypoint de retorno del último mensaje
                #      fuera_ruta y resolver su tramo en _celda_a_tramo.
                #   2. Si tramo_destino > tramo_actual: llamar a n8n
                #      checkpoint_superado para AVANZAR el grafo y marcar
                #      los CPs intermedios como superados (Caso 3).
                #   3. Si tramo_destino <= tramo_actual (waypoint en el
                #      mismo tramo o anterior): NO se avanza n8n, pero las
                #      tarjetas SÍ se actualizan al tramo del waypoint.
                #   4. En todos los casos, las tarjetas se leen del catálogo
                #      local `instrucciones[…]` (no de nav_inst), para que
                #      reflejen el `Mapa.geojson` actual aunque Neo4j esté
                #      desincronizado.

                # 1. Extraer waypoint antes de limpiar el chat
                msg_fr = next((m for m in reversed(st.session_state.nav_mensajes)
                               if m.get("tipo") == "fuera_ruta"), None)
                wp_col  = msg_fr.get("celda_ruta_col") if msg_fr else None
                wp_fila = msg_fr.get("celda_ruta_fila") if msg_fr else None

                tramo_destino = None
                if wp_col is not None and wp_fila is not None:
                    wp_celda_id = f"C_{int(wp_col):04d}_{int(wp_fila):04d}"
                    tramo_destino = _celda_a_tramo.get(wp_celda_id)
                tramo_actual = st.session_state.get("nav_tramo") or 1
                n_tramos_total = (len(instrucciones)
                                  if isinstance(instrucciones, list) else 9)

                # Tramo efectivo a mostrar: el del waypoint si se pudo
                # resolver, si no el activo (sin cambio).
                tramo_efectivo = tramo_destino or tramo_actual

                # Limpieza común
                st.session_state.nav_reor_dir   = None
                st.session_state.nav_reor_arrow = False
                st.session_state.nav_mensajes = [
                    m for m in st.session_state.nav_mensajes
                    if m.get("tipo") != "fuera_ruta"
                ]
                if st.session_state.nav_sesion:
                    st.session_state.nav_sesion.set_situacion("en_ruta")
                    st.session_state.nav_sesion.guardar()

                # 2. Si el waypoint está en un tramo POSTERIOR: avanzar el
                #    grafo n8n y marcar CPs intermedios como superados.
                msg_extra_txt = ""
                if tramo_destino and tramo_destino > tramo_actual:
                    with st.spinner(
                        f"Cargando guía desde el tramo {tramo_destino}…"
                    ):
                        _t0 = _time.perf_counter()
                        resp = N8N.checkpoint_superado(
                            st.session_state.nav_sesion_id,
                            tramo_destino,
                            st.session_state.nav_ctx,
                        )
                        _set_resp_ms(_t0)
                    if resp.get("ok"):
                        st.session_state.nav_tramo = tramo_destino
                        st.session_state.nav_inst  = resp
                        st.session_state.nav_ctx   = N8N.actualizar_contexto(
                            st.session_state.nav_ctx, resp
                        )
                        if st.session_state.nav_sesion:
                            for _ti in range(tramo_actual, tramo_destino):
                                st.session_state.nav_sesion.superar_checkpoint(
                                    f"CP{_ti}"
                                )
                        msg_extra_txt = (f" Ahora continúas en el tramo "
                                         f"{tramo_destino} de {n_tramos_total}.")
                    else:
                        # n8n falló: no se avanza el grafo, pero seguimos
                        # mostrando las tarjetas del tramo del waypoint
                        # (tramo_efectivo ya tiene tramo_destino).
                        msg_extra_txt = ""

                # 3. Re-emitir SIEMPRE las tarjetas del tramo efectivo desde
                #    el catálogo local. Esto desacopla las tarjetas de la
                #    versión cacheada en Neo4j y garantiza que el mapa
                #    actual (rellenar_pabellon, marcar_obstaculos…) se vea
                #    reflejado en las partes ➊➋➌.
                inst_local = {}
                if (isinstance(instrucciones, list)
                        and 1 <= tramo_efectivo <= len(instrucciones)):
                    inst_local = instrucciones[tramo_efectivo - 1]

                _msg("sistema",
                     f"<strong>Reorientación completada.</strong> "
                     f"Estás de vuelta en la ruta.{msg_extra_txt}",
                     tipo="localizado", replace_tipo="localizado")

                _hits = (inst_local.get("_inventario") or {}).get("hitos") or []
                _msg("sistema", "", tipo="instruccion",
                     replace_tipo="instruccion",
                     extra={
                         "parte1": inst_local.get("parte1", ""),
                         "parte2": inst_local.get("parte2", ""),
                         "parte3": inst_local.get("parte3", ""),
                         "hitos":  _hits,
                     })
                st.session_state.nav_estado = "navegando"
                st.rerun()
        with _rr:
            if st.button("↩ Cancelar reorientación",
                          type="secondary", key="reor_btn_cancelar",
                          use_container_width=True):
                st.session_state.nav_estado = "navegando"
                st.rerun()

    # =====================================================================
    #  ESTADO: localizando — foto del usuario → CLIP → recovery sweep
    # =====================================================================
    elif estado == "localizando":
        st.info("Sube una foto de donde estás para que pueda localizarte y guiarte de regreso.")
        _pintar_chat()
        st.markdown("---")

        foto_loc = st.file_uploader(
            "Foto de tu posición actual",
            type=["jpg", "jpeg", "png"],
            key="foto_loc_main",
            help="El sistema usará visión por computador para identificar tu posición.",
        )
        if foto_loc:
            _fid = f"{foto_loc.name}_{foto_loc.size}"
            if st.session_state.get("_ultima_foto_main") != _fid:
                st.session_state["_ultima_foto_main"] = _fid
                _procesar_foto_localizacion(foto_loc)
                st.rerun()

        if st.button("Volver a la instrucción actual", type="secondary"):
            st.session_state.nav_estado = "navegando"
            st.rerun()

    # =====================================================================
    #  ESTADO: completado
    # =====================================================================
    elif estado == "completado":
        _pintar_chat()
        st.balloons()
        st.success("Has llegado a tu destino.")

        st.markdown("---")
        if st.button("Nueva navegación"):
            _nav_reset()
            st.rerun()


# ----- Tab MAPA
with tab_mapa:
    st.subheader("Vista general del campus")
    st.caption("Despliega «Ampliar mapa» para verla a pantalla completa.")
    fig = _pintar_mapa(grid, camino, corredor)
    st.pyplot(fig, width=1040)                      # vista por defecto (doble de tamaño)
    with st.expander("Ampliar mapa", expanded=False):
        st.pyplot(fig, width="stretch")             # vista ampliada a ancho completo
    plt.close(fig)



# ----- Tab MALLA INTERACTIVA
with tab_malla:
    st.subheader("Inspección con malla interactiva")

    @st.fragment
    def _malla_fragment():

        if "idx_malla" not in st.session_state:
            st.session_state.idx_malla = 0

        # --- Selector de casilla (barra superior compacta)
        _ms1, _ms2, _ms3 = st.columns([1, 4, 1])
        with _ms1:
            if st.button("◀ Anterior", width="stretch",
                         disabled=st.session_state.idx_malla == 0):
                st.session_state.idx_malla = max(0, st.session_state.idx_malla - 1)
        with _ms3:
            if st.button("Siguiente ▶", width="stretch",
                         disabled=st.session_state.idx_malla >= len(camino) - 1):
                st.session_state.idx_malla = min(len(camino) - 1,
                                                  st.session_state.idx_malla + 1)
        with _ms2:
            opciones_malla = []
            for i, c in enumerate(camino):
                if c.es_inicial:        et = f"[{i:>2}] INICIAL  ({c.col}, {c.fila})"
                elif c.es_final:        et = f"[{i:>2}] FINAL    ({c.col}, {c.fila})"
                elif c.numero_checkpoint is not None:
                    et = f"[{i:>2}] CP{c.numero_checkpoint}      ({c.col}, {c.fila})"
                else:                   et = f"[{i:>2}] wp{c.numero_ruta:<3}    ({c.col}, {c.fila})"
                opciones_malla.append(et)
            sel_malla = st.selectbox("Casilla del camino", opciones_malla,
                                      index=st.session_state.idx_malla,
                                      key="selector_malla")
            nuevo_idx = int(sel_malla.split("]")[0].strip("[ "))
            if nuevo_idx != st.session_state.idx_malla:
                st.session_state.idx_malla = nuevo_idx

        idx_actual = st.session_state.idx_malla

        # --- Diseño 2 columnas: izquierda malla | derecha datos
        _ml, _mr = st.columns([2, 1])

        with _ml:
            _r = A.RADIOS_M
            st.caption(f"B1={_r[0]:.0f} m · B2={_r[1]:.0f} m · B3={_r[2]:.0f} m  |  "
                       f"El mapa entero está cargado: arrastra para desplazarte y usa la rueda "
                       f"para el zoom, sin recargas.")
            radio_zoom = st.slider("Zoom inicial (celdas alrededor de la casilla)",
                                   min_value=8, max_value=30, value=18, step=1)
            with st.spinner("Recargando malla…"):
                _base_malla = _malla_base(path_mapa)
                fig_malla = _pintar_malla_interactiva(grid, camino, idx_actual,
                                                      radio_celdas=radio_zoom,
                                                      base=_base_malla)
                st.plotly_chart(fig_malla, use_container_width=True, theme=None,
                                config={"displaylogo": False, "scrollZoom": True},
                                key="plotly_malla")

        with _mr:
            res_malla = A.analizar_entorno(grid, camino, idx_actual)
            c_cur = camino[idx_actual]
            if c_cur.es_inicial:
                _icon, _label = "<span class='ne-dot ne-dot-green'></span>", "INICIAL"
            elif c_cur.es_final:
                _icon, _label = "<span class='ne-dot' style='background:#c62828'></span>", "FINAL"
            elif c_cur.numero_checkpoint is not None:
                _icon, _label = "<span class='ne-dot' style='background:#1565c0'></span>", f"CHECKPOINT {c_cur.numero_checkpoint}"
            else:
                _icon, _label = "<span class='ne-dot' style='background:#e6a700'></span>", f"wp{c_cur.numero_ruta}"

            if idx_actual + 1 < len(camino):
                sig = camino[idx_actual + 1]
                d_sig = math.hypot(sig.col - c_cur.col, sig.fila - c_cur.fila) * A.CELL_SIZE_M
                sigtxt = f"→ ({sig.col}, {sig.fila})  +{d_sig:.1f} m"
            else:
                sigtxt = "Última casilla"

            st.markdown(
                f'<div style="background:#1e293b;border-radius:8px;padding:12px 15px;'
                f'margin-bottom:10px;">'
                f'<div style="color:#ffffff;font-weight:bold;font-size:1rem;">'
                f'{_icon} {_label}</div>'
                f'<div style="color:#94a3b8;font-size:0.84rem;margin-top:3px;">'
                f'({c_cur.col}, {c_cur.fila})  ·  '
                f'{res_malla["angulo_avance_deg"]:+.0f}°  ·  {sigtxt}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.markdown("**Detección por sector**")
            _df_m = _df_entorno(res_malla["entorno"])
            def _cs_bar_m(val):
                return {
                    "B1": "background-color:#3a6ea5;color:white;font-weight:bold",
                    "B2": "background-color:#e3a44a;color:#111;font-weight:bold",
                    "B3": "background-color:#7fb069;color:#111;font-weight:bold",
                }.get(val, "")
            def _cs_pri_m(val):
                return {
                    "P1": "color:#1565c0;font-weight:bold",
                    "P2": "color:#b71c1c;font-weight:bold",
                    "P3": "color:#1b5e20;font-weight:bold",
                }.get(val, "")
            _styled_m = (
                _df_m.style
                .map(_cs_bar_m, subset=["Barrido"])
                .map(_cs_pri_m, subset=["Prioridad"])
            )
            st.dataframe(_styled_m, use_container_width=True, hide_index=True)

            _r = A.RADIOS_M
            _c = [int(_r[i] / A.CELL_SIZE_M) for i in range(3)]
            with st.expander("¿Qué significan B1, B2 y B3?"):
                st.markdown(
                    f"- **B1 ({_r[0]:.0f} m / {_c[0]} celdas)**: hito inmediato → parte 1\n"
                    f"- **B2 ({_r[1]:.0f} m / {_c[1]} celdas)**: hito medio → parte 2\n"
                    f"- **B3 ({_r[2]:.0f} m / {_c[2]} celdas)**: hito lejano → parte 3"
                )


    _malla_fragment()

# ----- Tab TRAZAS DE MOVIMIENTO
with tab_trazas:
    st.subheader("Trazas de movimiento — celda por celda")
    st.caption(
        "Zoom sobre el punto seleccionado: sectores coloreados (azul=delante, "
        "amarillo=derecha, verde=izquierda, gris=atrás), anillos B1/B2/B3, "
        "ruta en gris, hitos como cuadritos y rombos para los detectados."
    )

    # Selector de casilla
    opciones_tr = []
    for i, c in enumerate(camino):
        if c.es_inicial:
            etq = f"[{i:>2}] INICIAL  ({c.col}, {c.fila})"
        elif c.es_final:
            etq = f"[{i:>2}] FINAL    ({c.col}, {c.fila})"
        elif c.numero_checkpoint is not None:
            etq = f"[{i:>2}] CP{c.numero_checkpoint}      ({c.col}, {c.fila})"
        else:
            etq = f"[{i:>2}] wp{c.numero_ruta:<3}    ({c.col}, {c.fila})"
        opciones_tr.append(etq)

    sel_tr = st.selectbox("Selecciona un punto del camino", opciones_tr,
                           index=0, key="sel_trazas")
    idx_tr = int(sel_tr.split("]")[0].strip("[ "))
    res_tr = A.analizar_entorno(grid, camino, idx_tr)

    colL_tr, colR_tr = st.columns([1, 1])
    with colL_tr:
        fig_tr = _pintar_zoom_checkpoint(grid, camino, idx_tr,
                                          corredor=corredor, figsize=(6.3, 6.3))
        if fig_tr is not None:
            st.pyplot(fig_tr, width=1000)            # ~10% más pequeña
            plt.close(fig_tr)
    with colR_tr:
        st.markdown(
            f"**Celda:** `{res_tr['celda_actual']}` "
            f"({res_tr['col']}, {res_tr['fila']})  ·  "
            f"avance **{res_tr['angulo_avance_deg']:+.0f}°**  ·  "
            f"vector ({res_tr['vector_movimiento'][0]:+.2f}, "
            f"{res_tr['vector_movimiento'][1]:+.2f})"
        )
        modo_tr = st.radio(
            "Vista del entorno",
            ["6 sectores (detalle completo)",
             "4 macro-sectores (delante / dcha / izq / detrás)"],
            horizontal=True,
            key="modo_trazas",
        )
        if modo_tr.startswith("4"):
            agrup_tr = A.agrupar_entorno_simple(
                res_tr["entorno"],
                umbral_segundo_sector=umbral_2do / 100.0,
            )
            st.markdown("**Entorno agrupado a 4 macro-sectores:**")
            filas_tr = []
            for macro in A.MACRO_SECTORES:
                hitos_tr = agrup_tr.get(macro) or []
                if not hitos_tr:
                    filas_tr.append({"Macro-sector": macro, "Objeto": "—",
                                      "Distancia (m)": "—", "Prioridad": "—",
                                      "Sectores originales": "—"})
                    continue
                for h_tr in hitos_tr:
                    filas_tr.append({
                        "Macro-sector":         macro,
                        "Objeto":               h_tr["objeto"],
                        "Distancia (m)":        f"{h_tr['distancia_m']:.1f}",
                        "Prioridad":            f"P{h_tr['prioridad']}",
                        "Celdas aquí":          h_tr.get("n_celdas_macro", 0),
                        "% del total":          f"{h_tr.get('porcentaje', 0):.0f}%",
                        "Sectores originales":  ", ".join(h_tr.get("sectores_origen", [])),
                    })
            st.dataframe(pd.DataFrame(filas_tr), width="stretch", hide_index=True)
        else:
            st.markdown("**Entorno por sector (6 sectores):**")
            _df_t = _df_entorno(res_tr["entorno"])
            def _cs_bar(val):
                return {
                    "B1": "background-color:#3a6ea5;color:white;font-weight:bold",
                    "B2": "background-color:#e3a44a;color:#111;font-weight:bold",
                    "B3": "background-color:#7fb069;color:#111;font-weight:bold",
                }.get(val, "")
            def _cs_pri(val):
                return {
                    "P1": "color:#0d47a1;font-weight:bold",
                    "P2": "color:#b71c1c;font-weight:bold",
                    "P3": "color:#1b5e20;font-weight:bold",
                }.get(val, "")
            _styled_t = (
                _df_t.style
                .map(_cs_bar, subset=["Barrido"])
                .map(_cs_pri, subset=["Prioridad"])
            )
            st.dataframe(_styled_t, use_container_width=True, hide_index=True)

# ----- Tab SIMULACIÓN
with tab_sim:
    st.subheader("Simulación de navegación guiada")
    st.caption(
        "Demo interactiva paso a paso. Mensajes de sistema a la izquierda, "
        "respuestas del usuario a la derecha. La malla se actualiza en tiempo "
        "real usando st.fragment — sin parpadeo de página completa."
    )
    if not instrucciones:
        st.warning("No se pudieron generar instrucciones para esta ruta.")
    else:
        _sim_fragment(path_mapa, path_ruta, instrucciones, tramos)
