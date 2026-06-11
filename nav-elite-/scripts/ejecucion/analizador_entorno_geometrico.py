#!/usr/bin/env python3
"""
analizador_entorno_geometrico.py
================================================================================
Detecta los hitos del entorno alrededor de una celda dada usando geometría pura.
Sin LLM, sin redes neuronales, sin llamadas a APIs. Reemplaza por matemática
determinista el bloque de "análisis de entorno" de los antiguos Scripts 2 y 4.

Idea (pizarra del 21/4/26):
    1. La celda actual mira hacia la siguiente celda de ruta. Ese vector es 0°.
    2. Se definen 4 sectores angulares relativos a ese vector:
            DELANTE   :  -70° .. +70°       (cono frontal de 140°)
            DERECHA   :  +70° .. +110°
            IZQUIERDA : -110° .. -70°
            DETRAS    :  el resto
    3. Para cada sector se hacen barridos sucesivos a 10 m, 20 m y 30 m,
       quedándose con el primer hito encontrado (con preferencia por menor
       prioridad numérica: 1 > 2 > 3).
    4. Si nada cae en los tres barridos, se recorre la ruta entera buscando
       el siguiente hito que cae en ese sector ("corredor extendido").

Uso:
    python analizador_entorno_geometrico.py --demo
    python analizador_entorno_geometrico.py --idx 30 \\
        --grid data/grid_navegacion.json --ruta data/ruta_procesada.json
    python analizador_entorno_geometrico.py --todos --salida data/entorno_por_celda.json
"""

import json
import math
import argparse
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Iterable

# ============================================================================
#  CONFIGURACIÓN  —  revisar antes del primer uso
# ============================================================================

# Tamaño físico de una celda en metros.
# Informe técnico: 2 m. (Si el grid de QGIS usa otro paso, cámbialo aquí.)
CELL_SIZE_M = 2.0

# Radios de los barridos sucesivos, en METROS (no en celdas).
# Justificación con datos reales de Campus EITE (300 celdas de ruta):
#   - el 94 % de las celdas tiene un hito a ≤ 6 m
#   - el 100 % tiene un hito a ≤ 14 m
#   - distancia mediana al hito más cercano: 4 m
# Por tanto, ir más allá de ~30 m casi siempre es exceso (cruza al otro lado
# del campus). Los tres barridos cumplen tres roles diferentes:
#     B1 (8 m  = 4 celdas): hito INMEDIATO  →  para "condicion_parada"
#     B2 (20 m = 10 celdas): hito MEDIO      →  para "anclaje_visual"
#     B3 (40 m = 20 celdas): hito al FONDO  →  para "accion_inmediata"
RADIOS_M = [8.0, 20.0, 40.0]

# Sectores angulares (grados, signados respecto al vector de avance).
# 0° = celda siguiente de la ruta. Convención del peatón en mundo real:
#   · positivo  = derecha del peatón (mano derecha)
#   · negativo  = izquierda del peatón (mano izquierda)
#
# El GeoJSON usa convención de imagen (fila crece al sur). El producto
# vectorial dx_mov * dy_obj - dy_mov * dx_obj con esta convención da
# signo POSITIVO cuando el objetivo está al lado de mayor fila respecto al
# avance. Para un peatón caminando al norte (vy<0), su derecha física es
# col creciente: ahí dx_obj>0, dy_mov<0 → producto negativo. Por tanto
# para que "derecha del peatón" salga con signo +, se invierte el signo:
SIGNO_DERECHA = -1

# 6 sectores en lugar de 4: los conos delante-derecha y delante-izquierda
# permiten describir hitos que están en la dirección de avance pero
# ligeramente desviados a un lado.
SECTOR_DELANTE          = (-45.0,   45.0)
SECTOR_DELANTE_DERECHA  = ( 45.0,   77.0)
SECTOR_DELANTE_IZQUIERDA = (-77.0, -45.0)
SECTOR_DERECHA          = ( 77.0,  110.0)
SECTOR_IZQUIERDA        = (-110.0, -77.0)
# DETRAS = ángulos fuera de los anteriores (>110° o <-110°)

# Lista ordenada de los sectores (delante primero, detras al final).
SECTORES = ("delante", "delante_derecha", "delante_izquierda",
            "derecha", "izquierda", "detras")

# Nombres de "objeto" que NO son hitos guiables y se ignoran en la detección.
# El corredor en sí ("Camino", "Acera"...) no es un hito visual.
NOMBRES_IGNORAR = {"Camino", "Carretera", "Acera", "Calzada", "", None}

# Prioridad por defecto cuando una celda no trae prioridad_objeto.
PRIORIDAD_DEFAULT = 3

# ----- Tramos entre checkpoints -----
# Velocidad de caminata asumida en m/s. 1.0 m/s ≈ ritmo cómodo para una
# persona con dificultades de orientación (un paso por segundo con zancada
# corta de ~0.7-1 m). Ajustable según el perfil de usuario.
VELOCIDAD_M_S = 1.0

# Umbral de aviso (informativo, no bloquea): tramos que tardan más de este
# tiempo conviene revisarlos en QGIS por si admitiesen un CP intermedio.
# La filosofía actual del proyecto es: en tramos largos el bot pregunta cada
# 30-40 s "¿vas bien?" — no es necesario partirlos en CPs si el contenido
# visual es estable y la persona puede confirmar progreso conversacionalmente.
TIEMPO_TRAMO_MAX_S = 60

# Cada cuántos segundos de recorrido el bot pregunta "¿vas bien?" durante un
# tramo largo. A 1 m/s, 30 s = 30 m = 15 celdas.
INTERVALO_CHECK_IN_S = 30

# Muestreo de un tramo para describir lo que el usuario ve mientras avanza.
# Se toman puntos a estos porcentajes del recorrido (0=origen, 1=destino).
# Cuantos más puntos, más rica la descripción, pero también más redundancia.
PUNTOS_MUESTREO_TRAMO = [0.25, 0.50, 0.75]

# Bloqueo visual: si entre el peatón y un hito hay una celda marcada como
# es_obstaculo=1, el hito queda OCULTO y se descarta del barrido. Activable
# desde la UI.
BLOQUEO_VISUAL_ACTIVO = True

# Hitos "altos pero pequeños": el bot los prioriza como referencias de
# orientación porque sobresalen por encima de la vegetación, pero un edificio
# entero SÍ los oculta. La oclusión real se aplica con `solo_grandes=True` en
# `_hay_obstaculo_entre`: solo cuentan como bloqueadores los edificios y
# pabellones, no la vegetación, palmeras o parking.
#
# Razonamiento por categoría:
#   · Carteles: postes plantados en celda propia, naranjas con letras azules.
#     Sobresalen sobre el verde y se ven desde lejos, pero un edificio en medio
#     los tapa físicamente.
#   · Pasos de peatones: marcas en el suelo en celda propia (calzada). El
#     peatón los ve cuando no hay un edificio en medio del rayo.
#   · Rotondas: estructura circular visible desde gran distancia, salvo que un
#     edificio interrumpa la línea de visión.
#
# Las ESCALERAS y las ENTRADAS no entran en esta lista porque son partes del
# propio edificio y dependen de la oclusión normal: si te llega el rayo a
# través del edificio, es que estás "atravesando" el edificio.
PALABRAS_HITO_SIEMPRE_VISIBLE = (
    "cartel",
    "paso de peaton", "paso peaton", "paso de peatón", "paso peatón",
    "rotonda", "rotando",   # hay typo en QGIS: "Rotando" en vez de "Rotonda"
)


def _hito_siempre_visible(nombre_objeto: Optional[str]) -> bool:
    """True si la entidad es un cartel/rotonda/paso de peatón: hitos altos
    pero pequeños que solo se ocultan por obstáculos grandes (edificios o
    pabellones), no por vegetación."""
    if not nombre_objeto:
        return False
    n = nombre_objeto.lower()
    return any(p in n for p in PALABRAS_HITO_SIEMPRE_VISIBLE)


# Tabla canónica de prioridades por tipo de entidad. Sobreescribe el campo
# prioridad_objeto de QGIS cuando este es incoherente con la categoría del
# hito. La asignación sigue REGLAS_DISENO.md §"Prioridades de hitos":
#   · P1 (alta)  → Carteles, escaleras, rotondas, pasos de peatón, entradas
#   · P2 (media) → Edificios y estructuras grandes (edificio, pabellón)
#   · P3 (baja)  → Vegetación y naturales (vegetación, palmeras, parking
#                  ajardinado, laguna)
#
# Detectado en Mapa.geojson: 52 celdas de "vegetacion intermedia" con pri=1,
# 16 celdas de palmeras con pri=2, 263 celdas de "edificio teleco a" con
# pri=None. Aplicar esta tabla normaliza el coloreado en los mensajes del
# visor sin tener que reabrir QGIS.
# IMPORTANTE: las reglas se evalúan en orden. Las P3 (vegetación/palmeras/
# parking) van primero porque muchos nombres compuestos del catálogo
# contienen palabras de las otras categorías como contexto descriptivo
# (p.ej. "palmeras delantaras zona principal del edificio ingenieria
# industrial" contiene "edificio", pero la entidad real son las palmeras).
# Cartel también va antes que "entrada"/"edificio" porque "cartel entrada
# principal edificio X" es un cartel, no una entrada ni un edificio.
_REGLAS_PRIORIDAD = [
    (re.compile(r"vegetaci[oó]n|palmeras?|parking|laguna", re.I), 3),
    (re.compile(r"cartel", re.I), 1),
    (re.compile(r"rotonda|rotando|escalera|paso\s+(de\s+)?peat[oó]n|entrada", re.I), 1),
    (re.compile(r"edificio|pabell[oó]n", re.I), 2),
]


def _prioridad_canonica(nombre_objeto: Optional[str],
                          prioridad_qgis: Optional[int]) -> int:
    """Devuelve la prioridad canónica de un hito basada en su nombre.

    Si el nombre matchea una de las categorías de _REGLAS_PRIORIDAD, devuelve
    la prioridad de la categoría (sobreescribe lo que diga QGIS). Si no
    matchea ninguna, respeta prioridad_qgis o PRIORIDAD_DEFAULT en su defecto.
    """
    if nombre_objeto:
        n = nombre_objeto.strip().lower()
        for patron, pri in _REGLAS_PRIORIDAD:
            if patron.search(n):
                return pri
    if prioridad_qgis is not None:
        try:
            return int(prioridad_qgis)
        except (TypeError, ValueError):
            pass
    return PRIORIDAD_DEFAULT


# ============================================================================
#  ESTRUCTURAS DE DATOS
# ============================================================================

@dataclass(frozen=True)
class Celda:
    celda_id: str
    col: int
    fila: int
    nombre_objeto: Optional[str]
    prioridad: int
    es_ruta: bool
    transitable: bool
    numero_ruta: Optional[int]
    es_inicial: bool = False
    es_final: bool = False
    numero_checkpoint: Optional[int] = None    # 1..N en QGIS, None si no es CP
    es_obstaculo: bool = False                  # tapa vista, normalmente no se cruza
    tipo_superficie: Optional[str] = None       # acera/calzada/rotonda/escalera/...


# ============================================================================
#  LECTURA DE LOS JSON DEL SCRIPT 1
# ============================================================================

def _normalizar_celda(raw: dict, *, es_ruta_default: bool = False) -> Celda:
    col = int(raw["col"])
    fila = int(raw["fila"])
    cp_raw = raw.get("es_checkpoint")
    numero_cp: Optional[int] = None
    if cp_raw not in (None, 0):
        try:
            numero_cp = int(cp_raw)
        except (TypeError, ValueError):
            numero_cp = None
    return Celda(
        celda_id          = raw.get("celda_id") or raw.get("id") or f"C_{col:04d}_{fila:04d}",
        col               = col,
        fila              = fila,
        nombre_objeto     = raw.get("nombre_objeto") or None,
        prioridad         = _prioridad_canonica(raw.get("nombre_objeto"),
                                                  raw.get("prioridad_objeto")),
        es_ruta           = bool(raw.get("es_ruta", es_ruta_default)),
        transitable       = bool(raw.get("transitable", 1)),
        numero_ruta       = raw.get("numero_ruta"),
        es_inicial        = bool(raw.get("es_inicial") == 1),
        es_final          = bool(raw.get("es_final")   == 1),
        numero_checkpoint = numero_cp,
        es_obstaculo      = bool(raw.get("es_obstaculo") == 1),
        tipo_superficie   = raw.get("tipo_superficie") or None,
    )


def cargar_grid(path: Path) -> dict[tuple[int, int], Celda]:
    """Carga grid_navegacion.json en un dict indexado por (col, fila)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("celdas") or raw.get("features") or []
    grid: dict[tuple[int, int], Celda] = {}
    for c in raw:
        # Acepta también GeoJSON crudo con "properties"
        props = c.get("properties", c) if isinstance(c, dict) else c
        celda = _normalizar_celda(props)
        grid[(celda.col, celda.fila)] = celda
    return grid


def cargar_ruta(path: Path) -> list[Celda]:
    """Carga ruta_procesada.json como lista ordenada de celdas del corredor."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("ruta") or raw.get("celdas") or raw.get("features") or []
    ruta: list[Celda] = []
    for c in raw:
        props = c.get("properties", c) if isinstance(c, dict) else c
        ruta.append(_normalizar_celda(props, es_ruta_default=True))
    return ruta


def construir_camino_caminado(corredor: list[Celda]) -> list[Celda]:
    """
    Convierte el CORREDOR de ruta (300 celdas en orden de archivo) en el
    CAMINO CAMINADO real: una secuencia ordenada de waypoints que sí refleja
    la trayectoria del peatón.

    Estructura esperada en el corredor:
        - exactamente 1 celda con es_inicial implícito en sus propiedades
          (no la guardamos, basta con que numero_ruta esté presente o no)
        - N celdas con numero_ruta = 1, 2, ..., N
        - exactamente 1 celda con es_final implícito

    Como el dataclass Celda no guarda es_inicial/es_final, asumimos que la
    función `_camino_desde_features` (más abajo) ya viene precargada para los
    GeoJSON crudos. Esta función trabaja sobre datos ya normalizados y por
    tanto sólo ordena por numero_ruta. Para construir el camino completo a
    partir del GeoJSON crudo, usar `cargar_camino_desde_geojson`.
    """
    waypoints = sorted(
        [c for c in corredor if c.numero_ruta not in (None, 0)],
        key=lambda c: c.numero_ruta,
    )
    return waypoints


def cargar_camino_desde_geojson(path_ruta_geojson: Path) -> list[Celda]:
    """
    Lee el Ruta.geojson original y construye el camino caminado real:
        celda_inicial  →  numero_ruta 1..N  →  celda_final

    Devuelve una lista de 2 + N celdas en orden de paseo.
    Esto es lo que se debe pasar a `analizar_entorno`, NO el corredor entero.
    """
    raw = json.loads(Path(path_ruta_geojson).read_text(encoding="utf-8"))
    feats = raw.get("features", raw if isinstance(raw, list) else [])

    inicial: Optional[dict] = None
    final: Optional[dict] = None
    waypoints: list[dict] = []

    for f in feats:
        p = f.get("properties", f)
        if p.get("es_inicial") == 1:
            inicial = p
        elif p.get("es_final") == 1:
            final = p
        elif p.get("numero_ruta") not in (None, 0):
            waypoints.append(p)

    waypoints.sort(key=lambda p: p["numero_ruta"])

    secuencia: list[dict] = []
    if inicial is not None: secuencia.append(inicial)
    secuencia.extend(waypoints)
    if final is not None:   secuencia.append(final)

    if not secuencia:
        raise ValueError("No se encontraron celdas inicial/numero_ruta/final en el GeoJSON.")

    return [_normalizar_celda(p, es_ruta_default=True) for p in secuencia]


# ============================================================================
#  GEOMETRÍA: vector de avance, ángulos, sectores
# ============================================================================

def vector_movimiento(ruta: list[Celda], idx_actual: int) -> tuple[float, float]:
    """
    Vector unitario celda_actual → celda_siguiente. Si la celda actual es la
    última de la ruta, se usa el segmento previo (mantiene el sentido de avance).
    """
    n = len(ruta)
    if n < 2:
        return (1.0, 0.0)
    if idx_actual + 1 < n:
        a, b = ruta[idx_actual], ruta[idx_actual + 1]
    else:
        a, b = ruta[idx_actual - 1], ruta[idx_actual]
    dx = b.col - a.col
    dy = b.fila - a.fila
    norm = math.hypot(dx, dy) or 1.0
    return (dx / norm, dy / norm)


def angulo_relativo(origen: Celda, objetivo: Celda,
                    vec_mov: tuple[float, float]) -> float:
    """
    Ángulo signado en grados entre el vector de avance y origen→objetivo.
    Rango: (-180, 180]. Positivo = derecha, negativo = izquierda
    (convención de imagen, ajustable con SIGNO_DERECHA).
    """
    dx = objetivo.col - origen.col
    dy = objetivo.fila - origen.fila
    if dx == 0 and dy == 0:
        return 0.0
    ang_mov = math.atan2(vec_mov[1], vec_mov[0])
    ang_obj = math.atan2(dy, dx)
    rel = math.degrees(ang_obj - ang_mov) * SIGNO_DERECHA
    while rel >  180.0: rel -= 360.0
    while rel <= -180.0: rel += 360.0
    return rel


def clasificar_sector(angulo: float) -> str:
    if SECTOR_DELANTE[0]            <= angulo <= SECTOR_DELANTE[1]:           return "delante"
    if SECTOR_DELANTE_DERECHA[0]    <  angulo <= SECTOR_DELANTE_DERECHA[1]:   return "delante_derecha"
    if SECTOR_DELANTE_IZQUIERDA[0]  <= angulo <  SECTOR_DELANTE_IZQUIERDA[1]: return "delante_izquierda"
    if SECTOR_DERECHA[0]            <  angulo <= SECTOR_DERECHA[1]:           return "derecha"
    if SECTOR_IZQUIERDA[0]          <= angulo <  SECTOR_IZQUIERDA[1]:         return "izquierda"
    return "detras"


# ============================================================================
#  BÚSQUEDA POR BARRIDO RADIAL
# ============================================================================

def _es_objeto_guiable(c: Celda) -> bool:
    nombre = (c.nombre_objeto or "").strip()
    return bool(nombre) and nombre not in NOMBRES_IGNORAR


def _celdas_en_rayo(col0: int, fila0: int,
                     col1: int, fila1: int) -> list[tuple[int, int]]:
    """
    Lista de celdas (sin contar origen ni destino) que atraviesa el rayo
    visual entre (col0, fila0) y (col1, fila1). Algoritmo de Bresenham.
    """
    celdas = []
    dx = abs(col1 - col0)
    dy = abs(fila1 - fila0)
    sx = 1 if col0 < col1 else -1
    sy = 1 if fila0 < fila1 else -1
    err = dx - dy
    x, y = col0, fila0
    while True:
        if (x, y) != (col0, fila0) and (x, y) != (col1, fila1):
            celdas.append((x, y))
        if x == col1 and y == fila1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return celdas


# Reglas de altura: clasifican los obstáculos en "grandes" (edificios y
# pabellones, que tapan TODO lo que tengan detrás) y "vegetales" (vegetación,
# palmeras y parking, que tapan hitos pequeños pero NO los edificios detrás,
# porque los edificios sobresalen por encima del verde).
_PATRON_OBSTACULO_GRANDE = re.compile(r"^(edificio|pabell[oó]n)\b", re.I)
_PATRON_OBSTACULO_VEGETAL = re.compile(
    r"^(zona\s+vegetaci[oó]n|vegetaci[oó]n|palmera|parking)", re.I,
)


def _es_obstaculo_grande(nombre: Optional[str]) -> bool:
    return bool(nombre and _PATRON_OBSTACULO_GRANDE.search(nombre))


def _es_obstaculo_vegetal(nombre: Optional[str]) -> bool:
    return bool(nombre and _PATRON_OBSTACULO_VEGETAL.search(nombre))


def _hay_obstaculo_entre(grid: dict, origen: Celda,
                          destino_col: int, destino_fila: int,
                          nombre_destino: Optional[str] = None,
                          solo_grandes: bool = False) -> bool:
    """
    Devuelve True si entre la celda origen y la (destino_col, destino_fila)
    hay alguna celda intermedia que tape la vista.

    Reglas de altura:
      · Un obstáculo grande (edificio/pabellón) tapa TODO lo que tenga detrás.
      · Un obstáculo vegetal (vegetación/palmeras/parking) tapa hitos pequeños,
        pero NO oculta un edificio o pabellón detrás (el edificio sobresale
        por encima del verde).
      · Una entidad nunca se tapa a sí misma (un edificio no oculta sus
        propias celdas), ni la entidad sobre la que está el peatón.

    El parámetro `solo_grandes=True` se usa para hitos altos pero pequeños
    (carteles, rotondas, pasos de peatón): solo cuentan como bloqueadores los
    edificios y pabellones, no la vegetación ni el parking. Físicamente un
    cartel sobresale por encima de la maleza, pero un edificio entero sí lo
    oculta.
    """
    destino_es_grande = _es_obstaculo_grande(nombre_destino)
    for col, fila in _celdas_en_rayo(origen.col, origen.fila,
                                       destino_col, destino_fila):
        celda_med = grid.get((col, fila))
        if celda_med is None:
            continue
        if not celda_med.es_obstaculo:
            continue
        # Un edificio no se tapa a sí mismo
        if nombre_destino and celda_med.nombre_objeto == nombre_destino:
            continue
        # Tampoco si pertenece a la entidad del propio peatón
        if origen.nombre_objeto and celda_med.nombre_objeto == origen.nombre_objeto:
            continue
        # La vegetación no oculta edificios detrás
        if destino_es_grande and _es_obstaculo_vegetal(celda_med.nombre_objeto):
            continue
        # Para hitos altos pero pequeños (carteles, rotondas, pasos):
        # solo los ocultan los obstáculos grandes (edificios/pabellones).
        if solo_grandes and not _es_obstaculo_grande(celda_med.nombre_objeto):
            continue
        return True
    return False


def buscar_en_sector(grid: dict, origen: Celda,
                     vec_mov: tuple[float, float],
                     sector: str, radio_m: float,
                     ignorar_ids: Iterable[str] = ()
                     ) -> list[dict]:
    """
    Busca TODOS los hitos del sector y radio dados con ratio de visibilidad del 30%.

    Lógica de 2 pasadas para eliminar la "visión de rayos X":
      Paso 1 — recolecta TODAS las celdas de cada entidad en el sector (visibles
               y bloqueadas), lanzando rayos sólo cuando BLOQUEO_VISUAL_ACTIVO
               está activo y el hito no es siempre_visible.
      Paso 2 — descarta la entidad si el ratio celdas_visibles/celdas_totales < 30%.
               Un edificio cuyo único píxel libre asoma por una esquina no cuenta
               como visible: debe tener al menos el 30 % de su masa expuesta.
               Los hitos siempre_visibles (carteles, rotondas, escaleras, pasos)
               ignoran el umbral porque por construcción sobresalen físicamente.

    Devuelve la lista ordenada por distancia ascendente, con campos:
      objeto, distancia_m, angulo_grados, prioridad, n_celdas.
    """
    UMBRAL_VISIBILIDAD = 0.30   # ratio mínimo celdas_visibles / celdas_totales

    radio_celdas = radio_m / CELL_SIZE_M
    R = int(math.ceil(radio_celdas))
    excluidos = set(ignorar_ids)

    # ── Paso 1: recolectar celdas del sector agrupadas por entidad ────────────
    # Para cada entidad se lleva la cuenta de:
    #   visibles: lista de (d_celdas, ang, celda) que superan el test de bloqueo
    #   total:    nº de celdas en el sector (usadas para calcular el ratio)
    por_entidad_raw: dict[str, dict] = {}

    for dc in range(-R, R + 1):
        for df in range(-R, R + 1):
            if dc == 0 and df == 0:
                continue
            d_celdas = math.hypot(dc, df)
            if d_celdas > radio_celdas:
                continue
            celda = grid.get((origen.col + dc, origen.fila + df))
            if celda is None or not _es_objeto_guiable(celda):
                continue
            if celda.celda_id in excluidos:
                continue
            ang = angulo_relativo(origen, celda, vec_mov)
            if clasificar_sector(ang) != sector:
                continue

            nombre = celda.nombre_objeto
            siempre = _hito_siempre_visible(nombre)

            if nombre not in por_entidad_raw:
                por_entidad_raw[nombre] = {
                    "visibles":       [],   # (d_celdas, ang, celda)
                    "total":          0,
                    "prioridad":      celda.prioridad,
                    "siempre_visible": siempre,
                }

            raw = por_entidad_raw[nombre]
            raw["total"] += 1

            # Test de bloqueo: los hitos altos pero pequeños (carteles,
            # rotondas, pasos) solo se ocultan por edificios/pabellones
            # (solo_grandes=True). El resto se bloquea con cualquier obstáculo.
            if BLOQUEO_VISUAL_ACTIVO:
                bloqueada = _hay_obstaculo_entre(
                    grid, origen, celda.col, celda.fila, nombre,
                    solo_grandes=siempre,
                )
            else:
                bloqueada = False
            if not bloqueada:
                raw["visibles"].append((d_celdas, ang, celda))

    # ── Paso 2: aplicar umbral de visibilidad y construir resultados ──────────
    por_entidad: dict[str, dict] = {}

    for nombre, raw in por_entidad_raw.items():
        visibles = raw["visibles"]
        total    = raw["total"]

        if BLOQUEO_VISUAL_ACTIVO:
            # Ratio de visibilidad: fracción de celdas no bloqueadas.
            # Si <30% de la masa de la entidad es visible → se considera oculta.
            # Se aplica también a los hitos siempre_visible: si un edificio
            # entero tapa el cartel, su ratio cae a 0% y queda descartado.
            ratio = len(visibles) / total if total > 0 else 0.0
            if ratio < UMBRAL_VISIBILIDAD:
                continue

        if not visibles:
            continue

        # Representar la entidad con la celda visible más cercana
        d_min, ang_min, celda_min = min(visibles, key=lambda t: t[0])
        por_entidad[nombre] = {
            "objeto":        nombre,
            "distancia_m":   round(d_min * CELL_SIZE_M, 1),
            "angulo_grados": round(ang_min, 1),
            "prioridad":     raw["prioridad"],
            "celda_id":      celda_min.celda_id,
            "col":           celda_min.col,
            "fila":          celda_min.fila,
            "_d":            d_min,
            "n_celdas":      len(visibles),
        }

    # Ordenar por distancia (más cercano primero), retirar campo auxiliar
    resultados = sorted(por_entidad.values(), key=lambda h: h["_d"])
    for h in resultados:
        h.pop("_d", None)
    return resultados


def buscar_en_corredor_extendido(grid: dict, ruta: list[Celda],
                                  origen: Celda, vec_mov: tuple[float, float],
                                  sector: str,
                                  ignorar_ids: Iterable[str] = ()
                                  ) -> Optional[tuple[Celda, float, float]]:
    """
    Último recurso: recorre TODA la ruta sin límite de distancia y devuelve el
    hito más cercano del sector pedido. Sólo cuentan celdas con es_ruta=True.
    """
    excluidos = set(ignorar_ids)
    candidatos: list[tuple[int, float, Celda, float]] = []
    for celda in ruta:
        if celda.celda_id == origen.celda_id:
            continue
        if not _es_objeto_guiable(celda):
            continue
        if celda.celda_id in excluidos:
            continue
        d = math.hypot(celda.col - origen.col, celda.fila - origen.fila)
        ang = angulo_relativo(origen, celda, vec_mov)
        if clasificar_sector(ang) != sector:
            continue
        candidatos.append((celda.prioridad, d, celda, ang))
    if not candidatos:
        return None
    candidatos.sort(key=lambda t: (t[0], t[1]))
    _, d, celda, ang = candidatos[0]
    return (celda, ang, d)


# ============================================================================
#  API PRINCIPAL
# ============================================================================

def analizar_entorno(grid: dict, ruta: list[Celda], idx_actual: int) -> dict:
    """
    Devuelve la descripción completa del entorno desde ruta[idx_actual]:

        {
          "celda_actual": "C_0010_0015",
          "col": 10, "fila": 15,
          "vector_movimiento": [0.0, 1.0],
          "angulo_avance_deg": 90.0,
          "entorno": {
             "delante": [
                 { "objeto": ..., "distancia_m": ..., "angulo_grados": ...,
                   "prioridad": ..., "barrido": 1, "n_celdas": ... },
                 ...
             ],
             "delante_derecha":   [...],
             "delante_izquierda": [...],
             "derecha":           [...],
             "izquierda":         [...],
             "detras":            [...]
          }
        }

    Para cada uno de los 6 sectores se devuelve la lista de TODAS las
    entidades (edificios, palmeras, carteles, …) detectadas en cualquiera
    de los tres barridos (B1=8m, B2=16m, B3=30m), agrupadas por nombre y
    ordenadas por distancia. Cada entidad lleva `barrido` indicando en qué
    radio se encontró por primera vez (sirve para saber a qué profundidad
    está: hito inmediato, medio o de fondo).
    """
    if not (0 <= idx_actual < len(ruta)):
        raise IndexError(f"idx_actual fuera de rango: {idx_actual}/{len(ruta)}")

    origen = ruta[idx_actual]
    vec_mov = vector_movimiento(ruta, idx_actual)

    # Si la celda origen pertenece a una entidad nombrada (no es Camino),
    # ignoramos las demás celdas del mismo nombre para no devolver el propio
    # edificio como "lo que tienes delante" cuando estás encima de él.
    ignorar_ids: list[str] = []
    if origen.nombre_objeto and _es_objeto_guiable(origen):
        ignorar_ids = [c.celda_id for c in grid.values()
                       if c.nombre_objeto == origen.nombre_objeto]

    resultado = {
        "celda_actual": origen.celda_id,
        "col": origen.col,
        "fila": origen.fila,
        "vector_movimiento": [round(vec_mov[0], 4), round(vec_mov[1], 4)],
        "angulo_avance_deg": round(math.degrees(math.atan2(vec_mov[1], vec_mov[0])), 1),
        "entorno": {},
    }

    for sector in SECTORES:
        # Hitos por entidad. Clave = nombre. Acumulamos n_celdas a través
        # de los tres barridos para tener el conteo total de celdas que la
        # entidad ocupa dentro de este sector.
        por_entidad: dict[str, dict] = {}

        for nivel, radio_m in enumerate(RADIOS_M, start=1):
            hitos_radio = buscar_en_sector(
                grid, origen, vec_mov, sector, radio_m, ignorar_ids
            )
            for h in hitos_radio:
                if h["objeto"] not in por_entidad:
                    h["barrido"] = nivel    # primer barrido en que apareció
                    por_entidad[h["objeto"]] = h
                else:
                    # Ya estaba: sumamos las celdas adicionales que el barrido
                    # mayor encontró (n_celdas del barrido más amplio incluye
                    # las del menor, así que nos quedamos con el máximo)
                    existente = por_entidad[h["objeto"]]
                    if h["n_celdas"] > existente["n_celdas"]:
                        existente["n_celdas"] = h["n_celdas"]

        # Lista final del sector. Orden:
        #   1. Hitos siempre-visibles primero (carteles, escaleras, etc.)
        #   2. Después los demás, por distancia ascendente
        def _clave(h):
            siempre = 0 if _hito_siempre_visible(h["objeto"]) else 1
            return (siempre, h["distancia_m"])

        resultado["entorno"][sector] = sorted(
            por_entidad.values(), key=_clave
        )

    return resultado


# ----- Agrupado a 4 macro-sectores (delante / derecha / izquierda / detrás) -----
#
# Para presentar las instrucciones al usuario los 6 sectores son demasiado
# granulares: un edificio largo puede aparecer simultáneamente en delante,
# delante-izquierda e izquierda. Esta función "colapsa" los 6 sectores en 4
# macro-sectores y, dentro de cada uno, mantiene cada entidad sólo UNA vez
# (con la distancia mínima vista en cualquiera de sus apariciones).
#
# Mapeo:
#   delante              → DELANTE
#   delante_derecha      → si la misma entidad ya está en DELANTE o DERECHA, se fusiona allí;
#                           si no, se asigna al sector con menor ángulo absoluto
#   delante_izquierda    → análogo (DELANTE o IZQUIERDA)
#   derecha              → DERECHA
#   izquierda            → IZQUIERDA
#   detras               → DETRAS

MACRO_SECTORES = ("delante", "derecha", "izquierda", "detras")

# Mapeo de los 6 sectores finos a los 4 macro-sectores. Los conos
# delante_derecha y delante_izquierda se fusionan con derecha/izquierda
# (no con delante), porque visualmente "ligeramente a la derecha" se
# percibe casi igual que "a la derecha pura": al final el peatón gira
# la cabeza para verlo.
_SECTOR_FINO_A_MACRO = {
    "delante":            "delante",
    "delante_derecha":    "derecha",
    "delante_izquierda":  "izquierda",
    "derecha":            "derecha",
    "izquierda":          "izquierda",
    "detras":             "detras",
}


def agrupar_entorno_simple(entorno_6: dict, *,
                            umbral_segundo_sector: float = 0.4
                            ) -> dict:
    """
    Reduce el entorno detallado de 6 sectores a 4 macro-sectores asignando
    cada entidad al macro-sector donde tiene MÁS CELDAS visibles.

    Funcionamiento:
      1. Para cada entidad, suma cuántas celdas suyas caen en cada
         macro-sector (sumando los conteos de los sectores finos que
         alimentan ese macro).
      2. La asigna al macro-sector con mayor conteo de celdas.
      3. Si un segundo macro-sector tiene un conteo grande (≥
         `umbral_segundo_sector` × del primero), también la conserva ahí.
         Por defecto 40%.

    Esto hace que un edificio que envuelve al peatón aparezca en los
    sectores donde realmente domina visualmente, no en todos a la vez.
    """
    # Conteo y mejores datos por entidad → macro-sector
    # Estructura: por_entidad[nombre] = {
    #   'celdas_por_macro': {'delante': N, 'derecha': N, ...},
    #   'mejor_distancia':  float,
    #   'prioridad':        int,
    #   'sectores_origen':  set
    # }
    por_entidad: dict[str, dict] = {}

    for sector_fino in SECTORES:
        macro = _SECTOR_FINO_A_MACRO[sector_fino]
        for h in entorno_6.get(sector_fino) or []:
            n_celdas = h.get("n_celdas", 1)
            d = h.get("distancia_m", 999)
            entrada = por_entidad.setdefault(h["objeto"], {
                "objeto":         h["objeto"],
                "prioridad":      h["prioridad"],
                "celdas_por_macro": {m: 0 for m in MACRO_SECTORES},
                "mejor_distancia": d,
                "barrido_min":    h.get("barrido", 1),
                "sectores_origen": set(),
            })
            entrada["celdas_por_macro"][macro] += n_celdas
            if d < entrada["mejor_distancia"]:
                entrada["mejor_distancia"] = d
            entrada["barrido_min"] = min(entrada["barrido_min"],
                                          h.get("barrido", 1))
            entrada["sectores_origen"].add(sector_fino)

    salida: dict[str, list[dict]] = {s: [] for s in MACRO_SECTORES}

    for nombre, info in por_entidad.items():
        # Ordenar macros por cantidad de celdas, descendente
        ranking = sorted(info["celdas_por_macro"].items(),
                          key=lambda kv: -kv[1])
        max_macro, max_celdas = ranking[0]
        if max_celdas == 0:
            continue

        # Macro principal: donde más celdas tiene
        macros_asignados = [max_macro]

        # Macro secundario: si tiene una proporción suficiente del primero
        for macro, celdas in ranking[1:]:
            if celdas == 0:
                break
            if celdas / max_celdas >= umbral_segundo_sector:
                macros_asignados.append(macro)
                break  # como mucho 2 macros

        for macro in macros_asignados:
            salida[macro].append({
                "objeto":          nombre,
                "prioridad":       info["prioridad"],
                "distancia_m":     info["mejor_distancia"],
                "barrido":         info["barrido_min"],
                "n_celdas_macro":  info["celdas_por_macro"][macro],
                "n_celdas_total":  sum(info["celdas_por_macro"].values()),
                "porcentaje":      round(
                    100 * info["celdas_por_macro"][macro]
                        / sum(info["celdas_por_macro"].values()), 0
                ),
                "sectores_origen": sorted(info["sectores_origen"]),
            })

    # Ordenar cada macro-sector por:
    #   1. Hitos siempre-visibles primero (carteles, pasos, rotondas)
    #   2. Después por prioridad ascendente (P1 antes que P2 antes que P3)
    #   3. Y por celdas en este macro descendente (más masa = más relevante)
    def _clave_orden(h: dict) -> tuple:
        siempre = 0 if _hito_siempre_visible(h["objeto"]) else 1
        return (siempre, h["prioridad"], -h["n_celdas_macro"])

    for m in MACRO_SECTORES:
        salida[m].sort(key=_clave_orden)

    return salida


def _consolidar_hitos_recorrido(muestras_entorno: list[dict]) -> dict:
    """
    Toma N muestras del entorno tomadas en distintos puntos de un tramo y
    devuelve, por sector, la lista de hitos que aparecen de forma
    persistente. Cada muestra trae para cada sector una LISTA de hitos
    (todos los detectados en cualquier barrido), no uno solo.

    Reglas:
      - Un hito cuenta como visible si aparece en ≥ 50% de las muestras.
      - Se conserva el rango de distancias (mínima y máxima vistas) y la
        prioridad. Los hitos se ordenan por prioridad ascendente y dentro
        de la misma prioridad por distancia mínima ascendente.
    """
    n_muestras = len(muestras_entorno) or 1
    consolidado: dict = {}

    for sector in SECTORES:
        contador: dict[str, dict] = {}
        for muestra in muestras_entorno:
            hitos_sector = muestra.get(sector) or []
            for info in hitos_sector:
                nombre = info["objeto"]
                if nombre not in contador:
                    contador[nombre] = {
                        "objeto":         nombre,
                        "prioridad":      info["prioridad"],
                        "apariciones":    0,
                        "distancia_min":  info["distancia_m"],
                        "distancia_max":  info["distancia_m"],
                    }
                c = contador[nombre]
                c["apariciones"] += 1
                c["distancia_min"] = min(c["distancia_min"], info["distancia_m"])
                c["distancia_max"] = max(c["distancia_max"], info["distancia_m"])

        persistentes = [
            {
                "objeto":          c["objeto"],
                "prioridad":       c["prioridad"],
                "persistencia":    round(c["apariciones"] / n_muestras, 2),
                "distancia_min_m": round(c["distancia_min"], 1),
                "distancia_max_m": round(c["distancia_max"], 1),
            }
            for c in contador.values()
            if c["apariciones"] / n_muestras >= 0.5
        ]
        persistentes.sort(key=lambda h: (h["prioridad"], h["distancia_min_m"]))
        consolidado[sector] = persistentes

    return consolidado


def _muestrear_recorrido(grid: dict, camino: list[Celda],
                          i_orig: int, i_dest: int) -> list[dict]:
    """
    Calcula el entorno en varios puntos intermedios del tramo i_orig→i_dest
    y devuelve la lista de entornos muestreados. Incluye también origen y
    destino para abarcar todo el avance.
    """
    n_segmentos = i_dest - i_orig
    if n_segmentos < 1:
        return []
    indices_muestra = {i_orig, i_dest}
    for pct in PUNTOS_MUESTREO_TRAMO:
        idx = i_orig + int(round(n_segmentos * pct))
        idx = max(i_orig, min(idx, i_dest))
        indices_muestra.add(idx)

    muestras = []
    for idx in sorted(indices_muestra):
        muestras.append(analizar_entorno(grid, camino, idx)["entorno"])
    return muestras


# ============================================================================
#  TRAMOS ENTRE ANCLAJES (inicial + checkpoints + final)
# ============================================================================
#
# El bot habla con el usuario sólo en los ANCLAJES del camino: la celda
# inicial, los puntos marcados con es_checkpoint=N, y la celda final. Entre
# anclaje y anclaje el usuario simplemente camina. Para cada par consecutivo
# de anclajes se computa el TRAMO: distancia recorrida, tiempo estimado y
# waypoints intermedios. Esto permite al runtime:
#   - dar al usuario una expectativa de tiempo ("llegarás en ~25 segundos")
#   - detectar si tarda mucho más de lo previsto y disparar reubicación
#   - identificar tramos demasiado largos que pidan otro checkpoint en QGIS
#
# IMPORTANTE: el orden de los anclajes se determina por `numero_ruta`, NO por
# el valor numérico de es_checkpoint, para que la cadena sobreviva a typos en
# QGIS (p. ej. dos celdas marcadas como cp=1 por error).

def _es_anclaje(c: Celda) -> bool:
    return c.es_inicial or c.es_final or c.numero_checkpoint is not None


def _tipo_anclaje(c: Celda) -> str:
    if c.es_inicial:                   return "inicial"
    if c.es_final:                     return "final"
    if c.numero_checkpoint is not None: return f"checkpoint_{c.numero_checkpoint}"
    return "intermedio"


def construir_tramos(grid: dict, camino: list[Celda]) -> list[dict]:
    """
    Devuelve la lista de tramos entre anclajes consecutivos del camino.
    Cada tramo incluye distancia caminada, tiempo estimado, waypoints
    intermedios y el entorno completo de la celda destino (lo que el usuario
    debería ver al llegar).
    """
    anclajes_idx = [i for i, c in enumerate(camino) if _es_anclaje(c)]
    if len(anclajes_idx) < 2:
        # Sin anclajes suficientes: degradar a "todo el camino" como un tramo
        anclajes_idx = [0, len(camino) - 1] if len(camino) >= 2 else []

    tramos: list[dict] = []
    for k in range(len(anclajes_idx) - 1):
        i_orig = anclajes_idx[k]
        i_dest = anclajes_idx[k + 1]
        c_orig = camino[i_orig]
        c_dest = camino[i_dest]

        # Distancia caminada en metros: suma de los segmentos waypoint→waypoint
        d_metros = 0.0
        for j in range(i_orig, i_dest):
            a, b = camino[j], camino[j + 1]
            d_metros += math.hypot(b.col - a.col, b.fila - a.fila) * CELL_SIZE_M

        d_celdas = d_metros / CELL_SIZE_M
        tiempo_s = d_metros / VELOCIDAD_M_S
        intermedios = [camino[j].numero_ruta for j in range(i_orig + 1, i_dest)
                       if camino[j].numero_ruta is not None]

        # Entorno del destino: lo que el usuario debe ver para confirmar llegada
        entorno_dest = analizar_entorno(grid, camino, i_dest)

        # Vista del recorrido: hitos que persisten visibles mientras avanza
        muestras = _muestrear_recorrido(grid, camino, i_orig, i_dest)
        vista_recorrido = _consolidar_hitos_recorrido(muestras)

        # Check-ins automáticos: el bot pregunta "¿vas bien?" cada N segundos
        # durante el tramo. Sólo se generan si el tramo dura más que el
        # propio intervalo (si no, no hace falta interrumpir).
        check_ins = []
        if tiempo_s > INTERVALO_CHECK_IN_S:
            t = INTERVALO_CHECK_IN_S
            while t < tiempo_s - INTERVALO_CHECK_IN_S / 2:
                pct = t / tiempo_s
                idx_check = i_orig + int(round((i_dest - i_orig) * pct))
                celda_check = camino[max(i_orig, min(idx_check, i_dest))]
                check_ins.append({
                    "segundo":     int(t),
                    "metros":      round(t * VELOCIDAD_M_S, 1),
                    "porcentaje":  round(pct, 2),
                    "celda_id":    celda_check.celda_id,
                    "numero_ruta": celda_check.numero_ruta,
                })
                t += INTERVALO_CHECK_IN_S

        tramos.append({
            "indice":                 k + 1,
            "origen": {
                "tipo":               _tipo_anclaje(c_orig),
                "celda_id":           c_orig.celda_id,
                "col":                c_orig.col,
                "fila":               c_orig.fila,
                "numero_ruta":        c_orig.numero_ruta,
                "numero_checkpoint":  c_orig.numero_checkpoint,
            },
            "destino": {
                "tipo":               _tipo_anclaje(c_dest),
                "celda_id":           c_dest.celda_id,
                "col":                c_dest.col,
                "fila":               c_dest.fila,
                "numero_ruta":        c_dest.numero_ruta,
                "numero_checkpoint":  c_dest.numero_checkpoint,
            },
            "waypoints_intermedios":  intermedios,
            "n_segmentos":            i_dest - i_orig,
            "distancia_metros":       round(d_metros, 1),
            "distancia_celdas":       round(d_celdas, 1),
            "tiempo_estimado_s":      round(tiempo_s, 0),
            "supera_umbral":          tiempo_s > TIEMPO_TRAMO_MAX_S,
            # Lo que ve el usuario MIENTRAS avanza (consolidado de muestras)
            "vista_recorrido":        vista_recorrido,
            "n_muestras":             len(muestras),
            # Lo que el usuario debe ver al LLEGAR (entorno del destino)
            "entorno_destino":        entorno_dest["entorno"],
            "vector_avance_destino":  entorno_dest["vector_movimiento"],
            # Cuándo el bot pregunta "¿vas bien?" durante el avance
            "check_ins":              check_ins,
        })

    return tramos


def imprimir_tramos(tramos: list[dict]) -> None:
    """Resumen humano de los tramos por consola."""
    print("=" * 80)
    print(f"  TRAMOS DE LA RUTA  (velocidad: {VELOCIDAD_M_S} m/s, "
          f"check-in cada {INTERVALO_CHECK_IN_S} s)")
    print("=" * 80)
    total_m = 0.0
    total_s = 0.0
    for t in tramos:
        total_m += t["distancia_metros"]
        total_s += t["tiempo_estimado_s"]
        aviso = "  ⚠ tramo largo" if t["supera_umbral"] else ""
        print(f"\n  Tramo {t['indice']}:  {t['origen']['tipo']:<14} → {t['destino']['tipo']}")
        print(f"     ({t['origen']['col']:>3},{t['origen']['fila']:>3}) → "
              f"({t['destino']['col']:>3},{t['destino']['fila']:>3})    "
              f"waypoints intermedios: {len(t['waypoints_intermedios'])}")
        print(f"     distancia: {t['distancia_metros']:>6.1f} m  ({t['distancia_celdas']:.1f} celdas)"
              f"     tiempo: {t['tiempo_estimado_s']:>4.0f} s{aviso}")

        # Vista del recorrido: lo que el usuario ve MIENTRAS avanza
        vista = t["vista_recorrido"]
        hay_vista = any(vista.get(s) for s in vista)
        if hay_vista:
            print(f"     mientras avanzas:")
            for sector in SECTORES:
                hitos_sector = vista.get(sector) or []
                if not hitos_sector:
                    continue
                print(f"        {sector:<18}:")
                for info in hitos_sector[:3]:   # como mucho 3 por sector en print
                    d_min = info["distancia_min_m"]
                    d_max = info["distancia_max_m"]
                    rango = f"{d_min:.0f}-{d_max:.0f} m" if d_min != d_max else f"{d_min:.0f} m"
                    pct = int(info["persistencia"] * 100)
                    print(f"           · {info['objeto'][:46]:<46} "
                          f"({rango}, P{info['prioridad']}, visible {pct}%)")

        # Hito de llegada (primer hito en sector "delante" del destino)
        delante_dest = t["entorno_destino"].get("delante") or []
        if delante_dest:
            primero = delante_dest[0]
            print(f"     al llegar verás: {primero['objeto']} "
                  f"(a {primero['distancia_m']:.1f} m, P{primero['prioridad']})")

        # Check-ins
        if t["check_ins"]:
            cad = ", ".join(f"{c['segundo']}s" for c in t["check_ins"])
            print(f"     check-ins programados: {cad}")

    print(f"\n{'-' * 80}")
    print(f"  Total: {total_m:.1f} m   {total_s:.0f} s ({total_s/60:.1f} min)   "
          f"{len(tramos)} tramos")




def _construir_demo() -> tuple[dict, list[Celda]]:
    """
    Escena sintética con ruta en L para validar las rotaciones de sector.
        Tramo 1: (10,10) → (10,30)   [hacia el sur,  vector (0, 1)]
        Tramo 2: (10,30) → (30,30)   [hacia el este, vector (1, 0)]

    Hitos (col, fila):
        - "Edificio Ingeniería"  cols 14..18, filas 12..18  (este del tramo 1)
        - "Pabellón Pádel"       cols  2..6,  filas 12..18  (oeste del tramo 1)
        - "Rotonda Central"      cols 18..22, filas 33..37  (sur del tramo 2)
        - "Palmeras"             cols 18..22, filas 24..28  (norte del tramo 2)
        - "Cartel Información"   celda (33, 30)             (este del fin)
    """
    grid: dict[tuple[int, int], Celda] = {}

    def añadir(col: int, fila: int, nombre: str, prioridad: int,
               es_ruta: bool = False, numero_ruta: Optional[int] = None):
        cid = f"C_{col:04d}_{fila:04d}"
        grid[(col, fila)] = Celda(cid, col, fila, nombre, prioridad,
                                  es_ruta=es_ruta, transitable=True,
                                  numero_ruta=numero_ruta)

    # Hitos
    for c in range(14, 19):
        for f in range(12, 19):
            añadir(c, f, "Edificio Ingeniería", 2)
    for c in range(2, 7):
        for f in range(12, 19):
            añadir(c, f, "Pabellón Pádel", 2)
    for c in range(18, 23):
        for f in range(33, 38):
            añadir(c, f, "Rotonda Central", 1)
    for c in range(18, 23):
        for f in range(24, 29):
            añadir(c, f, "Palmeras", 3)
    añadir(33, 30, "Cartel Información", 1)

    # Ruta en L (sobreescribe celdas con "Camino")
    ruta: list[Celda] = []
    k = 0
    for f in range(10, 31):                 # tramo 1: sur
        cid = f"C_{10:04d}_{f:04d}"
        celda = Celda(cid, 10, f, "Camino", 3, es_ruta=True,
                      transitable=True, numero_ruta=k + 1)
        grid[(10, f)] = celda
        ruta.append(celda)
        k += 1
    for c in range(11, 31):                 # tramo 2: este
        cid = f"C_{c:04d}_{30:04d}"
        celda = Celda(cid, c, 30, "Camino", 3, es_ruta=True,
                      transitable=True, numero_ruta=k + 1)
        grid[(c, 30)] = celda
        ruta.append(celda)
        k += 1

    return grid, ruta


def _ejecutar_demo():
    grid, ruta = _construir_demo()
    print("=" * 78)
    print(f"  DEMO  —  grid={len(grid)} celdas    ruta={len(ruta)} celdas (en L)")
    print(f"          tramo 1: col 10, filas 10→30 (sur)")
    print(f"          tramo 2: filas 30, cols 10→30 (este)")
    print("=" * 78)

    # Puntos representativos a lo largo de la ruta
    casos = [
        (0,  "inicio del tramo 1"),
        (5,  "tramo 1, justo al lado de Edificio y Pabellón"),
        (15, "tramo 1, ya cerca de la curva"),
        (21, "tramo 2, justo después de la curva"),
        (30, "tramo 2, llegando al final"),
        (40, "última celda de la ruta"),
    ]

    for idx, descr in casos:
        if idx >= len(ruta):
            continue
        res = analizar_entorno(grid, ruta, idx)
        print(f"\n— idx={idx:>2}  {res['celda_actual']}  ({descr})")
        print(f"    avance = {res['angulo_avance_deg']:>5.1f}°"
              f"   vector = ({res['vector_movimiento'][0]:+.2f}, "
              f"{res['vector_movimiento'][1]:+.2f})")
        for sector in ("delante", "derecha", "izquierda", "detras"):
            info = res["entorno"][sector]
            if info is None:
                print(f"      {sector:<10} : (sin hito)")
            else:
                etiqueta = f"barrido_{info['nivel_barrido']}" \
                           if info["nivel_barrido"] > 0 else "corredor_ext"
                print(f"      {sector:<10} : "
                      f"{info['objeto']:<22} "
                      f"d={info['distancia_m']:>5.1f} m   "
                      f"ang={info['angulo_grados']:+6.1f}°   "
                      f"P{info['prioridad']}   "
                      f"({etiqueta})")


# ============================================================================
#  CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Analizador geométrico del entorno de una celda (sin LLM)."
    )
    parser.add_argument("--grid", type=Path, default=Path("data/grid_navegacion.json"),
                        help="Ruta a grid_navegacion.json (salida del Script 1).")
    parser.add_argument("--ruta", type=Path, default=Path("data/ruta_procesada.json"),
                        help="Ruta a ruta_procesada.json (salida del Script 1).")
    parser.add_argument("--ruta-geojson", type=Path, default=None,
                        help="Alternativa: leer directamente Ruta.geojson y construir "
                             "el camino caminado (inicial → numero_ruta 1..N → final). "
                             "Usar esto si aún no se ha pasado por el Script 1.")
    parser.add_argument("--idx", type=int, default=0,
                        help="Índice (0-based) de la celda en la lista de ruta.")
    parser.add_argument("--todos", action="store_true",
                        help="Analiza todas las celdas y guarda un JSON con todo el entorno.")
    parser.add_argument("--salida", type=Path, default=Path("data/entorno_por_celda.json"),
                        help="Archivo de salida para --todos.")
    parser.add_argument("--demo", action="store_true",
                        help="Ejecuta una demo sintética para validar el algoritmo.")
    parser.add_argument("--tramos", action="store_true",
                        help="Calcula los tramos entre anclajes (inicial + checkpoints + final). "
                             "Imprime resumen y, si se pasa --salida, guarda JSON.")
    args = parser.parse_args()

    if args.demo:
        _ejecutar_demo()
        return

    grid = cargar_grid(args.grid)
    if args.ruta_geojson is not None:
        ruta = cargar_camino_desde_geojson(args.ruta_geojson)
        print(f"  (camino caminado: {len(ruta)} celdas, ordenadas por numero_ruta)")
    else:
        ruta = cargar_ruta(args.ruta)

    if args.tramos:
        tramos = construir_tramos(grid, ruta)
        imprimir_tramos(tramos)
        if args.salida and args.salida != Path("data/entorno_por_celda.json"):
            args.salida.parent.mkdir(parents=True, exist_ok=True)
            args.salida.write_text(
                json.dumps(tramos, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"\n✓ Volcados {len(tramos)} tramos a {args.salida}")
        return

    if args.todos:
        salida = [analizar_entorno(grid, ruta, i) for i in range(len(ruta))]
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        args.salida.write_text(
            json.dumps(salida, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"✓ Volcadas {len(salida)} celdas a {args.salida}")
    else:
        res = analizar_entorno(grid, ruta, args.idx)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
