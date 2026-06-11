#!/usr/bin/env python3
"""
importar_a_neo4j.py  v2 - mapa completo con fingerprinting de visibilidad
================================================================================
Importa el grafo de conocimiento de navegacion del Campus EITE a Neo4j.

NODOS:
    (:PuntoCamino)   -- todos los puntos de la ruta (42 waypoints)
                        los que son anclajes tambien tienen etiqueta :Checkpoint
    (:Hito)          -- landmark del campus con centroide y masa
    (:Tramo)         -- segmento entre dos checkpoints
    (:Instruccion)   -- texto de guiado por tramo

RELACIONES:
    (PuntoCamino)-[:SIGUIENTE_PASO  {distancia_m}]         ->(PuntoCamino)
    (PuntoCamino)-[:VE              {sector, distancia_m,
                                     barrido, n_celdas}]   ->(Hito)
    (PuntoCamino)-[:NO_VE           {razon, distancia_m}]  ->(Hito)
    (PuntoCamino)-[:ORIGEN_DE]                             ->(Tramo)
    (PuntoCamino)-[:DESTINO_DE]                            ->(Tramo)
    (Tramo)      -[:TIENE_INSTRUCCION]                     ->(Instruccion)

RAZONES en NO_VE:
    "fuera_de_rango"  -- distancia > radio B3 (40 m), imposible verlo
    "bloqueado"       -- dentro del radio pero tapado por obstaculos (< 30%)

USO:
    py importar_a_neo4j.py                        # importacion estandar
    py importar_a_neo4j.py --limpiar              # borra el grafo antes
    py importar_a_neo4j.py --llm groq_keys.json   # instrucciones con LLM
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

try:
    from neo4j import GraphDatabase
except ImportError:
    print("ERROR: py -m pip install neo4j")
    raise

_PROJ_DIR = Path(__file__).parent.parent
if str(_PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJ_DIR))

import analizador_entorno_geometrico as A
import generador_instrucciones as G


# ============================================================================
#  CONFIGURACION
# ============================================================================

NEO4J_URI      = "bolt://127.0.0.1:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "<TU_PASSWORD_NEO4J>"
NEO4J_DATABASE = "nav.eitedb"

DEFAULT_MAPA = _PROJ_DIR / "Mapa.geojson"
DEFAULT_RUTA = _PROJ_DIR / "Ruta.geojson"

RADIO_MAX_M = A.RADIOS_M[-1]   # 40 m - umbral fuera_de_rango


# ============================================================================
#  CARGA DE DATOS
# ============================================================================

def _cargar_grid(path_mapa: Path) -> dict:
    with open(path_mapa, encoding="utf-8") as f:
        mapa = json.load(f)
    raw: dict = {}
    for feat in mapa["features"]:
        p = feat["properties"]
        if not (p.get("nombre_objeto") or p.get("transitable") == 1
                or p.get("es_ruta") == 1 or p.get("es_landmark") == 1
                or p.get("es_obstaculo") == 1):
            continue
        clave = (p["col"], p["fila"])
        if clave not in raw:
            raw[clave] = dict(p)
        else:
            ex = raw[clave]
            if not ex.get("nombre_objeto") and p.get("nombre_objeto"):
                ex["nombre_objeto"]    = p["nombre_objeto"]
                ex["prioridad_objeto"] = p.get("prioridad_objeto")
            for flag in ("es_obstaculo", "transitable", "es_ruta",
                         "es_landmark", "es_inicial", "es_final"):
                if p.get(flag) == 1:
                    ex[flag] = 1
            if p.get("tipo_superficie") and not ex.get("tipo_superficie"):
                ex["tipo_superficie"] = p["tipo_superficie"]
            if p.get("numero_ruta") and not ex.get("numero_ruta"):
                ex["numero_ruta"] = p["numero_ruta"]
            if p.get("es_checkpoint") and not ex.get("es_checkpoint"):
                ex["es_checkpoint"] = p["es_checkpoint"]
    return {k: A._normalizar_celda(v) for k, v in raw.items()}


def _extraer_hitos(grid: dict) -> list[dict]:
    """Agrega celdas por nombre_objeto y calcula centroide de cada hito."""
    por_nombre: dict[str, dict] = {}
    for (col, fila), celda in grid.items():
        nombre = celda.nombre_objeto
        if not nombre or nombre.lower() == "camino":
            continue
        if nombre not in por_nombre:
            por_nombre[nombre] = {
                "nombre_raw":      nombre,
                "nombre":          G.nombre_humano(nombre),
                "prioridad":       celda.prioridad,
                "es_obstaculo":    celda.es_obstaculo,
                "tipo_superficie": celda.tipo_superficie or "",
                "cols": [], "filas": [],
            }
        por_nombre[nombre]["cols"].append(col)
        por_nombre[nombre]["filas"].append(fila)

    hitos = []
    for info in por_nombre.values():
        cols  = info.pop("cols")
        filas = info.pop("filas")
        info["col_centro"]  = round(sum(cols)  / len(cols),  1)
        info["fila_centro"] = round(sum(filas) / len(filas), 1)
        info["n_celdas"]    = len(cols)
        hitos.append(info)
    return hitos


def _tipo_waypoint(c, i: int) -> str:
    if c.es_inicial:
        return "INICIAL"
    if c.es_final:
        return "FINAL"
    if c.numero_checkpoint is not None:
        return f"CP{c.numero_checkpoint}"
    return f"wp{i}"


# ============================================================================
#  CALCULOS DE VISIBILIDAD
# ============================================================================

def _visibilidad_completa(grid: dict, camino: list,
                           hitos: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Para cada punto del camino calcula:
      - ve_rels  : (punto, hito, sector, distancia_m, barrido, n_celdas)
      - nove_rels: (punto, hito, razon, distancia_m_euclidea)

    Usa los 6 sectores del analizador para detectar visibilidad,
    luego agrupa a 4 macro-sectores para las relaciones VE.
    El complemento (hitos no visibles) forma las relaciones NO_VE.
    """
    # Indice rapido nombre_raw -> centroide
    centroides = {h["nombre_raw"]: (h["col_centro"], h["fila_centro"])
                  for h in hitos}
    todos_nombres = set(centroides)

    ve_rels   = []
    nove_rels = []

    total = len(camino)
    for i, c in enumerate(camino):
        print(f"\r    Punto {i+1:>3}/{total} ({_tipo_waypoint(c, i):<10})", end="", flush=True)

        # Visibilidad real en 6 sectores (con ratio 30%)
        res6     = A.analizar_entorno(grid, camino, i)["entorno"]
        visibles = set()
        for sector in A.SECTORES:
            for h in (res6.get(sector) or []):
                visibles.add(h["objeto"])

        # Agrupar a 4 macro-sectores; deduplicar por (punto, hito) conservando
        # el sector con más celdas (masa dominante).
        env4 = A.agrupar_entorno_simple(res6, umbral_segundo_sector=0.4)
        candidatos: dict[str, dict] = {}
        for sector in A.MACRO_SECTORES:
            for h in (env4.get(sector) or []):
                raw = h["objeto"]
                n_c = h.get("n_celdas_macro", 1)
                if raw not in candidatos or n_c > candidatos[raw]["n_celdas"]:
                    candidatos[raw] = {
                        "punto_id":    c.celda_id,
                        "nombre_raw":  raw,
                        "sector":      sector,
                        "distancia_m": h["distancia_m"],
                        "barrido":     h.get("barrido", 1),
                        "n_celdas":    n_c,
                    }
        ve_rels.extend(candidatos.values())

        # NO_VE: hitos que existen pero no se ven desde este punto
        no_visibles = todos_nombres - visibles
        for nombre_raw in no_visibles:
            col_c, fila_c = centroides[nombre_raw]
            dist_celdas   = math.hypot(col_c - c.col, fila_c - c.fila)
            dist_m        = round(dist_celdas * A.CELL_SIZE_M, 1)
            razon = "fuera_de_rango" if dist_m > RADIO_MAX_M else "bloqueado"
            nove_rels.append({
                "punto_id":   c.celda_id,
                "nombre_raw": nombre_raw,
                "razon":      razon,
                "distancia_m": dist_m,
            })

    print()  # nueva linea tras el progreso
    return ve_rels, nove_rels


# ============================================================================
#  ESQUEMA
# ============================================================================

def _crear_esquema(session) -> None:
    ddl = [
        "CREATE CONSTRAINT pc_id IF NOT EXISTS "
        "FOR (p:PuntoCamino) REQUIRE p.id IS UNIQUE",

        "CREATE CONSTRAINT hito_nombre_raw IF NOT EXISTS "
        "FOR (h:Hito) REQUIRE h.nombre_raw IS UNIQUE",

        "CREATE CONSTRAINT tramo_indice IF NOT EXISTS "
        "FOR (t:Tramo) REQUIRE t.indice IS UNIQUE",

        "CREATE CONSTRAINT instruccion_tramo IF NOT EXISTS "
        "FOR (i:Instruccion) REQUIRE i.tramo_indice IS UNIQUE",

        "CREATE INDEX pc_tipo IF NOT EXISTS "
        "FOR (p:PuntoCamino) ON (p.tipo)",

        "CREATE INDEX pc_numero_ruta IF NOT EXISTS "
        "FOR (p:PuntoCamino) ON (p.numero_ruta)",

        "CREATE INDEX hito_prioridad IF NOT EXISTS "
        "FOR (h:Hito) ON (h.prioridad)",
    ]
    for stmt in ddl:
        try:
            session.run(stmt)
        except Exception:
            pass
    print("  OK esquema")


# ============================================================================
#  IMPORTACION DE NODOS
# ============================================================================

def _import_hitos(session, hitos: list[dict]) -> None:
    session.run(
        """
        UNWIND $rows AS h
        MERGE (n:Hito {nombre_raw: h.nombre_raw})
        SET n.nombre          = h.nombre,
            n.prioridad       = h.prioridad,
            n.es_obstaculo    = h.es_obstaculo,
            n.tipo_superficie = h.tipo_superficie,
            n.col_centro      = h.col_centro,
            n.fila_centro     = h.fila_centro,
            n.n_celdas        = h.n_celdas
        """,
        rows=hitos,
    )
    print(f"  OK {len(hitos)} hitos")


def _import_puntos_camino(session, camino: list) -> None:
    """
    Importa TODOS los waypoints como :PuntoCamino.
    Los que son anclajes (INICIAL, CPx, FINAL) reciben ademas la etiqueta :Checkpoint.
    """
    rows = []
    for i, c in enumerate(camino):
        es_anclaje = (c.es_inicial or c.es_final
                      or c.numero_checkpoint is not None)
        rows.append({
            "id":                c.celda_id,
            "tipo":              _tipo_waypoint(c, i),
            "col":               c.col,
            "fila":              c.fila,
            "numero_ruta":       i,            # posicion 0-based en el camino
            "numero_ruta_mapa":  c.numero_ruta,  # numero_ruta del GeoJSON
            "es_checkpoint":     es_anclaje,
            "numero_checkpoint": c.numero_checkpoint,
            "es_inicial":        c.es_inicial,
            "es_final":          c.es_final,
        })

    # Nodos PuntoCamino (todos)
    session.run(
        """
        UNWIND $rows AS p
        MERGE (n:PuntoCamino {id: p.id})
        SET n.tipo               = p.tipo,
            n.col                = p.col,
            n.fila               = p.fila,
            n.numero_ruta        = p.numero_ruta,
            n.numero_ruta_mapa   = p.numero_ruta_mapa,
            n.es_checkpoint      = p.es_checkpoint,
            n.numero_checkpoint  = p.numero_checkpoint,
            n.es_inicial         = p.es_inicial,
            n.es_final           = p.es_final
        """,
        rows=rows,
    )

    # Etiqueta adicional :Checkpoint a los anclajes
    session.run(
        """
        MATCH (n:PuntoCamino)
        WHERE n.es_checkpoint = true
        SET n:Checkpoint
        """,
    )

    # Cadena SIGUIENTE_PASO celda a celda
    pasos = []
    for i in range(len(camino) - 1):
        a = camino[i]
        b = camino[i + 1]
        dist_m = round(math.hypot(b.col - a.col, b.fila - a.fila) * A.CELL_SIZE_M, 1)
        pasos.append({
            "id_a":      a.celda_id,
            "id_b":      b.celda_id,
            "distancia_m": dist_m,
        })
    session.run(
        """
        UNWIND $pasos AS p
        MATCH (a:PuntoCamino {id: p.id_a})
        MATCH (b:PuntoCamino {id: p.id_b})
        MERGE (a)-[r:SIGUIENTE_PASO]->(b)
        SET r.distancia_m = p.distancia_m
        """,
        pasos=pasos,
    )

    n_anclajes = sum(1 for r in rows if r["es_checkpoint"])
    print(f"  OK {len(rows)} puntos de camino "
          f"({n_anclajes} checkpoints + {len(rows)-n_anclajes} waypoints) "
          f"+ {len(pasos)} relaciones SIGUIENTE_PASO")


def _import_tramos(session, tramos: list[dict]) -> None:
    rows = [
        {
            "indice":        t["indice"],
            "distancia_m":   t["distancia_metros"],
            "tiempo_s":      int(t["tiempo_estimado_s"]),
            "supera_umbral": t.get("supera_umbral", False),
            "id_origen":     t["origen"]["celda_id"],
            "id_destino":    t["destino"]["celda_id"],
        }
        for t in tramos
    ]
    session.run(
        """
        UNWIND $rows AS t
        MERGE (tr:Tramo {indice: t.indice})
        SET tr.distancia_m   = t.distancia_m,
            tr.tiempo_s      = t.tiempo_s,
            tr.supera_umbral = t.supera_umbral
        WITH tr, t
        MATCH (ori:PuntoCamino  {id: t.id_origen})
        MATCH (dest:PuntoCamino {id: t.id_destino})
        MERGE (ori)-[:ORIGEN_DE]->(tr)
        MERGE (dest)-[:DESTINO_DE]->(tr)
        """,
        rows=rows,
    )
    print(f"  OK {len(rows)} tramos")


def _import_instrucciones(session, instrucciones: list[dict]) -> None:
    rows = [
        {
            "tramo_indice":   i["indice"],
            "parte1":         i.get("parte1", ""),
            "parte2":         i.get("parte2", ""),
            "parte3":         i.get("parte3", ""),
            "texto_completo": i.get("instruccion_completa", ""),
            "uso_llm":        i.get("uso_llm", False),
            "origen":         i.get("origen", ""),
            "destino":        i.get("destino", ""),
        }
        for i in instrucciones
    ]
    session.run(
        """
        UNWIND $rows AS i
        MATCH (t:Tramo {indice: i.tramo_indice})
        MERGE (ins:Instruccion {tramo_indice: i.tramo_indice})
        SET ins.parte1         = i.parte1,
            ins.parte2         = i.parte2,
            ins.parte3         = i.parte3,
            ins.texto_completo = i.texto_completo,
            ins.uso_llm        = i.uso_llm,
            ins.origen         = i.origen,
            ins.destino        = i.destino
        MERGE (t)-[:TIENE_INSTRUCCION]->(ins)
        """,
        rows=rows,
    )
    print(f"  OK {len(rows)} instrucciones")


# ============================================================================
#  IMPORTACION DE VISIBILIDAD  (VE + NO_VE)
# ============================================================================

def _import_ve(session, ve_rels: list[dict]) -> None:
    session.run(
        """
        UNWIND $rels AS r
        MATCH (p:PuntoCamino {id: r.punto_id})
        MATCH (h:Hito {nombre_raw: r.nombre_raw})
        MERGE (p)-[rel:VE {sector: r.sector}]->(h)
        SET rel.distancia_m = r.distancia_m,
            rel.barrido     = r.barrido,
            rel.n_celdas    = r.n_celdas
        """,
        rels=ve_rels,
    )
    print(f"  OK {len(ve_rels)} relaciones VE")


def _import_nove(session, nove_rels: list[dict]) -> None:
    # Escribir en lotes de 500 para no saturar la memoria de la sesion
    BATCH = 500
    total = 0
    for i in range(0, len(nove_rels), BATCH):
        lote = nove_rels[i:i + BATCH]
        session.run(
            """
            UNWIND $rels AS r
            MATCH (p:PuntoCamino {id: r.punto_id})
            MATCH (h:Hito {nombre_raw: r.nombre_raw})
            MERGE (p)-[rel:NO_VE]->(h)
            SET rel.razon       = r.razon,
                rel.distancia_m = r.distancia_m
            """,
            rels=lote,
        )
        total += len(lote)
    print(f"  OK {total} relaciones NO_VE")


# ============================================================================
#  RESUMEN
# ============================================================================

def _resumen(session) -> None:
    print()
    print("  === GRAFO RESULTANTE ===")
    labels = [("PuntoCamino", "n"), ("Checkpoint", "n"),
              ("Hito", "n"), ("Tramo", "n"), ("Instruccion", "n")]
    for label, _ in labels:
        n = session.run(
            f"MATCH (n:{label}) RETURN count(n) AS c"
        ).single()["c"]
        print(f"    :{label:<20} {n:>4} nodos")

    print()
    rels = ["SIGUIENTE_PASO", "ORIGEN_DE", "DESTINO_DE",
            "TIENE_INSTRUCCION", "VE", "NO_VE"]
    for rel in rels:
        n = session.run(
            f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c"
        ).single()["c"]
        print(f"    [:{rel:<20}] {n:>5} relaciones")

    # Estadisticas de visibilidad
    print()
    print("  === VISIBILIDAD POR CHECKPOINT ===")
    rows = session.run(
        """
        MATCH (cp:Checkpoint)
        OPTIONAL MATCH (cp)-[:VE]->(h_ve:Hito)
        OPTIONAL MATCH (cp)-[:NO_VE]->(h_nv:Hito)
        RETURN cp.tipo AS tipo,
               cp.numero_ruta AS orden,
               count(DISTINCT h_ve) AS ve,
               count(DISTINCT h_nv) AS no_ve
        ORDER BY orden
        """
    )
    for r in rows:
        print(f"    {r['tipo']:<10}  ve={r['ve']:>2}  no_ve={r['no_ve']:>2}")


# ============================================================================
#  ORQUESTADOR
# ============================================================================

def importar(path_mapa: Path, path_ruta: Path,
             groq_keys: Optional[list[str]] = None,
             limpiar: bool = False) -> None:

    print()
    print("=== IMPORTADOR NAV-EITE -> NEO4J (v2 mapa completo) ===")
    print(f"  Mapa : {path_mapa}")
    print(f"  Ruta : {path_ruta}")
    print(f"  BD   : {NEO4J_URI} / {NEO4J_DATABASE}")

    # 1. Datos Python
    print()
    print("[1/6] Cargando GeoJSON...")
    grid   = _cargar_grid(path_mapa)
    camino = A.cargar_camino_desde_geojson(path_ruta)
    tramos = A.construir_tramos(grid, camino)
    hitos  = _extraer_hitos(grid)
    n_cp   = sum(1 for c in camino
                 if c.es_inicial or c.es_final or c.numero_checkpoint is not None)
    print(f"  grid={len(grid):,} celdas | "
          f"camino={len(camino)} puntos | "
          f"checkpoints={n_cp} | "
          f"tramos={len(tramos)} | "
          f"hitos={len(hitos)}")

    # 2. Instrucciones
    modo = "determinista" if not groq_keys else f"LLM ({len(groq_keys)} claves)"
    print()
    print(f"[2/6] Generando instrucciones [{modo}]...")
    instrucciones = G.generar_todas_instrucciones(
        tramos, grid, camino, groq_keys=groq_keys
    )
    print(f"  {len(instrucciones)} instrucciones")

    # 3. Visibilidad completa (paso mas costoso)
    print()
    print("[3/6] Calculando visibilidad desde cada punto de la ruta...")
    print(f"  (radio max {RADIO_MAX_M:.0f} m | "
          f"umbral visibilidad 30% | "
          f"bloqueo={'ON' if A.BLOQUEO_VISUAL_ACTIVO else 'OFF'})")
    ve_rels, nove_rels = _visibilidad_completa(grid, camino, hitos)
    print(f"  VE={len(ve_rels)} | NO_VE={len(nove_rels)}")

    # 4. Conexion Neo4j
    print()
    print("[4/6] Conectando a Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
    except Exception as e:
        print(f"  ERROR: {e}")
        print("  Arranca la instancia Nav-Eite en Neo4j Desktop.")
        return
    print("  Conexion OK")

    with driver.session(database=NEO4J_DATABASE) as session:

        if limpiar:
            print()
            print("  Borrando grafo anterior...")
            session.run("MATCH (n) DETACH DELETE n")

        # 5. Esquema
        print()
        print("[5/6] Aplicando esquema...")
        _crear_esquema(session)

        # 6. Nodos y relaciones
        print()
        print("[6/6] Importando...")
        _import_hitos(session, hitos)
        _import_puntos_camino(session, camino)
        _import_tramos(session, tramos)
        _import_instrucciones(session, instrucciones)
        print("  Escribiendo relaciones VE...")
        _import_ve(session, ve_rels)
        print("  Escribiendo relaciones NO_VE (en lotes)...")
        _import_nove(session, nove_rels)

        _resumen(session)

    driver.close()
    print()
    print("OK Importacion completada.")


# ============================================================================
#  CLI
# ============================================================================

def importar_solo_instrucciones(path_mapa: Path, path_ruta: Path,
                                 groq_keys: Optional[list[str]] = None) -> None:
    """Reimporta SOLO Tramos e Instrucciones sin tocar Hitos, VE ni NO_VE."""
    print()
    print("=== REIMPORTAR TRAMOS E INSTRUCCIONES -> NEO4J ===")

    print()
    print("[1/3] Cargando GeoJSON y generando instrucciones...")
    tramos, grid, camino = G.construir_tramos_desde_geojson(path_mapa, path_ruta)
    modo = "determinista" if not groq_keys else f"LLM ({len(groq_keys)} claves)"
    instrucciones = G.generar_todas_instrucciones(tramos, grid, camino, groq_keys=groq_keys)
    print(f"  {len(tramos)} tramos  |  {len(instrucciones)} instrucciones [{modo}]")

    print()
    print("[2/3] Conectando a Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
    except Exception as e:
        print(f"  ERROR: {e}")
        print("  Comprueba que el DBMS Nav-Eite esta arrancado en Neo4j Desktop.")
        return
    print("  Conexion OK")

    print()
    print("[3/3] Importando...")
    with driver.session(database=NEO4J_DATABASE) as session:
        _import_tramos(session, tramos)
        _import_instrucciones(session, instrucciones)

        n_t   = session.run("MATCH (n:Tramo) RETURN count(n) AS c").single()["c"]
        n_i   = session.run("MATCH (n:Instruccion) RETURN count(n) AS c").single()["c"]
        n_rel = session.run(
            "MATCH ()-[r:TIENE_INSTRUCCION]->() RETURN count(r) AS c"
        ).single()["c"]
        print(f"\n  Neo4j ahora tiene:")
        print(f"    :Tramo              {n_t}")
        print(f"    :Instruccion        {n_i}")
        print(f"    TIENE_INSTRUCCION   {n_rel}")

    driver.close()
    print()
    print("OK Hecho. Prueba el boton 'Comenzar a navegar' en Streamlit.")


def main():
    parser = argparse.ArgumentParser(
        description="Importa el grafo de navegacion Nav-EITE a Neo4j (v2)."
    )
    parser.add_argument("--mapa",    type=Path, default=DEFAULT_MAPA)
    parser.add_argument("--ruta",    type=Path, default=DEFAULT_RUTA)
    parser.add_argument("--llm",     type=Path, default=None)
    parser.add_argument("--limpiar", action="store_true",
                        help="Borra el grafo antes de importar")
    parser.add_argument("--solo-instrucciones", action="store_true",
                        help="Reimporta solo Tramos e Instrucciones (rapido, no recalcula VE)")
    args = parser.parse_args()

    if not args.mapa.exists():
        print(f"ERROR: no encuentro {args.mapa}")
        return
    if not args.ruta.exists():
        print(f"ERROR: no encuentro {args.ruta}")
        return

    groq_keys = None
    if args.llm and args.llm.exists():
        groq_keys = G.cargar_groq_keys(args.llm)

    if args.solo_instrucciones:
        importar_solo_instrucciones(args.mapa, args.ruta, groq_keys=groq_keys)
    else:
        importar(args.mapa, args.ruta, groq_keys=groq_keys, limpiar=args.limpiar)


if __name__ == "__main__":
    main()
