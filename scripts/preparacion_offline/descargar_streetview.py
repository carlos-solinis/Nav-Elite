# -*- coding: utf-8 -*-
"""
descargar_streetview.py
========================
Descarga el catálogo visual del campus desde Google Street View Static API
con un enfoque **por zonas** (pano-céntrico), no por celda.

Motivo: la API snapea cada (lat, lon) al panorama Street View más cercano,
y varias celdas contiguas suelen caer en el mismo pano. Descargar una imagen
por celda produciría duplicados que confundirían al localizador (top-1
ambiguo entre celdas que comparten imagen). En su lugar, este script:

  1. Sondea metadata (gratis) para cada celda transitable y agrupa por pano_id.
  2. Asigna un zona_id corto (Z_NNNN) a cada pano único.
  3. Descarga las 4 cardinales una sola vez por zona como Z_NNNN_{N|E|S|W}.jpg.
  4. Persiste un índice con la lista de celdas asociadas a cada zona.

El localizador puede consumir este índice y devolver al usuario la "zona"
(conjunto de celdas que comparten panorama) en lugar de una celda concreta,
honesto con la resolución real de Street View en el campus.

USO:
  py -X utf8 -u scripts/descargar_streetview.py            # ejecución completa
  py -X utf8 -u scripts/descargar_streetview.py --solo-sondeo  # fase 1 (metadata) sin descargas
  py -X utf8 -u scripts/descargar_streetview.py --limite 100  # solo primeras N celdas

Reanudable: la fase 2 omite zonas cuyas 4 fotos ya están en disco.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests
from pyproj import Transformer

# ── Rutas ──────────────────────────────────────────────────────────────────
DIR_RAIZ      = Path(__file__).parent.parent
MAPA_GEOJSON  = DIR_RAIZ / "Mapa.geojson"
KEY_FILE      = DIR_RAIZ / "streetview_key.txt"
SALIDA_DIR    = DIR_RAIZ / "fotos_streetview"
SALIDA_INDEX  = SALIDA_DIR / "index.json"

# ── Parámetros de Street View ──────────────────────────────────────────────
SIZE         = "640x640"
FOV          = 90
PITCH        = 0
THROTTLE_S   = 0.05                    # 20 req/s (margen sobre el límite)
HEADINGS     = [("N", 0), ("E", 90), ("S", 180), ("W", 270)]
GUARDAR_CADA = 50

URL_METADATA = "https://maps.googleapis.com/maps/api/streetview/metadata"
URL_IMAGEN   = "https://maps.googleapis.com/maps/api/streetview"


if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ── Helpers ────────────────────────────────────────────────────────────────

def cargar_api_key() -> str:
    if not KEY_FILE.exists():
        sys.exit(f"ERROR: no se encuentra {KEY_FILE}. Pon la API key en una "
                 f"línea dentro de ese fichero.")
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        sys.exit(f"ERROR: {KEY_FILE} está vacío.")
    return key


def cargar_celdas_transitables() -> list[dict]:
    print(f"Cargando {MAPA_GEOJSON.name} ...")
    with open(MAPA_GEOJSON, encoding="utf-8") as f:
        mapa = json.load(f)

    transformer = Transformer.from_crs("EPSG:32628", "EPSG:4326",
                                         always_xy=True)
    celdas: list[dict] = []
    for feat in mapa["features"]:
        p = feat["properties"]
        if int(p.get("transitable") or 0) != 1:
            continue
        lon, lat = transformer.transform(p["centro_x"], p["centro_y"])
        celdas.append({
            "id":              p["id"],
            "col":             p["col"],
            "fila":            p["fila"],
            "lat":             lat,
            "lon":             lon,
            "es_ruta":         int(p.get("es_ruta") or 0),
            "es_landmark":     int(p.get("es_landmark") or 0),
            "es_checkpoint":   p.get("es_checkpoint"),
            "numero_ruta":     p.get("numero_ruta"),
            "nombre_objeto":   p.get("nombre_objeto"),
            "tipo_superficie": p.get("tipo_superficie"),
        })
    print(f"  {len(celdas)} celdas transitables encontradas.")
    return celdas


def pedir_metadata(api_key: str, lat: float, lon: float) -> dict:
    r = requests.get(URL_METADATA,
                      params={"location": f"{lat},{lon}", "key": api_key},
                      timeout=10)
    r.raise_for_status()
    return r.json()


def descargar_imagen(api_key: str, pano_id: str, heading: int,
                       destino: Path) -> int:
    """Descarga apuntando por pano_id (no por location), garantizando que
    siempre obtenemos el mismo panorama aunque hubiera otro cercano."""
    r = requests.get(URL_IMAGEN, params={
        "size":    SIZE,
        "pano":    pano_id,
        "heading": heading,
        "pitch":   PITCH,
        "fov":     FOV,
        "key":     api_key,
    }, timeout=15)
    r.raise_for_status()
    destino.write_bytes(r.content)
    return len(r.content)


# ── Fase 1: sondeo metadata + agrupación por pano ──────────────────────────

def sondear_panos(api_key: str, celdas: list[dict]) -> dict[str, dict]:
    """Recorre todas las celdas, llama a metadata (gratis), agrupa por pano_id.

    Devuelve dict pano_id → {pano_id, lat, lon, date, copyright, celdas: [...]}.
    """
    print()
    print("─" * 60)
    print("FASE 1 — Sondeo de panos (metadata, gratis)")
    print("─" * 60)
    panos: dict[str, dict] = {}
    sin_cobertura: list[str] = []
    errores: list[tuple[str, str]] = []
    t0 = time.time()

    for i, c in enumerate(celdas, 1):
        try:
            meta = pedir_metadata(api_key, c["lat"], c["lon"])
        except requests.RequestException as e:
            errores.append((c["id"], str(e)))
            continue
        time.sleep(THROTTLE_S)

        status = meta.get("status", "UNKNOWN")
        if status != "OK":
            sin_cobertura.append(c["id"])
            continue

        pid = meta.get("pano_id")
        if pid is None:
            sin_cobertura.append(c["id"])
            continue

        if pid not in panos:
            ploc = meta.get("location") or {}
            panos[pid] = {
                "pano_id":   pid,
                "pano_lat":  float(ploc.get("lat", c["lat"])),
                "pano_lon":  float(ploc.get("lng", c["lon"])),
                "date":      meta.get("date"),
                "copyright": meta.get("copyright"),
                "celdas":    [],
            }
        panos[pid]["celdas"].append(c["id"])

        if i % 100 == 0:
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(celdas) - i) / rate if rate > 0 else 0
            print(f"  [{i:>4}/{len(celdas)}]  {len(panos):>3} panos únicos  "
                  f"·  {rate:.1f} celdas/s  ·  ETA {eta/60:.1f} min")

    print(f"  -> {len(panos)} panos únicos, "
          f"{len(sin_cobertura)} celdas sin cobertura, "
          f"{len(errores)} errores")
    if errores:
        print("  Errores (primeros 5):")
        for cid, err in errores[:5]:
            print(f"    {cid}: {err}")
    return panos, sin_cobertura, errores


# ── Fase 2: descarga por zona ──────────────────────────────────────────────

def descargar_zonas(api_key: str, panos: dict[str, dict],
                     celdas_idx: dict[str, dict]) -> list[dict]:
    """Descarga las 4 cardinales de cada pano único.

    Devuelve una lista de dicts zona-céntricos para el índice final.
    """
    print()
    print("─" * 60)
    print(f"FASE 2 — Descarga de {len(panos)} zonas × 4 cardinales "
          f"= {len(panos)*4} imágenes")
    print("─" * 60)

    # Ordenar por pano_id para reproducibilidad y asignar zona_id
    pano_ids_ord = sorted(panos.keys())
    zonas: list[dict] = []
    t0 = time.time()
    descargadas = 0
    reusadas = 0
    errores = 0

    for k, pid in enumerate(pano_ids_ord, 1):
        info = panos[pid]
        zona_id = f"Z_{k:04d}"

        # Calcular centroide de las celdas asociadas (en grid col/fila)
        celdas_obj = [celdas_idx[cid] for cid in info["celdas"]
                      if cid in celdas_idx]
        if celdas_obj:
            avg_col = sum(c["col"] for c in celdas_obj) / len(celdas_obj)
            avg_fila = sum(c["fila"] for c in celdas_obj) / len(celdas_obj)
            # Celda centroide = la más próxima al promedio
            celda_centro = min(celdas_obj,
                                key=lambda c: (c["col"]-avg_col)**2
                                              + (c["fila"]-avg_fila)**2)
            celda_centroide_id = celda_centro["id"]
        else:
            celda_centroide_id = info["celdas"][0]

        # ¿Hay alguna celda de ruta en esta zona?
        n_ruta = sum(1 for c in celdas_obj if c["es_ruta"] == 1)
        es_ruta_zona = 1 if n_ruta > 0 else 0
        # ¿Es checkpoint?
        cps = [c for c in celdas_obj if c.get("es_checkpoint")]
        es_checkpoint_zona = cps[0]["es_checkpoint"] if cps else None
        # ¿Tiene landmark?
        n_landmark = sum(1 for c in celdas_obj if c["es_landmark"] == 1)

        fotos_resultado: dict[str, dict] = {}
        for orient, heading in HEADINGS:
            destino = SALIDA_DIR / f"{zona_id}_{orient}.jpg"
            if destino.exists() and destino.stat().st_size > 0:
                fotos_resultado[orient] = {
                    "archivo":   f"{zona_id}_{orient}.jpg",
                    "estado":    "REUSADO",
                    "tam_bytes": destino.stat().st_size,
                }
                reusadas += 1
                continue
            try:
                tam = descargar_imagen(api_key, pid, heading, destino)
                fotos_resultado[orient] = {
                    "archivo":   f"{zona_id}_{orient}.jpg",
                    "estado":    "OK",
                    "tam_bytes": tam,
                }
                descargadas += 1
            except requests.RequestException as e:
                fotos_resultado[orient] = {
                    "archivo": None, "estado": "ERROR", "error": str(e),
                }
                errores += 1
            time.sleep(THROTTLE_S)

        zonas.append({
            "zona_id":          zona_id,
            "pano_id":          pid,
            "pano_lat":         info["pano_lat"],
            "pano_lon":         info["pano_lon"],
            "date":             info["date"],
            "copyright":        info["copyright"],
            "celdas":           list(info["celdas"]),
            "n_celdas":         len(info["celdas"]),
            "n_celdas_ruta":    n_ruta,
            "n_celdas_landmark": n_landmark,
            "celda_centroide":  celda_centroide_id,
            "es_ruta":          es_ruta_zona,
            "es_checkpoint":    es_checkpoint_zona,
            "fotos":            fotos_resultado,
        })

        if k % 25 == 0:
            elapsed = time.time() - t0
            rate = k / elapsed if elapsed > 0 else 0
            eta = (len(panos) - k) / rate if rate > 0 else 0
            print(f"  [{k:>4}/{len(panos)}]  {zona_id}  "
                  f"·  {rate:.1f} zonas/s  ·  ETA {eta/60:.1f} min  "
                  f"·  desc={descargadas} reus={reusadas} err={errores}")

        if k % GUARDAR_CADA == 0:
            _guardar_indice_parcial(zonas, panos, celdas_idx)

    print(f"  -> {descargadas} descargadas, {reusadas} reusadas, "
          f"{errores} errores")
    return zonas


def _guardar_indice_parcial(zonas, panos, celdas_idx):
    """Guardado intermedio para no perder progreso."""
    SALIDA_INDEX.write_text(
        json.dumps({"zonas": zonas, "parcial": True},
                    ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solo-sondeo", action="store_true",
                         help="Solo fase 1 (metadata, gratis), no descarga.")
    parser.add_argument("--limite", type=int, default=None,
                         help="Procesar solo las primeras N celdas (debug).")
    args = parser.parse_args()

    print("=" * 60)
    print("DESCARGA STREET VIEW · ENFOQUE POR ZONAS")
    if args.solo_sondeo:
        print("  Modo: SOLO SONDEO (sin descargas)")
    if args.limite:
        print(f"  Límite: primeras {args.limite} celdas")
    print("=" * 60)

    api_key = cargar_api_key()
    SALIDA_DIR.mkdir(exist_ok=True)
    celdas = cargar_celdas_transitables()
    if args.limite:
        celdas = celdas[:args.limite]
    celdas_idx = {c["id"]: c for c in celdas}

    # Fase 1: sondeo
    try:
        panos, sin_cov, errores_meta = sondear_panos(api_key, celdas)
    except KeyboardInterrupt:
        print("\nInterrumpido durante el sondeo. Saliendo.")
        sys.exit(130)

    if not panos:
        print("ERROR: ningún pano encontrado.")
        sys.exit(1)

    if args.solo_sondeo:
        # Reporte y salida
        print()
        print("=" * 60)
        print(f"RESULTADO DEL SONDEO")
        print(f"  Celdas transitables:    {len(celdas)}")
        print(f"  Panos únicos:           {len(panos)}")
        print(f"  Celdas sin cobertura:   {len(sin_cov)}")
        print(f"  Top-5 panos por celdas asociadas:")
        for pid, info in sorted(panos.items(),
                                  key=lambda kv: -len(kv[1]["celdas"]))[:5]:
            print(f"    {pid[:20]}...  {len(info['celdas'])} celdas")
        print("=" * 60)
        return

    # Fase 2: descarga
    try:
        zonas = descargar_zonas(api_key, panos, celdas_idx)
    except KeyboardInterrupt:
        print("\nInterrumpido durante la descarga. Guardando índice parcial...")
        _guardar_indice_parcial(zonas if 'zonas' in dir() else [], panos, celdas_idx)
        sys.exit(130)

    # Índice final
    indice = {
        "total_celdas_transitables": len(celdas),
        "celdas_sin_cobertura":      sin_cov,
        "errores_metadata":          [{"id": c, "err": e}
                                       for c, e in errores_meta],
        "total_zonas":               len(zonas),
        "total_fotos":               sum(
            sum(1 for f in z["fotos"].values() if f["archivo"])
            for z in zonas
        ),
        "zonas":                     zonas,
    }
    SALIDA_INDEX.write_text(
        json.dumps(indice, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 60)
    print("RESUMEN")
    print(f"  Celdas transitables:    {len(celdas)}")
    print(f"  Panos únicos (zonas):   {len(zonas)}")
    print(f"  Fotos descargadas:      {indice['total_fotos']}")
    print(f"  Celdas sin cobertura:   {len(sin_cov)}")
    print(f"  Índice:                 {SALIDA_INDEX}")
    print("=" * 60)


if __name__ == "__main__":
    main()
