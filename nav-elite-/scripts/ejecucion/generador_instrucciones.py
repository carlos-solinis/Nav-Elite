#!/usr/bin/env python3
"""
generador_instrucciones.py
================================================================================
Genera instrucciones de navegación comparando el entorno en la casilla inicial
con el entorno en la casilla final del tramo.

Lógica principal:
  1. Extraer inventario usando agrupar_entorno_simple (4 macro-sectores, por masa).
  2. Calcular la trayectoria de cada hito (cómo se mueve de origen a destino).
  3. Construir un bloque de datos brutos estructurado.
  4. Pasar ese bloque a un LLM (Groq) para generar lenguaje natural claro.
  5. Si el LLM falla, usar un generador determinista de respaldo.

USO:
    py -m generador_instrucciones --grid Mapa.geojson --ruta Ruta.geojson
    py -m generador_instrucciones --grid Mapa.geojson --ruta Ruta.geojson --llm groq_keys.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Optional

import requests

import analizador_entorno_geometrico as A


# ============================================================================
#  CONFIGURACIÓN
# ============================================================================

MAX_HITOS_PROMPT = 5
MAX_HITOS_DET   = 3

VERBO_POR_SUPERFICIE = {
    "acera":             "Camina por la acera",
    "calzada":           "Cruza la calzada",
    "paso_peatones":     "Cruza por el paso de peatones",
    "rotonda":           "Bordea la rotonda",
    "escalera":          "Sube por la escalera",
    "zona_ajardinada":   "Camina por el sendero",
}
VERBO_DEFAULT = "Avanza"

# Etiqueta "está A tu derecha" — incluye preposición cuando corresponde
_SECTOR_LABEL = {
    "delante":   "delante",
    "derecha":   "a tu derecha",
    "izquierda": "a tu izquierda",
    "detras":    "detrás",
}

# Etiqueta de localización sin preposición inicial — para "de X a Y" y trayectorias
_SECTOR_LOC = {
    "delante":   "delante",
    "derecha":   "tu derecha",
    "izquierda": "tu izquierda",
    "detras":    "detrás",
}

_BARRIDO_LABEL = {1: "muy cerca", 2: "a media distancia", 3: "lejos"}

_GROQ_MODEL = "llama-3.3-70b-versatile"

_SYSTEM_PROMPT = """Eres un asistente de navegación peatonal para personas que se \
orientan por referencias visuales (edificios, carteles, rotondas, vegetación, etc.).

Tu tarea: dado un bloque de datos sobre un tramo de ruta, escribe UNA instrucción \
de navegación natural y clara en español. La instrucción tiene exactamente 3 partes \
separadas por punto:

  1. Lo que el usuario ve al partir: solo elementos que están delante o a los lados. \
No menciones lo que queda a su espalda al iniciar la marcha, a menos que sea un \
punto de referencia vital e irremplazable.
  2. Cómo cambia la posición de esos elementos mientras avanza (sin repetir elementos \
que solo aparecen en el destino).
  3. Lo que verá al llegar que le confirma que ha llegado.

REGLAS OBLIGATORIAS:
- Sin puntos cardinales (no uses norte/sur/este/oeste).
- Cada elemento del entorno aparece UNA SOLA VEZ en todo el texto.
- Tono directo, segunda persona ("tienes", "verás", "deja", "para cuando").
- Máximo 80 palabras en total.
- No añadas saltos de línea, sólo texto plano con los 3 puntos separadores."""


# ============================================================================
#  LIMPIEZA DE NOMBRES
# ============================================================================

_REGLAS_NOMBRE = [
    # --- carteles (antes que cualquier regla de edificio) ---
    (r"cartel\s+(informacion|información)\s+campus\s+tafira", "el cartel de Información"),
    (r"cartel\s+entrada\s+principal", "el cartel de Entrada Principal"),
    (r"cartel\s+entrada\s+lateral",   "el cartel de Entrada Lateral"),
    (r"cartel",                        "el cartel"),
    # --- palmeras: ANTES que edificio (su nombre_raw contiene "edificio ingenieria") ---
    (r"palmeras?\s+delantaras?\s+zona\s+principal", "las palmeras de la entrada"),
    (r"palmeras?\s+delant\w*.*zona\s+lateral",      "las palmeras laterales"),
    (r"palmeras?\s+delant\w*",                       "las palmeras"),
    (r"palmeras?",                                   "las palmeras"),
    # --- vegetación especial ANTES que "entrada" (el nombre contiene ambas palabras) ---
    (r"vegetaci[oó]n.*entrada.*teleco", "la vegetación de la entrada"),
    # --- escaleras y entradas ---
    (r"escalera\s+lateral",            "la escalera lateral"),
    (r"escalera",                      "la escalera"),
    (r"entrada\s+principal",           "la entrada principal"),
    (r"entrada\s+lateral",             "la entrada lateral"),
    (r"entrada",                       "la entrada"),
    # --- elementos de circulación ---
    (r"paso\s+(de\s+)?peat[oó]n",      "el paso de peatones"),
    (r"rotand\w*|rotonda",             "la rotonda"),
    # --- edificios ---
    (r"edificio\s+ingenieria\s+industrial",  "el edificio de Ingeniería Industrial"),
    (r"edificio\s+ingenieria",                "el edificio de Ingeniería"),
    (r"edificio\s+telecomunicaciones",        "el edificio de Telecomunicaciones"),
    (r"edificio",                              "el edificio"),
    # --- parking ANTES que pabellón (su nombre_raw contiene "pabellon") ---
    (r"parking\s+pabellon",            "el parking del pabellón"),
    (r"parking",                        "el parking"),
    (r"pabell[oó]n\s+campus\s+tafira", "el pabellón"),
    (r"pabell[oó]n",                    "el pabellón"),
    # --- vegetación ---
    (r"vegetaci[oó]n\s+intermedia\s+entre\s+dos\s+carreteras", "la mediana ajardinada"),
    (r"vegetaci[oó]n\s+zona\s+autopista", "la vegetación junto a la autopista"),
    (r"vegetaci[oó]n",                  "la vegetación"),
    (r"laguna",                         "la laguna"),
]


def nombre_humano(nombre_objeto: Optional[str]) -> str:
    if not nombre_objeto:
        return ""
    n = nombre_objeto.strip().lower()
    for patron, reemplazo in _REGLAS_NOMBRE:
        if re.search(patron, n):
            return reemplazo
    return nombre_objeto.strip()


def _formatear_distancia(metros: float) -> str:
    if metros < 5:   return "unos pocos pasos"
    if metros < 12:  return f"unos {round(metros)} metros"
    return f"unos {round(metros / 5) * 5} metros"


# ============================================================================
#  PASO 1 — INVENTARIO DE HITOS (basado en masa, 4 macro-sectores)
# ============================================================================

def _hitos_de_entorno(entorno_4: dict) -> dict[str, dict]:
    """
    Extrae todos los hitos de un entorno ya agrupado en 4 macro-sectores
    (output de agrupar_entorno_simple). Indexa por nombre_raw conservando
    el hito más cercano si aparece en más de un macro-sector.
    """
    resultado: dict[str, dict] = {}
    for sector in A.MACRO_SECTORES:
        for h in (entorno_4.get(sector) or []):
            n = h["objeto"]
            if n not in resultado or h["distancia_m"] < resultado[n]["distancia_m"]:
                resultado[n] = {
                    "sector":      sector,
                    "distancia_m": h["distancia_m"],
                    "barrido":     h.get("barrido", 1),
                    "prioridad":   h["prioridad"],
                    "n_celdas":    h.get("n_celdas_macro", 1),
                }
    return resultado


def _calcular_trayectoria(s_ori: Optional[str], s_dest: Optional[str]) -> str:
    """
    Describe en texto cómo se mueve el hito durante el tramo.
    Trabaja directamente con los 4 macro-sectores (delante/derecha/izquierda/detras).
    Devuelve una frase que comienza con verbo, lista para añadir el sujeto delante.
    """
    label_ori  = _SECTOR_LABEL.get(s_ori  or "detras", s_ori  or "")
    label_dest = _SECTOR_LABEL.get(s_dest or "detras", s_dest or "")
    loc_ori    = _SECTOR_LOC.get(s_ori  or "detras", s_ori  or "")
    loc_dest   = _SECTOR_LOC.get(s_dest or "detras", s_dest or "")

    # Solo visible al llegar
    if s_ori is None:
        return f"aparece al llegar {label_dest}"

    # Desaparece antes de llegar
    if s_dest is None:
        return "lo pierdes de vista antes de llegar"

    # Sin cambio de macro-sector
    if s_ori == s_dest:
        return f"se mantiene {label_dest}"

    # Pasa a detrás
    if s_dest == "detras":
        if s_ori == "derecha":
            return "empieza a tu derecha y queda detrás"
        if s_ori == "izquierda":
            return "empieza a tu izquierda y queda detrás"
        if s_ori == "delante":
            return "empieza delante y queda atrás al avanzar"
        return f"empieza {label_ori} y queda detrás"

    # De delante a lateral
    if s_ori == "delante" and s_dest == "derecha":
        return "empieza delante y va quedando a tu derecha"
    if s_ori == "delante" and s_dest == "izquierda":
        return "empieza delante y va quedando a tu izquierda"

    # De lateral a delante
    if s_dest == "delante":
        return f"empieza {label_ori} y pasa a estar delante"

    # Cruce de lados (derecha ↔ izquierda)
    return f"pasa de {loc_ori} a {loc_dest}"


def extraer_inventario(tramo: dict, grid: dict,
                         camino: Optional[list]) -> dict:
    """
    Construye el inventario completo del tramo usando agrupar_entorno_simple
    (masa > proximidad) para clasificar los hitos en 4 macro-sectores.
    """
    # Entorno origen en 6 sectores → agrupar a 4 macro-sectores por masa
    entorno_6_ori: dict = {}
    if camino and grid:
        origen_id = tramo["origen"]["celda_id"]
        for i, c in enumerate(camino):
            if c.celda_id == origen_id:
                entorno_6_ori = A.analizar_entorno(grid, camino, i)["entorno"]
                break
    entorno_ori_4 = A.agrupar_entorno_simple(entorno_6_ori, umbral_segundo_sector=0.4)

    # Entorno destino ya calculado en el tramo (6 sectores) → agrupar
    entorno_6_dest = tramo.get("entorno_destino") or {}
    entorno_dest_4 = A.agrupar_entorno_simple(entorno_6_dest, umbral_segundo_sector=0.4)

    hitos_o = _hitos_de_entorno(entorno_ori_4)
    hitos_d = _hitos_de_entorno(entorno_dest_4)
    todos   = set(hitos_o) | set(hitos_d)

    hitos = []
    for nombre_raw in todos:
        o   = hitos_o.get(nombre_raw)
        d   = hitos_d.get(nombre_raw)
        pri = (o or d)["prioridad"]
        hitos.append({
            "nombre_raw":  nombre_raw,
            "nombre":      nombre_humano(nombre_raw),
            "prioridad":   pri,
            "origen":      o,
            "destino":     d,
            "trayectoria": _calcular_trayectoria(
                               o["sector"] if o else None,
                               d["sector"] if d else None,
                           ),
        })

    hitos.sort(key=lambda h: h["prioridad"])

    orig      = tramo["origen"]
    celda_orig = grid.get((int(orig.get("col", 0)), int(orig.get("fila", 0)))) if grid else None
    superficie = celda_orig.tipo_superficie if celda_orig else None

    return {
        "tramo_idx":    tramo["indice"],
        "origen_tipo":  tramo["origen"]["tipo"],
        "destino_tipo": tramo["destino"]["tipo"],
        "distancia_m":  tramo["distancia_metros"],
        "tiempo_s":     int(tramo["tiempo_estimado_s"]),
        "superficie":   superficie,
        "hitos":        hitos,
    }


# ============================================================================
#  PASO 2 — PROMPT PARA EL LLM
# ============================================================================

def _es_visible_al_partir(h: dict) -> bool:
    """True si el hito está delante o a los lados al partir (no detrás)."""
    return h["origen"] is not None and h["origen"]["sector"] != "detras"


def _construir_prompt(inv: dict) -> str:
    sup     = inv.get("superficie")
    sup_txt = f" ({VERBO_POR_SUPERFICIE.get(sup, VERBO_DEFAULT).lower()})" if sup else ""
    dist_txt = _formatear_distancia(inv["distancia_m"])

    lines = [
        f"TRAMO: {inv['origen_tipo']} → {inv['destino_tipo']}",
        f"Distancia: {dist_txt}{sup_txt}",
        "",
    ]

    # AL PARTIR: solo delante o lateral (no detrás — nadie tiene ojos en la nuca)
    hitos_ori = [h for h in inv["hitos"] if _es_visible_al_partir(h)][:MAX_HITOS_PROMPT]
    if hitos_ori:
        lines.append("AL PARTIR ves (delante o a los lados):")
        for h in hitos_ori:
            o  = h["origen"]
            bl = _BARRIDO_LABEL.get(o["barrido"], "")
            lines.append(f"  - {h['nombre']}: {_SECTOR_LABEL.get(o['sector'], o['sector'])}, "
                          f"a {o['distancia_m']:.0f} m ({bl})")
    else:
        lines.append("AL PARTIR: no hay referencias visuales claras delante o a los lados.")

    lines.append("")

    # CÓMO SE MUEVEN: todos los hitos con movimiento (con sujeto en el prompt)
    hitos_movim = [h for h in inv["hitos"]
                   if h["origen"] is not None or h["destino"] is not None][:MAX_HITOS_PROMPT]
    lines.append("CÓMO SE MUEVEN AL AVANZAR:")
    for h in hitos_movim:
        lines.append(f"  - {h['nombre']}: {h['trayectoria']}")

    lines.append("")

    # AL LLEGAR: lo que se verá al destino
    hitos_dest = [h for h in inv["hitos"] if h["destino"] is not None][:MAX_HITOS_PROMPT]
    if hitos_dest:
        lines.append("AL LLEGAR verás:")
        for h in hitos_dest:
            d  = h["destino"]
            lines.append(f"  - {h['nombre']}: {_SECTOR_LABEL.get(d['sector'], d['sector'])}, "
                          f"a {d['distancia_m']:.0f} m")
    else:
        lines.append("AL LLEGAR: no hay referencias visuales claras.")

    lines.append("")
    lines.append("Escribe la instrucción de navegación en 3 frases separadas por punto.")
    return "\n".join(lines)


# ============================================================================
#  PASO 3 — LLAMADA AL LLM (GROQ)
# ============================================================================

def _llamar_groq(prompt: str, api_key: str,
                  model: str = _GROQ_MODEL) -> Optional[str]:
    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type":  "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                "temperature": 0.3,
                "max_tokens":  200,
            },
            timeout=20,
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        return None
    except Exception:
        return None


def _refinar_con_llm(prompt: str,
                      groq_keys: Optional[list[str]]) -> Optional[str]:
    if not groq_keys:
        return None
    for key in groq_keys:
        result = _llamar_groq(prompt, key)
        if result:
            return result
        time.sleep(0.5)
    return None


# ============================================================================
#  PASO 4 — GENERADOR DETERMINISTA (FALLBACK)
# ============================================================================

def _texto_determinista(inv: dict) -> tuple[str, str, str]:
    hitos = inv["hitos"]

    # ── Parte 1: lo que ves al partir (solo delante y lados, no detrás) ──────
    en_origen = [h for h in hitos if _es_visible_al_partir(h)][:MAX_HITOS_DET]
    if en_origen:
        fragmentos = []
        vistos = set()
        for h in en_origen:
            n = h["nombre"]
            if n in vistos:
                continue
            vistos.add(n)
            label = _SECTOR_LABEL.get(h["origen"]["sector"], h["origen"]["sector"])
            fragmentos.append(f"{n} {label}")
        if fragmentos:
            parte1 = f"Desde donde estás verás {', '.join(fragmentos)}"
        else:
            parte1 = "Desde tu posición tienes el camino despejado"
    else:
        parte1 = "Desde tu posición tienes el camino despejado"

    # ── Parte 2: mientras avanzas (con sujeto explícito en cada frase) ───────
    sup   = inv.get("superficie")
    verbo = VERBO_POR_SUPERFICIE.get(sup or "", VERBO_DEFAULT)
    dist  = _formatear_distancia(inv["distancia_m"])

    # Hitos visibles al partir que cambian de posición o se mantienen laterales
    en_movimiento = [h for h in hitos if h["origen"] is not None][:MAX_HITOS_DET]
    if en_movimiento:
        frags  = []
        vistos = set()
        for h in en_movimiento:
            n = h["nombre"]
            if n in vistos:
                continue
            vistos.add(n)
            # Incluir el sujeto explícito para que la frase tenga sentido sola
            frags.append(f"{n} {h['trayectoria']}")
        parte2 = f"{verbo} {dist}: {'; '.join(frags)}"
    else:
        parte2 = f"{verbo} {dist}"

    # ── Parte 3: lo que ves al llegar ────────────────────────────────────────
    en_destino = [h for h in hitos if h["destino"] is not None][:MAX_HITOS_DET]
    if en_destino:
        fragmentos = []
        vistos = set()
        for h in en_destino:
            n = h["nombre"]
            if n in vistos:
                continue
            vistos.add(n)
            label = _SECTOR_LABEL.get(h["destino"]["sector"], h["destino"]["sector"])
            fragmentos.append(f"{n} {label}")
        if fragmentos:
            parte3 = f"Habrás llegado cuando veas {', '.join(fragmentos)}"
        else:
            parte3 = "Continúa hasta el siguiente punto"
    else:
        parte3 = "Continúa hasta el siguiente punto"

    return parte1, parte2, parte3


# ============================================================================
#  FUNCIÓN PRINCIPAL DE GENERACIÓN
# ============================================================================

def generar_instrucciones_tramo(tramo: dict, grid: dict,
                                  camino: Optional[list] = None,
                                  groq_keys: Optional[list[str]] = None) -> dict:
    inv    = extraer_inventario(tramo, grid, camino)
    prompt = _construir_prompt(inv)

    texto_llm = _refinar_con_llm(prompt, groq_keys) if groq_keys else None
    uso_llm   = texto_llm is not None

    if uso_llm:
        partes_llm = [p.strip() for p in texto_llm.replace(".\n", ". ").split(". ") if p.strip()]
        if len(partes_llm) >= 3:
            p1 = partes_llm[0]
            p2 = partes_llm[1]
            p3 = ". ".join(partes_llm[2:])
        elif len(partes_llm) == 2:
            p1, p2, p3 = partes_llm[0], partes_llm[1], ""
        elif len(partes_llm) == 1:
            p1, p2, p3 = partes_llm[0], "", ""
        else:
            p1 = p2 = p3 = ""
        instruccion_completa = texto_llm
    else:
        p1, p2, p3 = _texto_determinista(inv)
        instruccion_completa = f"{p1}. {p2}. {p3}."

    return {
        "indice":               tramo["indice"],
        "origen":               tramo["origen"]["tipo"],
        "destino":              tramo["destino"]["tipo"],
        "distancia_m":          tramo["distancia_metros"],
        "tiempo_s":             int(tramo["tiempo_estimado_s"]),
        "parte1":               p1,
        "parte2":               p2,
        "parte3":               p3,
        "instruccion_completa": instruccion_completa,
        "uso_llm":              uso_llm,
        "_inventario":          inv,
        "_prompt":              prompt,
    }


def generar_todas_instrucciones(tramos: list[dict], grid: dict,
                                  camino: Optional[list] = None,
                                  groq_keys: Optional[list[str]] = None) -> list[dict]:
    return [generar_instrucciones_tramo(t, grid, camino, groq_keys=groq_keys)
            for t in tramos]


# ============================================================================
#  IMPRESIÓN HUMANA
# ============================================================================

def imprimir_instrucciones(instrucciones: list[dict]) -> None:
    print("=" * 80)
    print("  INSTRUCCIONES DE NAVEGACIÓN")
    print("=" * 80)
    for i in instrucciones:
        modo = "LLM" if i.get("uso_llm") else "determinista"
        print(f"\n  Tramo {i['indice']}:  {i['origen']:<14} → {i['destino']}  [{modo}]")
        print(f"     ({i['distancia_m']:.0f} m · ~{i['tiempo_s']} s)")
        print(f"     ➊  {i['parte1']}")
        print(f"     ➋  {i['parte2']}")
        print(f"     ➌  {i['parte3']}")
        print(f"\n     📢 «{i['instruccion_completa']}»")


# ============================================================================
#  CARGA DE DATOS
# ============================================================================

def cargar_groq_keys(path: Path) -> list[str]:
    try:
        data  = json.loads(path.read_text(encoding="utf-8"))
        keys  = data.get("keys", [])
        idx   = data.get("current_index", 0) % max(len(keys), 1)
        return keys[idx:] + keys[:idx]
    except Exception:
        return []


def cargar_tramos_desde_json(path: Path) -> list[dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "tramos" in raw:
        return raw["tramos"]
    return raw


def construir_tramos_desde_geojson(path_mapa: Path,
                                     path_ruta: Path) -> tuple[list[dict], dict, list]:
    with open(path_mapa, encoding="utf-8") as f:
        mapa = json.load(f)
    raw_por_celda: dict = {}
    for feat in mapa["features"]:
        p = feat["properties"]
        if not (p.get("nombre_objeto") or p.get("transitable") == 1
                or p.get("es_ruta") == 1 or p.get("es_landmark") == 1
                or p.get("es_obstaculo") == 1):
            continue
        clave = (p["col"], p["fila"])
        if clave not in raw_por_celda:
            raw_por_celda[clave] = dict(p)
        else:
            existente = raw_por_celda[clave]
            if not existente.get("nombre_objeto") and p.get("nombre_objeto"):
                existente["nombre_objeto"] = p["nombre_objeto"]
                existente["prioridad_objeto"] = p.get("prioridad_objeto")
            for flag in ("es_obstaculo", "transitable", "es_ruta",
                         "es_landmark", "es_inicial", "es_final"):
                if p.get(flag) == 1:
                    existente[flag] = 1
            if p.get("tipo_superficie") and not existente.get("tipo_superficie"):
                existente["tipo_superficie"] = p["tipo_superficie"]
            if p.get("numero_ruta") and not existente.get("numero_ruta"):
                existente["numero_ruta"] = p["numero_ruta"]
            if p.get("es_checkpoint") and not existente.get("es_checkpoint"):
                existente["es_checkpoint"] = p["es_checkpoint"]
    grid   = {clave: A._normalizar_celda(props) for clave, props in raw_por_celda.items()}
    camino = A.cargar_camino_desde_geojson(path_ruta)
    tramos = A.construir_tramos(grid, camino)
    return tramos, grid, camino


# ============================================================================
#  CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Genera instrucciones de navegación con análisis origen→destino."
    )
    parser.add_argument("--tramos", type=Path, help="tramos.json del analizador.")
    parser.add_argument("--grid",   type=Path, help="Mapa.geojson")
    parser.add_argument("--ruta",   type=Path, help="Ruta.geojson")
    parser.add_argument("--llm",    type=Path, help="groq_keys.json (activa el LLM)")
    parser.add_argument("--salida", type=Path, default=Path("data/instrucciones.json"))
    args = parser.parse_args()

    groq_keys: Optional[list[str]] = None
    if args.llm and args.llm.exists():
        groq_keys = cargar_groq_keys(args.llm)
        print(f"  LLM activo: {len(groq_keys)} clave(s) Groq disponibles.")

    if args.tramos and args.tramos.exists():
        tramos = cargar_tramos_desde_json(args.tramos)
        grid, camino = {}, None
    elif args.grid and args.ruta:
        tramos, grid, camino = construir_tramos_desde_geojson(args.grid, args.ruta)
    else:
        parser.error("Pasa --tramos archivo.json  o  --grid Mapa.geojson --ruta Ruta.geojson")
        return

    instrucciones = generar_todas_instrucciones(tramos, grid, camino, groq_keys=groq_keys)
    imprimir_instrucciones(instrucciones)

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    salida_limpia = [
        {k: v for k, v in i.items() if not k.startswith("_")}
        for i in instrucciones
    ]
    args.salida.write_text(
        json.dumps(salida_limpia, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n✓ {len(instrucciones)} instrucciones guardadas en {args.salida}")


if __name__ == "__main__":
    main()
