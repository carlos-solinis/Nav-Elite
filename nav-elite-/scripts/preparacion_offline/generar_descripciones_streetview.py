# -*- coding: utf-8 -*-
"""
generar_descripciones_streetview.py
====================================
Genera descripciones semánticas para el catálogo Street View por zonas,
usando un modelo visión-lenguaje local servido por LM Studio en localhost:1234
(API compatible OpenAI).

Itera sobre fotos_streetview/index.json (estructura {zonas: [...]}). Por cada
(zona, orientación) genera una descripción y la guarda en
fotos_streetview/descripciones.json con clave "{zona_id}_{orient}" (formato
compatible con el resto del pipeline).

Reanudable: si ya existen descripciones de una ejecución previa, las preserva
y solo procesa las pendientes.

USO:
    1. Abre LM Studio
    2. Carga Qwen 2.5-VL-7B-Instruct
    3. Arranca el servidor local (Status: Running)
    4. py -X utf8 scripts/generar_descripciones_streetview.py

Cantidad esperada: ~80 zonas × 4 orientaciones = ~320 descripciones.
Coste: ~25-40 s/descripción con Qwen en CPU → ~3-4 horas totales. GPU
acelera ~10x.
"""

import base64, io, json, time
from pathlib import Path

import requests
from PIL import Image

DIR       = Path(__file__).parent.parent
FOTOS_DIR = DIR / "fotos_streetview"
INDEX     = FOTOS_DIR / "index.json"
SALIDA    = FOTOS_DIR / "descripciones.json"

LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODELO        = "qwen2.5-vl-7b-instruct"
MAX_TOKENS    = 250
TEMPERATURE   = 0.2
TIMEOUT_S     = 120
GUARDAR_CADA  = 10

PROMPT = (
    "Describe en 3 frases esta foto del campus universitario EITE "
    "(Las Palmas de Gran Canaria, Campus de Tafira). Menciona solo elementos "
    "PERMANENTES del lugar: tipo de suelo (asfalto, baldosas, hierba, tierra), "
    "edificios y elementos arquitectónicos fijos (muros, escaleras, columnas, "
    "carteles, rotondas, aceras), vegetación grande y estable (palmeras, "
    "árboles, setos, jardines), infraestructura fija (farolas, bancos "
    "anclados, papeleras, señales viales). "
    "IGNORA elementos temporales: coches, personas, bicicletas, contenedores, "
    "banderas, vehículos estacionados. Sé seco y factual. Sin conjeturas. "
    "Sin opiniones. Máximo 3 frases. Responde en español."
)


def _pil_to_b64(img: Image.Image, max_size: int = 512) -> str:
    img = img.copy()
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def _describir(ruta: Path) -> str:
    img = Image.open(ruta).convert("RGB")
    b64 = _pil_to_b64(img)
    payload = {
        "model": MODELO,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": PROMPT},
            ],
        }],
        "max_tokens":  MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stream":      False,
    }
    r = requests.post(LM_STUDIO_URL, json=payload, timeout=TIMEOUT_S)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def _verificar_servidor():
    try:
        r = requests.get("http://127.0.0.1:1234/v1/models", timeout=5)
        r.raise_for_status()
        modelos = [m["id"] for m in r.json().get("data", [])]
        if not modelos:
            raise RuntimeError("LM Studio no tiene ningún modelo cargado.")
        print(f"  LM Studio activo. Modelos disponibles: {modelos}")
        if MODELO not in modelos:
            print(f"  AVISO: '{MODELO}' no aparece. Se usará el primero: '{modelos[0]}'")
            return modelos[0]
        return MODELO
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "No se puede conectar a LM Studio en localhost:1234. "
            "Arranca el servidor (Status: Running)."
        )


def main():
    global MODELO
    MODELO = _verificar_servidor()

    with open(INDEX, encoding="utf-8") as f:
        idx = json.load(f)

    # Recopilar fotos únicas por (zona_id, orient)
    fotos: dict[str, Path] = {}   # clave = "{zona_id}_{orient}"
    for z in idx.get("zonas", []):
        zid = z["zona_id"]
        for orient, info in z.get("fotos", {}).items():
            nombre = info.get("archivo") if isinstance(info, dict) else info
            if not nombre:
                continue
            ruta = FOTOS_DIR / nombre
            if ruta.exists():
                fotos[f"{zid}_{orient}"] = ruta

    total = len(fotos)
    print(f"Fotos únicas (zona × orient): {total}")

    descripciones: dict[str, str] = {}
    if SALIDA.exists():
        descripciones = json.loads(SALIDA.read_text(encoding="utf-8"))
        print(f"Reanudando — ya descritas: {len(descripciones)}/{total}")

    pendientes = {k: v for k, v in fotos.items() if k not in descripciones}
    if not pendientes:
        print("Todas las fotos ya tienen descripción. Nada que hacer.")
        return

    n_pend = len(pendientes)
    print(f"Pendientes: {n_pend}\n")

    t0 = time.time()
    procesadas = 0
    errores    = 0
    for i, (key, ruta) in enumerate(pendientes.items(), 1):
        intentos = 0
        while intentos < 3:
            try:
                desc = _describir(ruta)
                if not desc:
                    raise RuntimeError("Respuesta vacía del modelo")
                descripciones[key] = desc
                procesadas += 1
                tasa = procesadas / max(time.time() - t0, 1e-3)
                eta_min = (n_pend - i) / max(tasa, 1e-3) / 60
                print(f"[{i:>4}/{n_pend}] {key}  ({tasa:.2f} fot/s, ETA {eta_min:.0f} min)")
                preview = desc[:90] + "…" if len(desc) > 90 else desc
                print(f"         {preview}\n")
                break
            except Exception as e:
                intentos += 1
                errores  += 1
                print(f"  Error intento {intentos}/3 en {key}: {e}")
                time.sleep(2)
        else:
            print(f"  → {key} omitido tras 3 intentos.\n")

        if i % GUARDAR_CADA == 0:
            SALIDA.write_text(
                json.dumps(descripciones, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    SALIDA.write_text(
        json.dumps(descripciones, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    elapsed_min = (time.time() - t0) / 60
    print(f"\nCOMPLETADO: {len(descripciones)}/{total} en {elapsed_min:.1f} min "
          f"({errores} errores).")
    print(f"Archivo: {SALIDA}")


if __name__ == "__main__":
    main()
