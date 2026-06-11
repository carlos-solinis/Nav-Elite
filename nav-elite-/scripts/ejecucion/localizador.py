# -*- coding: utf-8 -*-
"""
localizador.py
==============
Módulo de localización visual por foto.

Flujo:
  1. Recibe una imagen (PIL.Image o ruta)
  2. Calcula su embedding DINOv2
  3. Busca las TOP_K fotos más similares en embeddings.npz
  4. Pide a Groq Vision que confirme cuál coincide mejor
  5. Si la celda localizada está fuera de ruta → recovery_sweep():
       calcula bearing hacia la casilla de ruta más cercana,
       carga la foto de esa dirección y pide a Groq que la describa.

USO como módulo:
    from localizador import LocalizadorVisual
    loc = LocalizadorVisual()
    resultado = loc.localizar(imagen_pil)
    if resultado["ok"] and not resultado["es_ruta"]:
        sweep = loc.recovery_sweep(resultado["celda_id"], idx_json)
"""

from __future__ import annotations

import base64, io, json, math, os
from pathlib import Path
from typing import Union

import numpy as np
import requests
from PIL import Image
from torchvision import transforms as _tv
import torch
from groq import Groq

DIR          = Path(__file__).parent
FOTOS_DIR    = DIR / "fotos_streetview"
EMB_FILE     = FOTOS_DIR / "embeddings.npz"
INDEX_FILE   = FOTOS_DIR / "index.json"
DESCS_FILE   = FOTOS_DIR / "descripciones.json"
RUTA_GEOJSON = DIR / "Ruta.geojson"

TOP_K      = 15   # candidatos que pasan de DINOv2 a las rondas LLM
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

# LM Studio: backend primario si está corriendo. Compatible con la API de OpenAI.
LM_STUDIO_URL   = "http://127.0.0.1:1234/v1"
LM_STUDIO_MODEL = "qwen2.5-vl-7b-instruct"

# Embudo progresivo: ronda 1 → 15 candidatos, ronda 2 → 5, ronda 3 → 3 → 1 ganador
_RONDA_TOP = (15, 5, 3)

PROMPT_DESCRIBIR_USUARIO = (
    "Describe con precisión esta foto del campus universitario EITE "
    "(Las Palmas de Gran Canaria). Menciona: el tipo de suelo visible, "
    "los elementos arquitectónicos (edificios, muros, escaleras, puertas, pasillos…), "
    "la vegetación (palmeras, árboles, arbustos…), "
    "la infraestructura (farolas, vallas, señales, bancos…), "
    "si el espacio es abierto o cerrado, los colores dominantes, "
    "y cualquier elemento único que permita identificar el lugar. "
    "Sé muy concreto. Máximo 5 frases."
)

# ── Helpers geográficos ───────────────────────────────────────────────────────

def _haversine_vec(lat0: float, lon0: float,
                   lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    R = 6_371_000.0
    phi1  = math.radians(lat0)
    phi2  = np.radians(lats)
    dphi  = np.radians(lats - lat0)
    dlam  = np.radians(lons - lon0)
    a = np.sin(dphi / 2)**2 + math.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Bearing en grados (0=norte, 90=este, 180=sur, 270=oeste)."""
    dlon = math.radians(lon2 - lon1)
    r1   = math.radians(lat1)
    r2   = math.radians(lat2)
    x = math.sin(dlon) * math.cos(r2)
    y = math.cos(r1) * math.sin(r2) - math.sin(r1) * math.cos(r2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def _bearing_to_cardinal(bearing: float) -> str:
    if bearing < 45 or bearing >= 315:
        return "N"
    elif bearing < 135:
        return "E"
    elif bearing < 225:
        return "S"
    else:
        return "W"


def _bearing_to_dirs(bearing: float) -> list[str]:
    """Devuelve 1 o 2 cardinales según el bearing.

    La cardinal pura cubre ±35° (umbral amplio): si el bearing cae dentro
    de la franja N/E/S/W el sistema indica una sola dirección. Solo cuando
    el bearing queda cerca de la diagonal (≤10° del exacto 45°/135°/225°/315°)
    se muestran las dos cardinales adyacentes.
    """
    cardinales = [("N", 0), ("E", 90), ("S", 180), ("W", 270)]
    diffs = [(d, min(abs(bearing - ang), 360 - abs(bearing - ang)))
             for d, ang in cardinales]
    diffs.sort(key=lambda x: x[1])
    if diffs[0][1] <= 35.0:
        return [diffs[0][0]]
    return [diffs[0][0], diffs[1][0]]


def _pil_to_b64(img: Image.Image, max_size: int = 512) -> str:
    img = img.copy()
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


# ── Transformación DINOv2 (ImageNet stats, 224×224) ──────────────────────────
_DINO_TRANSFORM = _tv.Compose([
    _tv.Resize(256, interpolation=_tv.InterpolationMode.BICUBIC),
    _tv.CenterCrop(224),
    _tv.ToTensor(),
    _tv.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

# ── Clase principal ───────────────────────────────────────────────────────────

class LocalizadorVisual:
    def __init__(self, groq_api_key: str | None = None,
                  groq_api_keys: list[str] | None = None):
        # DINOv2 ViT-L/14 — 1024-dim, mejor VPR que CLIP para interiores/campus
        print("[LocalizadorVisual] Cargando DINOv2 ViT-L/14 …")
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vitl14", verbose=False
        )
        self._model = self._model.to(self._device).eval()

        # Embeddings (catálogo Street View por zonas)
        print(f"[LocalizadorVisual] Cargando {EMB_FILE} …")
        data = np.load(EMB_FILE, allow_pickle=True)
        self._emb            = data["embeddings"].astype(np.float32)
        self._zona_ids       = data["zona_ids"]
        self._orients        = data["orientaciones"]
        self._pano_lats      = data["pano_lats"]
        self._pano_lons      = data["pano_lons"]
        self._archivos       = data["archivos"]
        self._es_ruta_zona   = data["es_ruta_zona"].astype(np.int8) if "es_ruta_zona" in data else np.ones(len(self._emb), dtype=np.int8)
        self._n_celdas_zona  = data["n_celdas"].astype(np.int32) if "n_celdas" in data else np.zeros(len(self._emb), dtype=np.int32)
        self._n_celdas_ruta  = data["n_celdas_ruta"].astype(np.int32) if "n_celdas_ruta" in data else np.zeros(len(self._emb), dtype=np.int32)
        self._celda_centroide = data["celda_centroide"] if "celda_centroide" in data else np.array([""]*len(self._emb))
        print(f"[LocalizadorVisual] {len(self._emb):,} embeddings · "
              f"{len(set(self._zona_ids))} zonas únicas.")

        # Backend LLM: LM Studio (local) primario, Groq fallback automático.
        self._lm_studio_url: str | None = None
        try:
            _r = requests.get(LM_STUDIO_URL + "/models", timeout=1.0)
            if _r.status_code == 200:
                self._lm_studio_url = LM_STUDIO_URL
                print(f"[LocalizadorVisual] LM Studio detectado → {LM_STUDIO_MODEL}")
        except Exception:
            pass

        # Lista de keys Groq para rotación (cuota por key). Si una key
        # devuelve 429/rate-limit, _call_groq prueba la siguiente.
        _keys_list: list[str] = []
        if groq_api_keys:
            _keys_list = [k for k in groq_api_keys if k]
        elif groq_api_key:
            _keys_list = [groq_api_key]
        else:
            _env = os.environ.get("GROQ_API_KEY", "")
            if _env:
                _keys_list = [_env]

        self._groq_clients = [Groq(api_key=k) for k in _keys_list]
        self._groq_idx = 0
        self._groq = self._groq_clients[0] if self._groq_clients else None
        if self._groq_clients:
            print(f"[LocalizadorVisual] Groq: {len(self._groq_clients)} key(s) "
                  f"cargadas para rotación.")

        if self._lm_studio_url:
            self._backend_activo = "lm-studio"
        elif self._groq:
            self._backend_activo = "groq"
        else:
            self._backend_activo = "ninguno"
            print("[LocalizadorVisual] AVISO: ni LM Studio ni Groq disponibles — solo DINOv2.")
        print(f"[LocalizadorVisual] Backend activo: {self._backend_activo}")

        # Descripciones semánticas pre-generadas (opcional)
        self._desc_index: dict[str, str] = {}
        if DESCS_FILE.exists():
            self._desc_index = json.loads(DESCS_FILE.read_text(encoding="utf-8"))
            print(f"[LocalizadorVisual] {len(self._desc_index):,} descripciones cargadas.")

        # Índice de zonas (Street View): mapeo zona_id → dict completo de la zona
        # y mapeo inverso celda_id → zona_id (cada celda transitable pertenece a 1 zona).
        self._zonas_by_id: dict[str, dict] = {}
        self._celda_a_zona: dict[str, str] = {}
        if INDEX_FILE.exists():
            _idx = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
            for z in _idx.get("zonas", []):
                self._zonas_by_id[z["zona_id"]] = z
                for cid in z.get("celdas", []):
                    self._celda_a_zona[cid] = z["zona_id"]
            print(f"[LocalizadorVisual] index Street View: "
                  f"{len(self._zonas_by_id)} zonas, "
                  f"{len(self._celda_a_zona)} celdas mapeadas a zona.")

        # Metadatos de Ruta.geojson: por celda_id → col, fila, numero_ruta, es_checkpoint.
        # Necesario para pintar el waypoint destino y trazar la línea hasta el checkpoint.
        self._waypoint_ids: set[str] = set()
        self._ruta_meta: dict[str, dict] = {}
        if RUTA_GEOJSON.exists():
            geojson = json.loads(RUTA_GEOJSON.read_text(encoding="utf-8"))
            for feat in geojson.get("features", []):
                props = feat.get("properties", {})
                cid = props.get("id")
                if cid is None:
                    continue
                self._ruta_meta[cid] = {
                    "col":           props.get("col"),
                    "fila":          props.get("fila"),
                    "numero_ruta":   props.get("numero_ruta"),
                    "es_checkpoint": props.get("es_checkpoint"),
                }
                if props.get("numero_ruta") is not None:
                    self._waypoint_ids.add(cid)
            print(f"[LocalizadorVisual] {len(self._waypoint_ids)} waypoints, "
                  f"{len(self._ruta_meta)} celdas de ruta con metadatos.")

    # ── Localización ─────────────────────────────────────────────────────────

    def localizar(
        self,
        imagen: Union[Image.Image, str, Path],
        top_k: int = TOP_K,
    ) -> dict:
        """Localiza la imagen del usuario en una de las zonas del catálogo.

        Returns:
            {
              "ok": True,
              "zona_id":         "Z_0023",
              "celdas":          ["C_0064_0016", ...],
              "celda_centroide": "C_0064_0016",
              "pano_lat":        28.069, "pano_lon": -15.456,
              "orient":          "N"|"E"|"S"|"W",
              "es_ruta_zona":    1 si ≥1 celda de la zona está en ruta,
              "n_celdas_ruta":   cuántas,
              "similitud_clip":  0.87,
              "confirmado_groq": True|False,
              "candidatos":      [...],
              # Compat con código antiguo del visor:
              "celda_id":        "C_0064_0016" (== celda_centroide),
              "lat":             pano_lat,
              "lon":             pano_lon,
              "es_ruta":         es_ruta_zona,
            }
        """
        if not isinstance(imagen, Image.Image):
            imagen = Image.open(imagen).convert("RGB")

        emb_usuario = self._embedding(imagen)
        sims = (self._emb @ emb_usuario).flatten()
        idx_top = np.argsort(sims)[::-1][:top_k]

        candidatos = []
        for idx in idx_top:
            zid = str(self._zona_ids[idx])
            candidatos.append({
                "zona_id":          zid,
                "celda_centroide":  str(self._celda_centroide[idx]) if len(self._celda_centroide) else "",
                "orient":           str(self._orients[idx]),
                "pano_lat":         float(self._pano_lats[idx]),
                "pano_lon":         float(self._pano_lons[idx]),
                "archivo":          str(self._archivos[idx]),
                "similitud":        float(sims[idx]),
                "es_ruta_zona":     int(self._es_ruta_zona[idx]),
                "n_celdas_ruta":    int(self._n_celdas_ruta[idx]),
            })

        mejor = candidatos[0]
        confirmado_groq = False
        desc_usuario    = ""

        # Arquitectura tras-pipeline (cuando hay ambos backends disponibles):
        #   1. Qwen 2.5-VL local: describe la foto del USUARIO una vez (la
        #      ÚNICA llamada multimodal). Resultado: texto plano.
        #   2. La descripción se guarda en logs/desc_usuario_<ts>.txt para
        #      auditoría y para que Groq la consuma como input.
        #   3. Groq (texto, rotación de keys): hace las 3 rondas texto-texto
        #      contra las 320 descripciones cacheadas de fotos_streetview/
        #      descripciones.json. Latencia total ~3 s.
        if self._backend_activo != "ninguno" and len(candidatos) > 1:
            if self._desc_index:
                desc_usuario = self._describir_foto_usuario(imagen)
                if desc_usuario:
                    self._guardar_desc_usuario_log(desc_usuario, candidatos[0])
                    mejor_desc = self._confirmar_por_descripcion(desc_usuario, candidatos)
                    if mejor_desc:
                        mejor = mejor_desc
                        confirmado_groq = True
            if not confirmado_groq:
                mejor_visual = self._confirmar_groq(imagen, candidatos)
                if mejor_visual:
                    mejor = mejor_visual
                    confirmado_groq = True

        # Información completa de la zona ganadora (lista de celdas)
        zona_info = self._zonas_by_id.get(mejor["zona_id"], {})
        celdas_zona = zona_info.get("celdas", [])

        return {
            "ok":              True,
            "zona_id":         mejor["zona_id"],
            "celdas":          celdas_zona,
            "celda_centroide": mejor["celda_centroide"] or (celdas_zona[0] if celdas_zona else ""),
            "pano_lat":        mejor["pano_lat"],
            "pano_lon":        mejor["pano_lon"],
            "orient":          mejor["orient"],
            "es_ruta_zona":    mejor["es_ruta_zona"],
            "n_celdas_ruta":   mejor["n_celdas_ruta"],
            "similitud_clip":  mejor["similitud"],
            "confirmado_groq": confirmado_groq,
            "desc_usuario":    desc_usuario,
            "candidatos":      candidatos,
            # Compat con el visor (claves viejas)
            "celda_id":        mejor["celda_centroide"] or (celdas_zona[0] if celdas_zona else ""),
            "lat":             mejor["pano_lat"],
            "lon":             mejor["pano_lon"],
            "es_ruta":         mejor["es_ruta_zona"],
        }

    # ── Barrido de recuperación ───────────────────────────────────────────────

    def recovery_sweep(self, zona_id: str, idx_json: dict = None) -> dict:
        """Dado el usuario en una zona (posiblemente fuera de ruta) calcula
        cómo volver a la ruta:
          · El waypoint de retorno más cercano (lat/lon haversine).
          · La zona asociada a ese waypoint en el catálogo Street View.
          · El bearing exacto desde el centroide de la zona origen al waypoint.
          · 1 o 2 cardinales según si el bearing es puro o diagonal.
          · Los waypoints intermedios hasta el siguiente checkpoint.
          · Las fotos N/E/S/W del waypoint destino (de su zona asociada).
          · Dos descripciones: "qué ves AHORA" (origen) y "qué verás AL LLEGAR".
        """
        # idx_json puede ser None: usamos self._zonas_by_id (cargado en __init__)
        zona_origen = self._zonas_by_id.get(zona_id)
        if zona_origen is None and idx_json:
            zona_origen = next(
                (z for z in idx_json.get("zonas", []) if z["zona_id"] == zona_id),
                None,
            )
        if zona_origen is None:
            return {"ok": False, "error": f"zona_id {zona_id} no encontrada en index.json"}

        # Origen: centroide del pano de la zona del usuario
        lat0 = zona_origen["pano_lat"]
        lon0 = zona_origen["pano_lon"]

        # Waypoints de ruta: las 40 celdas con numero_ruta en Ruta.geojson.
        # Reproyectamos coordenadas con un transformer ad-hoc (cache estática).
        if not hasattr(self, "_waypoints_latlon"):
            try:
                from pyproj import Transformer
                _tr = Transformer.from_crs("EPSG:32628", "EPSG:4326", always_xy=True)
                self._waypoints_latlon = []  # list of (lat, lon, celda_id, numero_ruta, es_checkpoint)
                _geo = json.loads(RUTA_GEOJSON.read_text(encoding="utf-8"))
                for f in _geo.get("features", []):
                    p = f["properties"]
                    if p.get("numero_ruta") is None:
                        continue
                    lon_w, lat_w = _tr.transform(p["centro_x"], p["centro_y"])
                    self._waypoints_latlon.append((
                        lat_w, lon_w, p["id"],
                        p.get("numero_ruta"), p.get("es_checkpoint"),
                    ))
            except Exception as e:
                return {"ok": False, "error": f"No pude cargar waypoints: {e}"}

        if not self._waypoints_latlon:
            return {"ok": False, "error": "No hay waypoints con numero_ruta"}

        lats_w = np.array([w[0] for w in self._waypoints_latlon])
        lons_w = np.array([w[1] for w in self._waypoints_latlon])
        dists = _haversine_vec(lat0, lon0, lats_w, lons_w)
        idx_min = int(np.argmin(dists))
        wp = self._waypoints_latlon[idx_min]
        wp_lat, wp_lon, wp_cid, wp_nr, wp_cp = wp
        dist_m = float(dists[idx_min])

        bearing    = _bearing(lat0, lon0, wp_lat, wp_lon)
        direction  = _bearing_to_cardinal(bearing)
        dirs_mirar = _bearing_to_dirs(bearing)

        # Cargar fotos 360 de la zona del USUARIO (origen)
        fotos_origen_d = (zona_origen.get("fotos") or {})
        fotos_360: dict[str, str] = {}
        imgs_360:  dict[str, Image.Image] = {}
        for d in ["N", "E", "S", "W"]:
            info = fotos_origen_d.get(d)
            nombre = info.get("archivo") if isinstance(info, dict) else info
            if not nombre:
                continue
            ruta_foto = FOTOS_DIR / nombre
            if ruta_foto.exists():
                fotos_360[d] = nombre
                imgs_360[d]  = Image.open(ruta_foto).convert("RGB")

        # Ajustar dirs_mirar a las cardinales que tienen foto disponible
        dirs_mirar = [d for d in dirs_mirar if d in fotos_360]
        if not dirs_mirar and fotos_360:
            dirs_mirar = [next(iter(fotos_360))]
        if direction not in fotos_360 and fotos_360:
            direction = dirs_mirar[0] if dirs_mirar else next(iter(fotos_360))

        # Descripción del ORIGEN — usa cache de descripciones.json (instantáneo)
        descripcion = ""
        if imgs_360 and dirs_mirar:
            descripcion = self._describir_360(imgs_360, dirs_mirar,
                                                dist_m=dist_m,
                                                contexto="origen",
                                                zona_id=zona_id)

        # Metadatos del waypoint destino: col, fila, numero_ruta, es_checkpoint
        meta_destino = self._ruta_meta.get(wp_cid, {})
        col_d   = meta_destino.get("col")
        fila_d  = meta_destino.get("fila")
        nr_dest = meta_destino.get("numero_ruta", wp_nr)
        if col_d is None or fila_d is None:
            try:
                _, _c, _f = wp_cid.split("_", 2)
                col_d, fila_d = int(_c), int(_f)
            except Exception:
                col_d, fila_d = None, None

        # Waypoints intermedios desde el destino hasta el siguiente checkpoint
        waypoints_siguientes: list[tuple] = []
        if nr_dest is not None:
            siguientes = [
                (cid, m) for cid, m in self._ruta_meta.items()
                if m.get("numero_ruta") is not None
                and m.get("numero_ruta") > nr_dest
            ]
            siguientes.sort(key=lambda x: x[1]["numero_ruta"])
            for cid, m in siguientes:
                waypoints_siguientes.append((m.get("col"), m.get("fila"),
                                              m.get("numero_ruta"),
                                              bool(m.get("es_checkpoint"))))
                if m.get("es_checkpoint"):
                    break

        # Zona del DESTINO: la zona que contiene la celda del waypoint
        zona_destino_id = self._celda_a_zona.get(wp_cid)
        zona_destino    = self._zonas_by_id.get(zona_destino_id) if zona_destino_id else None

        fotos_destino: dict[str, str] = {}
        imgs_destino:  dict[str, Image.Image] = {}
        if zona_destino:
            for d in ["N", "E", "S", "W"]:
                info = (zona_destino.get("fotos") or {}).get(d)
                nombre = info.get("archivo") if isinstance(info, dict) else info
                if not nombre:
                    continue
                ruta_foto = FOTOS_DIR / nombre
                if ruta_foto.exists():
                    fotos_destino[d] = nombre
                    imgs_destino[d]  = Image.open(ruta_foto).convert("RGB")

        descripcion_destino = ""
        if imgs_destino and dirs_mirar:
            dirs_dest = [d for d in dirs_mirar if d in imgs_destino]
            if not dirs_dest:
                dirs_dest = [next(iter(imgs_destino))]
            # Usa cache: descripciones de la zona destino del catálogo
            descripcion_destino = self._describir_360(imgs_destino, dirs_dest,
                                                       dist_m=0.0,
                                                       contexto="destino",
                                                       zona_id=zona_destino_id)

        return {
            "ok":            True,
            "dir_ruta":      direction,
            "fotos_360":     fotos_360,
            "dist_ruta_m":   round(dist_m, 1),
            "descripcion":   descripcion,
            "celda_ruta_id": wp_cid,

            # --- Nuevos ---
            "bearing_grados":       round(bearing, 1),
            "dirs_para_mirar":      dirs_mirar,
            "celda_ruta_col":       col_d,
            "celda_ruta_fila":      fila_d,
            "waypoints_siguientes": waypoints_siguientes,
            "fotos_destino":        fotos_destino,
            "descripcion_destino":  descripcion_destino,
        }

    # ── Privados ─────────────────────────────────────────────────────────────

    def _embedding(self, img: Image.Image) -> np.ndarray:
        t = _DINO_TRANSFORM(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            feats = self._model.forward_features(t)
            f = feats["x_norm_clstoken"]          # (1, 1024) CLS token normalizado
            f = f / f.norm(dim=-1, keepdim=True)  # L2 explícita para similitud coseno
        return f.cpu().numpy().flatten().astype(np.float32)

    def _call_lm_studio(self, content, max_tokens, temperature) -> str:
        """Llamada cruda a LM Studio (Qwen 2.5-VL local). Lanza si falla."""
        r = requests.post(
            self._lm_studio_url + "/chat/completions",
            json={
                "model":       LM_STUDIO_MODEL,
                "messages":    [{"role": "user", "content": content}],
                "max_tokens":  max_tokens,
                "temperature": temperature,
            },
            timeout=180,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    def _call_groq(self, content, max_tokens, temperature) -> str:
        """Llamada a Groq con rotación de keys: si una key devuelve 429
        (rate limit / cuota), prueba la siguiente. Lanza si todas fallan."""
        if not self._groq_clients:
            raise RuntimeError("No hay clientes Groq configurados")
        n = len(self._groq_clients)
        ultimo_error: Exception | None = None
        for intento in range(n):
            idx = (self._groq_idx + intento) % n
            cli = self._groq_clients[idx]
            try:
                r = cli.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[{"role": "user", "content": content}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                # Si esta key acaba de funcionar, déjala como activa para la
                # próxima llamada (reduce probabilidad de rotar innecesariamente).
                self._groq_idx = idx
                self._groq    = cli
                return r.choices[0].message.content.strip()
            except Exception as e:
                ultimo_error = e
                msg = str(e).lower()
                if "429" in msg or "rate" in msg or "quota" in msg or "limit" in msg:
                    print(f"[LocalizadorVisual] Groq key #{idx+1}/{n} agotada → rotando")
                    continue
                # Error no relacionado con cuota → propagar
                raise
        # Todas las keys agotadas
        raise RuntimeError(f"Todas las keys Groq agotadas. Último error: {ultimo_error}")

    def _chat_visual(self, content, max_tokens: int = 220,
                       temperature: float = 0.2) -> str:
        """Multimodal (incluye imágenes en el content). LM Studio primario
        (Qwen 2.5-VL local), Groq como fallback. Se usa para describir la foto
        del usuario, donde la calidad del modelo de visión es prioritaria."""
        if self._lm_studio_url:
            try:
                return self._call_lm_studio(content, max_tokens, temperature)
            except Exception as e:
                print(f"[LocalizadorVisual] LM Studio (visual) error: {e} — fallback Groq")
        if self._groq is not None:
            try:
                return self._call_groq(content, max_tokens, temperature)
            except Exception as e:
                print(f"[LocalizadorVisual] Groq (visual) error: {e}")
        return ""

    def _chat_texto(self, content, max_tokens: int = 220,
                      temperature: float = 0.2) -> str:
        """Solo texto. Groq primario (latencia ~1 s gracias a su hardware),
        LM Studio como fallback. Se usa para las 3 rondas de matching y para
        construir descripciones a partir del catálogo."""
        if self._groq is not None:
            try:
                return self._call_groq(content, max_tokens, temperature)
            except Exception as e:
                print(f"[LocalizadorVisual] Groq (texto) error: {e} — fallback LM Studio")
        if self._lm_studio_url:
            try:
                return self._call_lm_studio(content, max_tokens, temperature)
            except Exception as e:
                print(f"[LocalizadorVisual] LM Studio (texto) error: {e}")
        return ""

    # Compat: cualquier llamador antiguo a _chat() se redirige a la versión
    # visual (por seguridad: si pasaban imagen no se rompía).
    def _chat(self, content, max_tokens: int = 220,
                temperature: float = 0.2) -> str:
        return self._chat_visual(content, max_tokens, temperature)

    def _describir_foto_usuario(self, img: Image.Image) -> str:
        """Describe la foto del usuario. Es la ÚNICA llamada multimodal real
        (la imagen es nueva, no está en el catálogo). Va a LM Studio (Qwen
        2.5-VL local) por calidad; Groq es fallback."""
        content = [
            {"type": "image_url", "image_url": {"url": _pil_to_b64(img)}},
            {"type": "text", "text": PROMPT_DESCRIBIR_USUARIO},
        ]
        return self._chat_visual(content, max_tokens=220, temperature=0.2)

    def _guardar_desc_usuario_log(self, desc: str, top_candidato: dict) -> None:
        """Persiste la descripción que Qwen acaba de generar para la foto del
        usuario en logs/desc_usuario.jsonl. Una línea JSON por petición.
        Sirve para auditoría (ver qué entendió Qwen) y para que Groq pueda
        re-comparar a posteriori si hace falta."""
        try:
            from datetime import datetime, timezone
            log_dir = DIR / "logs"
            log_dir.mkdir(exist_ok=True)
            entry = {
                "ts":              datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "desc":            desc,
                "top1_zona_id":    top_candidato.get("zona_id"),
                "top1_orient":     top_candidato.get("orient"),
                "top1_similitud":  round(top_candidato.get("similitud", 0), 4),
            }
            with open(log_dir / "desc_usuario.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[LocalizadorVisual] No se pudo guardar log desc_usuario: {e}")

    def _confirmar_por_descripcion(
        self,
        desc_usuario: str,
        candidatos: list[dict],
    ) -> dict | None:
        """
        Embudo de 3 rondas: 15 → 5 → 3 → 1.
        Cada ronda usa un prompt más exigente sobre los supervivientes de la anterior.
        Solo texto (sin visión) — rápido y barato comparado con enviar imágenes.
        """
        # Filtrar candidatos que tengan descripción disponible
        pool = [(c, self._desc_index.get(Path(c["archivo"]).stem))
                for c in candidatos]
        pool = [(c, d) for c, d in pool if d]
        if not pool:
            return None

        print(f"[LocalizadorVisual] Iniciando 3 rondas sobre {len(pool)} candidatos…")

        # Ronda 1: pool completo → top-5
        pool = self._ronda_texto(desc_usuario, pool, top_out=5, ronda=1)
        if not pool:
            return None
        if len(pool) == 1:
            return pool[0][0]

        # Ronda 2: top-5 → top-3 (análisis más detallado)
        pool = self._ronda_texto(desc_usuario, pool, top_out=3, ronda=2)
        if not pool:
            return None
        if len(pool) == 1:
            return pool[0][0]

        # Ronda 3: top-3 → 1 ganador (decisión definitiva)
        pool = self._ronda_texto(desc_usuario, pool, top_out=1, ronda=3)
        return pool[0][0] if pool else None

    def _ronda_texto(
        self,
        desc_usuario: str,
        pool: list[tuple[dict, str]],
        top_out: int,
        ronda: int,
    ) -> list[tuple[dict, str]]:
        """
        Una ronda de comparación textual.
        pool: lista de (candidato_dict, descripcion_str)
        Devuelve los top_out mejores candidatos según Groq.
        """
        instrucciones = {
            1: (
                f"Eres un sistema de localización del campus EITE (Las Palmas). "
                f"A continuación tienes la descripción de la foto enviada por el usuario "
                f"y {len(pool)} fotos de referencia del campus con sus descripciones.\n"
                f"Tu tarea: seleccionar los {top_out} candidatos cuya descripción "
                f"coincide MEJOR con la del usuario. Compara cada elemento: "
                f"tipo de suelo, vegetación, arquitectura, espacio abierto/cerrado, colores.\n"
                f"Responde SOLO con {top_out} números separados por comas (ej: 2,5,8,11,14). "
                f"Sin texto adicional."
            ),
            2: (
                f"Segunda ronda de verificación. Tienes {len(pool)} candidatos preseleccionados.\n"
                f"Analiza ahora con más detalle cada uno: "
                f"¿el tipo de suelo coincide exactamente? "
                f"¿la vegetación (número de árboles, tipo) es la misma? "
                f"¿los edificios visibles tienen la misma forma y color? "
                f"¿el espacio es igual de abierto o cerrado?\n"
                f"Selecciona los {top_out} que más coinciden con la foto del usuario.\n"
                f"Responde SOLO con {top_out} números separados por comas. Sin texto adicional."
            ),
            3: (
                f"Decisión final. Tienes {len(pool)} candidatos finalistas.\n"
                f"Compara elemento por elemento con la descripción del usuario:\n"
                f"1) Suelo: ¿coincide el material y color?\n"
                f"2) Vegetación: ¿mismo tipo y posición relativa?\n"
                f"3) Arquitectura: ¿mismas formas, colores de fachada, ventanas?\n"
                f"4) Espacio: ¿igual de abierto/cerrado, misma profundidad visual?\n"
                f"5) Elementos únicos: ¿algún detalle que descarte o confirme?\n"
                f"Responde SOLO con el número del candidato ganador (un único número). "
                f"Si ninguno coincide, responde 0."
            ),
        }

        lineas = [
            "=== DESCRIPCIÓN DE LA FOTO DEL USUARIO ===",
            desc_usuario,
            "",
            f"=== CANDIDATOS DE REFERENCIA ({len(pool)} fotos) ===",
        ]
        for i, (c, desc_c) in enumerate(pool, 1):
            lineas.append(
                f"\nCandidato {i} | zona {c['zona_id']} | orientación {c['orient']} "
                f"| similitud DINOv2 {c['similitud']:.3f}\n{desc_c}"
            )
        lineas += ["", "=== INSTRUCCIÓN ===", instrucciones[ronda]]

        try:
            max_tok = 20 if top_out > 1 else 4
            # Solo texto → Groq prioritario (latencia ~1 s vs ~30 s en LM Studio)
            raw = self._chat_texto("\n".join(lineas),
                                     max_tokens=max_tok, temperature=0)
            print(f"[LocalizadorVisual] Ronda {ronda}: respuesta = {repr(raw)}")
            if not raw:
                return pool[:top_out]

            if top_out == 1:
                n = int(raw.split()[0])
                if n == 0:
                    return []
                if 1 <= n <= len(pool):
                    return [pool[n - 1]]
            else:
                nums = [int(x.strip()) for x in raw.replace(";", ",").split(",")
                        if x.strip().isdigit()]
                seleccionados = [pool[n - 1] for n in nums if 1 <= n <= len(pool)]
                # Si Groq devuelve menos de top_out, completar con los siguientes por similitud
                if not seleccionados:
                    return pool[:top_out]
                return seleccionados[:top_out]

        except Exception as e:
            print(f"[LocalizadorVisual] ronda_{ronda} error: {e}")
            return pool[:top_out]  # fallback: mantener los mejores por similitud

    def _confirmar_groq(
        self,
        imagen_usuario: Image.Image,
        candidatos: list[dict],
    ) -> dict | None:
        content = [
            {"type": "text", "text": "Foto del usuario (quiere saber dónde está):"},
            {"type": "image_url", "image_url": {"url": _pil_to_b64(imagen_usuario)}},
        ]
        for i, c in enumerate(candidatos):
            ruta = FOTOS_DIR / c["archivo"]
            if not ruta.exists():
                continue
            img_c = Image.open(ruta).convert("RGB")
            content.append({"type": "text", "text": f"Candidato {i+1} (zona {c['zona_id']}, {c['orient']}):"})
            content.append({"type": "image_url", "image_url": {"url": _pil_to_b64(img_c)}})

        content.append({
            "type": "text",
            "text": (
                "Eres un asistente de navegación en el campus universitario EITE (Las Palmas). "
                "Compara la foto del usuario con los candidatos y di el número del candidato "
                "(1, 2, 3…) que mejor coincide con la foto del usuario, o 0 si ninguno coincide. "
                "Responde SOLO con el número, sin explicación."
            ),
        })
        try:
            # Multimodal (envía imágenes) → LM Studio (Qwen) primario
            raw = self._chat_visual(content, max_tokens=4, temperature=0)
            if raw:
                n = int(raw.strip().split()[0])
                if 1 <= n <= len(candidatos):
                    return candidatos[n - 1]
        except Exception as e:
            print(f"[LocalizadorVisual] confirmar visual error: {e}")
        return None

    def _describir_360(
        self,
        imgs_360: dict,
        dirs_mirar: list[str],
        dist_m: float = 0.0,
        contexto: str = "origen",
        zona_id: str | None = None,
    ) -> str:
        """Describe las cardinales relevantes según el contexto.

        contexto = "origen": qué ve el usuario AHORA en sus cardinales clave.
        contexto = "destino": qué encontrará AL LLEGAR al waypoint de retorno.

        Si se pasa zona_id y las descripciones de esa zona están cacheadas
        en self._desc_index (descripciones.json), las usa directamente sin
        llamar a ningún LLM (latencia: 0 ms). Solo si la caché no las tiene
        recurre al LLM, y en ese caso usa Groq (texto rápido) en lugar de
        LM Studio (visión lenta).
        """
        if not imgs_360 or not dirs_mirar:
            return ""

        dir_es = {"N": "norte", "E": "este", "S": "sur", "W": "oeste"}
        etiquetas = {"N": "Norte", "E": "Este", "S": "Sur", "W": "Oeste"}
        dirs_validas = [d for d in dirs_mirar if d in imgs_360]
        if not dirs_validas:
            dirs_validas = list(imgs_360.keys())[:2]

        # === Atajo rápido: descripciones cacheadas del catálogo ===
        # Las descripciones de las zonas están pre-generadas con Qwen y
        # guardadas en descripciones.json. Si las encontramos, construimos
        # el bloque sin ninguna llamada LLM.
        if zona_id and self._desc_index:
            partes = []
            faltan = False
            for d in dirs_validas:
                key = f"{zona_id}_{d}"
                desc_cacheada = self._desc_index.get(key, "").strip()
                if not desc_cacheada:
                    faltan = True
                    break
                if contexto == "origen":
                    partes.append(f"HACIA EL {dir_es[d].upper()}: {desc_cacheada}")
                else:
                    partes.append(f"AL LLEGAR, AL {dir_es[d].upper()}: {desc_cacheada}")
            if not faltan and partes:
                return "\n".join(partes)
            # Si falta alguna, caemos al LLM más abajo.

        if contexto == "origen":
            if len(dirs_validas) == 1:
                d = dirs_validas[0]
                prompt = (
                    f"Eres un asistente de navegación en el campus universitario EITE "
                    f"(Las Palmas de Gran Canaria). El usuario está fuera de la ruta. "
                    f"La ruta correcta está hacia el {dir_es[d]} ({dist_m:.0f} m).\n\n"
                    f"Describe lo que ve hacia el {dir_es[d]} en 1-2 frases concretas. "
                    f"Menciona elementos físicos identificables: edificios, vegetación, "
                    f"infraestructura, suelo. Esto le servirá al usuario para orientarse.\n\n"
                    f"Formato exacto (sin añadir nada más):\n"
                    f"HACIA EL {dir_es[d].upper()}: [1-2 frases concretas]"
                )
            else:
                d1, d2 = dirs_validas[0], dirs_validas[1]
                prompt = (
                    f"Eres un asistente de navegación en el campus universitario EITE "
                    f"(Las Palmas de Gran Canaria). El usuario está fuera de la ruta. "
                    f"La ruta correcta está entre el {dir_es[d1]} y el {dir_es[d2]} "
                    f"({dist_m:.0f} m). Debe caminar por en medio de las dos vistas.\n\n"
                    f"Describe en 1-2 frases lo que se ve hacia cada cardinal. "
                    f"Menciona elementos físicos identificables.\n\n"
                    f"Formato exacto (sin añadir nada más):\n"
                    f"HACIA EL {dir_es[d1].upper()}: [1-2 frases]\n"
                    f"HACIA EL {dir_es[d2].upper()}: [1-2 frases]"
                )
        else:  # destino
            if len(dirs_validas) == 1:
                d = dirs_validas[0]
                prompt = (
                    f"Eres un asistente de navegación del campus EITE. Estas fotos "
                    f"son del PUNTO DE LA RUTA al que el usuario debe llegar. "
                    f"Cuando esté allí mirará en la misma dirección de avance.\n\n"
                    f"Describe en 1-2 frases qué verá hacia el {dir_es[d]} cuando llegue, "
                    f"para que reconozca el sitio. Elementos físicos concretos: "
                    f"edificios, vegetación, suelo, infraestructura. "
                    f"Empieza por: 'Al llegar verás hacia el {dir_es[d]} ...'."
                )
            else:
                d1, d2 = dirs_validas[0], dirs_validas[1]
                prompt = (
                    f"Eres un asistente de navegación del campus EITE. Estas fotos "
                    f"son del PUNTO DE LA RUTA al que el usuario debe llegar.\n\n"
                    f"Describe en 1-2 frases qué verá al llegar mirando hacia el "
                    f"{dir_es[d1]} y hacia el {dir_es[d2]}. Elementos físicos "
                    f"identificables.\n\n"
                    f"Formato:\n"
                    f"AL LLEGAR, AL {dir_es[d1].upper()}: [1-2 frases]\n"
                    f"AL LLEGAR, AL {dir_es[d2].upper()}: [1-2 frases]"
                )

        # Fallback con LLM: solo se llega aquí si la caché no tiene las
        # descripciones de la zona. Va por LM Studio porque necesita visión
        # multimodal sobre las fotos (Qwen 2.5-VL). Es la ruta lenta pero
        # rara: el catálogo cubre las 80 zonas.
        content = [{"type": "text", "text": prompt}]
        for d in dirs_validas:
            content.append({"type": "text", "text": f"Foto {etiquetas[d]}:"})
            content.append({
                "type": "image_url",
                "image_url": {"url": _pil_to_b64(imgs_360[d])},
            })
        return self._chat_visual(content, max_tokens=320, temperature=0.3)
