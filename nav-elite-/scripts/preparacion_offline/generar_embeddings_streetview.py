# -*- coding: utf-8 -*-
"""
generar_embeddings_streetview.py
================================
Genera embeddings DINOv2 ViT-L/14 para el catálogo Street View por zonas.

Itera sobre `fotos_streetview/index.json` (estructura {zonas: [...]}), procesa
las 4 imágenes cardinales de cada zona y guarda los vectores en
`fotos_streetview/embeddings.npz`. Cada vector se asocia a un (zona_id, orient).

USO:
    py -X utf8 scripts/generar_embeddings_streetview.py

Cantidad esperada: ~80 zonas × 4 orientaciones = ~320 embeddings.
Coste en CPU: ~10-20 s.
"""

import json
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
import torch

DIR       = Path(__file__).parent.parent
FOTOS_DIR = DIR / "fotos_streetview"
INDEX     = FOTOS_DIR / "index.json"
SALIDA    = FOTOS_DIR / "embeddings.npz"

MODELO = "dinov2_vitl14"   # 1024-dim, ~1.1 GB

_TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

print(f"Cargando modelo DINOv2 {MODELO} …")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Dispositivo: {device}")

model = torch.hub.load("facebookresearch/dinov2", MODELO, verbose=False)
model = model.to(device).eval()
print("  Modelo cargado.")

# ── Cargar index.json (estructura por zonas) ─────────────────────────────────
with open(INDEX, encoding="utf-8") as f:
    idx = json.load(f)

fotos = []
for z in idx["zonas"]:
    zid = z["zona_id"]
    for orient, info in z.get("fotos", {}).items():
        nombre = info.get("archivo") if isinstance(info, dict) else info
        if not nombre:
            continue
        ruta = FOTOS_DIR / nombre
        if not ruta.exists():
            continue
        fotos.append({
            "zona_id":          zid,
            "pano_id":          z["pano_id"],
            "pano_lat":         z["pano_lat"],
            "pano_lon":         z["pano_lon"],
            "es_ruta_zona":     z.get("es_ruta", 0),
            "n_celdas":         z.get("n_celdas", 0),
            "n_celdas_ruta":    z.get("n_celdas_ruta", 0),
            "celda_centroide":  z.get("celda_centroide", ""),
            "orient":           orient,
            "archivo":          nombre,
        })

print(f"Zonas en índice: {len(idx['zonas'])}")
print(f"  de ruta (es_ruta_zona=1):  {sum(1 for z in idx['zonas'] if z.get('es_ruta')==1)}")
print(f"  fuera de ruta:             {sum(1 for z in idx['zonas'] if z.get('es_ruta')==0)}")
print(f"Fotos a procesar: {len(fotos):,}\n")

# ── Generar embeddings ───────────────────────────────────────────────────────
BATCH = 8
embeddings = []

for i in range(0, len(fotos), BATCH):
    batch_meta = fotos[i:i + BATCH]
    tensors = []
    for m in batch_meta:
        img = Image.open(FOTOS_DIR / m["archivo"]).convert("RGB")
        tensors.append(_TRANSFORM(img))

    tensor = torch.stack(tensors).to(device)
    with torch.no_grad():
        feats = model.forward_features(tensor)
        cls = feats["x_norm_clstoken"]
        cls = cls / cls.norm(dim=-1, keepdim=True)

    embeddings.append(cls.cpu().numpy())

    done = min(i + BATCH, len(fotos))
    print(f"  {done:>3}/{len(fotos)} …", end="\r", flush=True)

print()
embeddings = np.vstack(embeddings).astype(np.float32)
print(f"Embeddings shape: {embeddings.shape}")

# ── Guardar ──────────────────────────────────────────────────────────────────
np.savez_compressed(
    SALIDA,
    embeddings        = embeddings,
    zona_ids          = np.array([f["zona_id"]         for f in fotos]),
    pano_ids          = np.array([f["pano_id"]         for f in fotos]),
    orientaciones     = np.array([f["orient"]          for f in fotos]),
    pano_lats         = np.array([f["pano_lat"]        for f in fotos], dtype=np.float64),
    pano_lons         = np.array([f["pano_lon"]        for f in fotos], dtype=np.float64),
    archivos          = np.array([f["archivo"]         for f in fotos]),
    es_ruta_zona      = np.array([f["es_ruta_zona"]    for f in fotos], dtype=np.int8),
    n_celdas          = np.array([f["n_celdas"]        for f in fotos], dtype=np.int32),
    n_celdas_ruta     = np.array([f["n_celdas_ruta"]   for f in fotos], dtype=np.int32),
    celda_centroide   = np.array([f["celda_centroide"] for f in fotos]),
)

kb = SALIDA.stat().st_size // 1024
print(f"Guardado: {SALIDA}  ({kb:,} KB)")
print("COMPLETADO")
