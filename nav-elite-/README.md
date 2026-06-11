# Nav Elite — Sistema de Navegación por IA para el Campus EITE

> Trabajo de Fin de Grado · Universidad de Las Palmas de Gran Canaria  
> Escuela de Ingeniería en Telecomunicación y Electrónica (EITE)  
> Autor: Carlo Madrid  
> Curso: 2024–2025

---

## Índice

1. [Descripción general del proyecto](#1-descripción-general-del-proyecto)
2. [Arquitectura del sistema](#2-arquitectura-del-sistema)
3. [Prerrequisitos e instalación](#3-prerrequisitos-e-instalación)
4. [Estructura de archivos y documentación detallada](#4-estructura-de-archivos-y-documentación-detallada)
   - 4.1 [Datos geoespaciales: `Mapa.geojson` y `Ruta.geojson`](#41-datos-geoespaciales)
   - 4.2 [`analizador_entorno_geometrico.py`](#42-analizador_entorno_geometricospy)
   - 4.3 [`generador_instrucciones.py`](#43-generador_instruccionespy)
   - 4.4 [`importar_a_neo4j.py`](#44-importar_a_neo4jpy)
   - 4.5 [`docker-compose.yml` y workflow n8n](#45-docker-composeyml-y-workflow-n8n)
   - 4.6 [`cliente_n8n.py`](#46-cliente_n8npy)
   - 4.7 [`memoria_sesion.py`](#47-memoria_sesionpy)
   - 4.8 [`visor_analizador.py`](#48-visor_analizadorpy)
   - 4.9 [`scripts/descargar_streetview.py`](#49-scriptsdescargar_streetviewpy)
   - 4.10 [`scripts/generar_embeddings_streetview.py`](#410-scriptsgenerar_embeddings_streetviewpy)
   - 4.11 [`localizador.py`](#411-localizadorpy)
   - 4.12 [`TFG_MAPAv2/` (legacy)](#412-tfg_mapav2)
   - 4.13 [`fotos_streetview/`](#413-fotos_streetview)
   - 4.14 [Archivos de configuración y persistencia](#414-archivos-de-configuración-y-persistencia)
5. [Flujo completo de una sesión de navegación](#5-flujo-completo-de-una-sesión-de-navegación)
6. [Subsistema de localización visual](#6-subsistema-de-localización-visual)
7. [Base de datos de conocimiento: Neo4j](#7-base-de-datos-de-conocimiento-neo4j)
8. [Decisiones de diseño relevantes](#8-decisiones-de-diseño-relevantes)
9. [Limitaciones conocidas y trabajo futuro](#9-limitaciones-conocidas-y-trabajo-futuro)

---

## 1. Descripción general del proyecto

**Nav Elite** es un asistente de navegación peatonal inteligente diseñado para guiar a personas —con especial atención a usuarios con discapacidad visual o movilidad reducida— a través del Campus EITE de la Universidad de Las Palmas de Gran Canaria.

### Ruta cubierta

El sistema implementa un recorrido concreto y real: **desde la entrada peatonal del campus hasta el edificio principal de la EITE**, pasando por los hitos más reconocibles del entorno: la rotonda de acceso, las escaleras exteriores, los edificios colindantes y la vegetación característica. No es un sistema de navegación genérico: está construido sobre el conocimiento específico de este campus.

El recorrido completo abarca **300 celdas de 2m × 2m** (~600 m de longitud) divididas en **9 tramos** separados por **8 checkpoints** —puntos de decisión donde el usuario debe confirmar su llegada antes de recibir la siguiente instrucción.

### Capacidades principales

| Capacidad | Tecnología |
|-----------|-----------|
| Análisis geométrico del entorno | Python puro (trigonometría sobre grid GeoJSON) + ray-casting Bresenham con reglas de altura |
| Instrucciones de navegación | Generador determinista + LLM opcional (Groq Llama 4 Scout) |
| Grafo de conocimiento | Neo4j (`nav.eitedb`) |
| Orquestación de flujos | n8n (Docker, webhook HTTP) |
| Interfaz de usuario | Streamlit (web, sin instalación de cliente) |
| Catálogo visual | Google Street View Static API · 80 zonas × 4 cardinales = 320 fotos |
| Localización visual por foto | DINOv2 ViT-L/14 (1024-dim) + descripciones Qwen 2.5-VL + 3 rondas texto Groq |
| Recuperación fuera de ruta | Bearing geográfico hacia waypoint más cercano + descripción cacheada de origen/destino + malla con flecha exacta |
| Validación humana del Cap 7 | Botones ✅/❌ persistentes + `logs/validacion_cap7.csv` con cronómetro de respuesta |
| Persistencia de sesión | JSON local en `sesiones/` |

### Casos de uso cubiertos (validación del Cap 7)

| Caso | Situación | Comportamiento |
|------|-----------|---------------|
| **1** | Navegación guiada A → B sin foto | El usuario avanza por los 9 tramos pulsando *✅ He llegado al checkpoint*. n8n + Neo4j responden en ~0,1 s |
| **2** | Foto subida estando en la zona del tramo activo | Mensaje verde inline *"Estás actualmente en la ruta"*, sin cambio de pantalla |
| **3** | Foto subida estando en una zona de ruta de un tramo posterior | Salto automático de checkpoints, tarjetas renovadas, mensaje *"🟢 Saltaste N checkpoint(s)"* |
| **4** | Foto subida fuera de ruta | Cambio a pantalla `reorientando` con malla, flecha al bearing exacto, galería del destino y botón *He llegado al punto* |

### Scope y limitaciones de diseño

Este sistema es un **prototipo de investigación para TFG**. Cubre una ruta fija; no es un sistema de navegación generalizado para todo el campus. La interfaz es una web app en Streamlit, accesible desde cualquier navegador en la misma red, diseñada para demostración y evaluación académica, no para despliegue en producción.

---

## 2. Arquitectura del sistema

El sistema tiene dos pipelines bien diferenciadas: la **pipeline de preparación** (se ejecuta una sola vez para construir el conocimiento) y la **pipeline de ejecución** (se usa en tiempo real durante la navegación).

```
╔══════════════════════════════════════════════════════════════════════╗
║                   PIPELINE DE PREPARACIÓN (offline)                  ║
╚══════════════════════════════════════════════════════════════════════╝

 QGIS (edición manual sobre foto aérea)
    │
    ├──► Mapa.geojson          ──► analizador_entorno_geometrico.py ─┐
    │    (41.072 celdas, 2m²)                                         │
    │                                                                  ▼
    └──► Ruta.geojson          ──► generador_instrucciones.py ──► scripts/importar_a_neo4j.py
         (300 celdas, 9 tramos)    (det. + LLM Groq opcional)         │
                                                                       ▼
 TFG_MAPAv2/fotos_campus/                                        Neo4j: nav.eitedb
    │                                                             (grafo de conocimiento)
    ▼
 scripts/descargar_streetview.py (Google Street View Static API)
    │   · 1.835 celdas transitables → sondeo metadata (gratis)
    │   · Agrupa por pano_id → 80 zonas únicas
    │   · Descarga 4 cardinales por zona
    ▼
 fotos_streetview/ (320 fotos .jpg + index.json)
    │   · 80 zonas × N/E/S/W
    │   · cada zona enlaza ~22 celdas que comparten panorama
    ▼
 scripts/generar_descripciones_streetview.py (Qwen 2.5-VL local)
    │
    ▼
 fotos_streetview/descripciones.json (320 descripciones, clave {zona_id}_{orient})
    │
    ▼
 scripts/generar_embeddings_streetview.py (DINOv2 ViT-L/14, CPU)
    │
    ▼
 fotos_streetview/embeddings.npz (320 × 1024 float32)

╔══════════════════════════════════════════════════════════════════════╗
║                   PIPELINE DE EJECUCIÓN (tiempo real)                ║
╚══════════════════════════════════════════════════════════════════════╝

 visor_analizador.py (Streamlit UI)
    │
    ├──► cliente_n8n.py ──► n8n workflow (Docker :5678)
    │    (HTTP POST al         │
    │     webhook)             └──► Neo4j HTTP REST ──► instrucción JSON
    │
    ├──► memoria_sesion.py (persiste estado en sesiones/<id>.json)
    │
    └──► localizador.py (cuando el usuario sube una foto)
         │
         ├── DINOv2: embedding foto usuario → similitud coseno (top-15 sobre 320)
         ├── → _chat_visual: Qwen 2.5-VL (LM Studio) describe la foto · Groq Vision fallback
         ├── → _chat_texto: 3 rondas Groq Llama 4 Scout (15→5→3→1) sobre descripciones cacheadas
         ├── → devuelve zona_id, celdas, es_ruta_zona, n_celdas_ruta, celda_centroide
         └── recovery_sweep(): waypoint más cercano + bearing exacto + descripciones cacheadas
              (origen y destino) leídas de fotos_streetview/descripciones.json
```

---

## 3. Prerrequisitos e instalación

### Software necesario

| Componente | Versión | Notas |
|-----------|---------|-------|
| Python | 3.12 o 3.13 | Asegúrate de usar siempre el mismo intérprete |
| Docker Desktop | ≥ 4.x | Para ejecutar n8n |
| Neo4j Desktop | 5.x | Crear base de datos `nav.eitedb` manualmente |
| QGIS | 3.x | Solo para editar/regenerar el mapa |

### Paso 1: Instalación de dependencias Python

```bash
py -m pip install streamlit pandas matplotlib plotly
py -m pip install neo4j
py -m pip install requests
py -m pip install pyproj numpy
py -m pip install torch torchvision Pillow groq
```

> **Importante:** En Windows con múltiples versiones de Python instaladas, usar siempre `py -m pip` (no `pip` suelto) para garantizar que el paquete se instala en el mismo intérprete que ejecutará los scripts.

### Paso 2: Arrancar Neo4j

1. Abrir Neo4j Desktop
2. Crear una nueva base de datos llamada **`nav.eitedb`**
3. Configurar: URI `bolt://127.0.0.1:7687`, usuario `neo4j`, contraseña `<TU_PASSWORD_NEO4J>`
4. Arrancar la base de datos

### Paso 3: Arrancar n8n (Docker)

```bash
docker-compose up -d
```

Acceder a `http://localhost:5678` (usuario: `admin`, contraseña: `<TU_PASSWORD_N8N>`).

**Importar el workflow:** En la UI de n8n, ir a *Workflows → Import from file* y seleccionar `infra/Nav Elite - Sistema de Navegacion.json`. Activar el workflow (toggle en la esquina superior derecha).

> `infra/n8n_workflow.json` es una copia de respaldo del mismo workflow. El archivo definitivo es `infra/Nav Elite - Sistema de Navegacion.json`.

### Paso 4: Configurar claves Groq

Crear `groq_keys.json` en el directorio del proyecto:

```json
{
  "keys": ["gsk_tu_clave_aqui", "gsk_clave_de_respaldo"],
  "current_index": 0
}
```

El campo `current_index` permite rotar entre múltiples claves para evitar límites de tasa (rate limits) de la API gratuita. El sistema leerá la clave en posición `current_index % len(keys)`.

### Paso 5: Importar el grafo a Neo4j

```bash
py -X utf8 scripts/importar_a_neo4j.py --limpiar
```

Este paso tarda varios minutos la primera vez. Solo es necesario repetirlo si cambia el mapa o la ruta.

### Paso 6: Preparar el catálogo visual Street View

> **Requisito previo:** API key de Google Maps Platform (Street View Static API + Street View Metadata) en `streetview_key.txt`. Cubierto por el crédito gratuito mensual de Google Maps Platform.

```powershell
# Solo necesario la primera vez (o si cambian las zonas)
py -X utf8 scripts/descargar_streetview.py             # sondeo metadata + descarga 4 cardinales/zona
py -X utf8 scripts/generar_embeddings_streetview.py    # 320 embeddings DINOv2
py -X utf8 scripts/generar_descripciones_streetview.py # 320 descripciones Qwen 2.5-VL (LM Studio)
```

`generar_embeddings_streetview.py` descarga el modelo DINOv2 ViT-L/14 (~1.1 GB) la primera vez y lo cachea en `~/.cache/torch/hub/`. Las ejecuciones posteriores usan la caché y tardan 3-5 segundos. `generar_descripciones_streetview.py` es reanudable: si se interrumpe, al relanzar continúa donde paró. Requiere LM Studio corriendo con Qwen 2.5-VL-7B-Instruct cargado en `http://127.0.0.1:1234`.

> **Marcaje de obstáculos**: si `Mapa.geojson` cambia (nuevas entidades en QGIS), relanza también `py -X utf8 scripts/marcar_obstaculos.py` para reescribir `es_obstaculo=1` en edificios, pabellones, vegetación, palmeras y parking. Crea backup en `Mapa.geojson.bak_obstaculos` y vuelve a ejecutarse antes de `scripts/importar_a_neo4j.py --limpiar`.

> **Nota sobre credenciales:** La URI de Neo4j (`bolt://127.0.0.1:7687`), el usuario (`neo4j`) y la contraseña (`<TU_PASSWORD_NEO4J>`) están configurados en `importar_a_neo4j.py` y en la consulta HTTP del workflow n8n. Si se usa una contraseña diferente, hay que actualizarla en ambos sitios. La URL del webhook de n8n (`http://localhost:5678/webhook/nav-elite`) está en `cliente_n8n.py` como constante `WEBHOOK_URL`.

### Paso 7: Lanzar la interfaz

```bash
py -m streamlit run visor_analizador.py
```

Streamlit abre automáticamente el navegador en `http://localhost:8501`.

---

## 4. Estructura de archivos y documentación detallada

```
nav-elite/
├── visor_analizador.py              # app Streamlit principal
├── analizador_entorno_geometrico.py # núcleo geométrico
├── generador_instrucciones.py       # generador de instrucciones (det. + LLM)
├── cliente_n8n.py                   # cliente HTTP hacia n8n
├── localizador.py                   # localización visual DINOv2 + Groq
├── memoria_sesion.py                # persistencia de sesión
├── Mapa.geojson                     # grid 41.072 celdas campus EITE
├── Ruta.geojson                     # 300 celdas del recorrido
├── groq_keys.json                   # claves API Groq (no en repo)
├── README.md
├── docker-compose.yml               # contenedor n8n
│
├── docs/                            # documentación del proyecto
│   ├── DESARROLLO.md                # historial de decisiones de desarrollo
│   ├── REGLAS_DISENO.md             # parámetros inmutables del sistema
│   └── Informe_proyecto_navegacion_EITE.docx
│
├── infra/                           # configuración de infraestructura
│   ├── Nav Elite - Sistema de Navegacion.json  # workflow n8n (definitivo)
│   ├── n8n_workflow.json            # copia de respaldo del workflow
│   └── neo4j_datos.txt             # comandos Cypher de referencia
│
├── scripts/                                # scripts de preparación offline
│   ├── importar_a_neo4j.py                 # construye el grafo Neo4j
│   ├── marcar_obstaculos.py                # marca es_obstaculo=1 por regex de nombre
│   ├── descargar_streetview.py             # sondeo + descarga de panos Street View
│   ├── generar_descripciones_streetview.py # descripciones Qwen 2.5-VL (LM Studio)
│   ├── generar_embeddings_streetview.py    # embeddings DINOv2 de las 320 fotos
│   └── resumen_validacion.py               # agrega logs/validacion_cap7.csv
│
├── logs/                                   # logs generados en ejecución (no en repo)
│   ├── nav_elite.log                       # SEND/RESP de cliente_n8n + EVAL del Cap 7
│   └── validacion_cap7.csv                 # CSV estructurado de validación humana
│
├── fotos_streetview/                       # catálogo Street View por zonas (≈25 MB)
│   ├── *.jpg (320 fotos: 80 zonas × N/E/S/W)
│   ├── index.json                          # 80 zonas con pano_id, lat/lon, celdas
│   ├── embeddings.npz                      # DINOv2 (320 × 1024) + arrays auxiliares
│   └── descripciones.json                  # 320 descripciones Qwen, clave {zona_id}_{orient}
│
└── sesiones/                               # sesiones JSON persistidas (no en repo)
```

> **Nota sobre `scripts/`:** los scripts de preparación se ejecutan offline (una vez) para construir el grafo Neo4j y el índice de fotos. No son importados por `visor_analizador.py`. Los módulos Python importables (`analizador_entorno_geometrico`, `generador_instrucciones`, etc.) permanecen en raíz para que los imports funcionen sin manipulación de `sys.path`.

---

### 4.1 Datos geoespaciales

#### `Mapa.geojson`

Creado en **QGIS** sobre fotografía aérea del campus. Contiene **41.072 polígonos cuadrados de 2m × 2m** cubriendo el área completa del campus EITE. Sistema de coordenadas: **EPSG:32628** (UTM Zona 28N, unidades en metros).

La decisión de usar celdas de 2m × 2m responde a dos criterios:
- **Precisión para el peatón**: una celda de 2m es del orden de un paso y medio —suficientemente fino para describir posiciones relativas ("a tu derecha")
- **Manejabilidad**: celdas de 1m elevarían el número de features a ~165.000, aumentando el tiempo de análisis sin ganancia perceptible para el usuario

Propiedades relevantes por celda:

| Propiedad | Tipo | Descripción |
|-----------|------|-------------|
| `id` | string | Identificador único (`"col_fila"`) |
| `col`, `fila` | int | Posición en el grid (sistema de cuadrícula) |
| `centro_x`, `centro_y` | float | Coordenadas UTM del centro de la celda |
| `nombre_objeto` | string\|null | Nombre del elemento del campus |
| `prioridad_objeto` | 1\|2\|3 | Importancia visual: P1=cartel/escalera/rotonda, P2=edificio, P3=vegetación |
| `transitable` | 0\|1 | Si el peatón puede pasar por esta celda |
| `es_ruta` | 0\|1 | Si pertenece al corredor de ruta activo |
| `es_landmark` | 0\|1 | Si es un hito visual identificable |
| `es_obstaculo` | 0\|1 | Si bloquea la visión de otros hitos (edificios, muros) |
| `es_checkpoint` | int\|null | Número de checkpoint (si es punto de control) |
| `es_inicial`, `es_final` | 0\|1 | Puntos de inicio/fin del recorrido |
| `numero_ruta` | int\|null | Posición en la secuencia de la ruta |

**Estadísticas del mapa:**
- 41.072 celdas totales
- 14.198 celdas con "valor" (transitable=1 ó es_landmark=1 ó es_ruta=1)
- ~45 entidades nombradas (hitos del campus)

#### `Ruta.geojson`

Contiene las **300 celdas del corredor de ruta** en orden de recorrido. Cada feature tiene `numero_ruta` (0–299) y `es_checkpoint` para las 8 celdas que son checkpoints intermedios.

**Distribución de puntos de la ruta:**
- 1 punto inicial (`es_inicial=1`)
- 8 checkpoints intermedios (`es_checkpoint = 1..8`)
- 1 punto final (`es_final=1`)
- 290 waypoints intermedios (sin clasificación especial)

Los **8 checkpoints** son los puntos de decisión real del recorrido: giros, cruces, cambios de dirección significativos. El usuario confirma su llegada a cada uno antes de recibir la siguiente instrucción.

**Conexión con otros módulos:** ambos GeoJSON son la fuente de datos para `analizador_entorno_geometrico.py`, `generador_instrucciones.py`, `scripts/importar_a_neo4j.py`, `scripts/descargar_streetview.py` y `visor_analizador.py`. `scripts/marcar_obstaculos.py` reescribe el campo `es_obstaculo` de `Mapa.geojson` (con backup en `Mapa.geojson.bak_obstaculos`) basándose en patrones regex del `nombre_objeto`.

---

### 4.2 `analizador_entorno_geometrico.py`

**Función:** Núcleo matemático del sistema. Analiza qué hitos son visibles desde cada punto del camino usando exclusivamente geometría determinista (sin LLM, sin red neuronal).

**Motivación del diseño determinista:**  
Los modelos de lenguaje son inconsistentes cuando se les pide evaluar posiciones relativas ("¿el edificio está a la derecha o a la izquierda?"). Variaban entre llamadas según el contexto de la conversación. La solución fue separar completamente el análisis espacial —que siempre necesita ser correcto— de la generación de texto: el analizador calcula los hechos geométricos y el LLM solo redacta con esos datos ya calculados.

**Algoritmo de análisis de entorno:**

```
Para cada punto camino[i]:

  1. Vector de avance: (vx, vy) = camino[i+1] - camino[i]
     → este vector define 0° (la dirección hacia donde va el peatón)

  2. Para cada celda del grid dentro del radio máximo (40 m):
     · dx = celda.col - camino[i].col
     · dy = celda.fila - camino[i].fila
     · ángulo relativo = atan2(lado, frente)  donde:
           frente = vx·dx + vy·dy      (componente en dirección de avance)
           lado   = (vx·dy - vy·dx) × SIGNO_DERECHA

  3. Clasificar en 6 sectores según el ángulo:
     DELANTE           :  -45° .. +45°   (cono frontal amplio)
     DELANTE_DERECHA   :  +45° .. +77°
     DELANTE_IZQUIERDA :  -77° .. -45°
     DERECHA           :  +77° .. +110°
     IZQUIERDA         : -110° .. -77°
     DETRAS            :  resto (> 110° o < -110°)

  4. Por cada sector, barrido sucesivo en tres anillos:
     B1: 0–8 m   → hito INMEDIATO  (presente desde donde está el usuario)
     B2: 8–20 m  → hito MEDIO      (visible durante el avance)
     B3: 20–40 m → hito al FONDO   (referencia de llegada al checkpoint)
     → se guarda el hito de menor prioridad numérica (P1 > P2 > P3)

  5. Si ningún barrido encuentra hito: búsqueda en "corredor extendido"
     → recorre toda la secuencia de waypoints de la ruta (los 300 puntos) buscando
       en cada uno si hay algún hito en el sector pedido dentro del radio B3 (40 m).
       Activa cuando la zona del path está completamente vacía de landmarks (pasillo
       entre dos edificios sin elementos etiquetados). Garantiza que siempre hay al
       menos una referencia visual, aunque sea lejana.
```

**Por qué 6 sectores y no 4:**  
El prototipo inicial usaba 4 sectores (delante/derecha/izquierda/detrás). El problema era que un hito "a 50° delante y a la derecha" se asignaba al sector DELANTE, produciendo instrucciones del tipo "tendrás el edificio delante" cuando visualmente el usuario lo veía claramente a su derecha. Los dos sectores intermedios `DELANTE_DERECHA` y `DELANTE_IZQUIERDA` (±45° a ±77°) resuelven esta ambigüedad sin añadir complejidad excesiva.

**Parámetros clave:**

```python
CELL_SIZE_M = 2.0              # metros por celda
RADIOS_M = [8.0, 20.0, 40.0]  # radios de los 3 barridos
SIGNO_DERECHA = -1             # inversión convenio imagen → convenio peatón
UMBRAL_VISIBILIDAD = 0.30      # ratio mínimo celdas visibles / totales por entidad
```

**La convención SIGNO_DERECHA:**  
GeoJSON (y QGIS) usan convenio de imagen: el eje Y crece hacia el sur. Para un peatón caminando al norte (`vy < 0` en coordenadas de imagen), su derecha física es la columna creciente (`dx > 0`). El producto vectorial 2D `vx·dy - vy·dx` con estos valores daría un resultado negativo para "derecha". `SIGNO_DERECHA = -1` invierte el resultado para que "derecha del peatón" sea positivo, coherente con la descripción verbal.

**Bloqueo visual por altura (Fase 11, Sub-fase L+M):**  
La función `_hay_obstaculo_entre(grid, origen, destino_col, destino_fila, nombre_destino, solo_grandes=False)` aplica un ray-casting Bresenham desde el peatón hasta cada celda del sector. Las celdas intermedias con `es_obstaculo=1` se evalúan en dos niveles de altura:

| Clasificación | Regex (anclado al inicio del nombre) | Ejemplos | Tapa qué |
|---|---|---|---|
| Obstáculo **grande** | `^(edificio\|pabellón)\b` | Edificio Ingeniería Industrial, Pabellón Tafira | TODO lo que tiene detrás |
| Obstáculo **vegetal** | `^(zona vegetación\|vegetación\|palmera\|parking)` | Zona Vegetación lateral, Palmeras delanteras, Parking pabellón | Hitos pequeños sí; edificios detrás **no** (sobresalen) |

Reglas resultantes:

- **Hito normal detrás de un edificio**: oculto (rayo bloqueado).
- **Edificio detrás de vegetación**: visible (la vegetación no oculta edificios).
- **Hito "siempre visible"** (carteles, rotondas, pasos de peatón — postes/marcas en suelo que sobresalen por encima del verde): se invoca `_hay_obstaculo_entre(..., solo_grandes=True)`. Solo cuentan como bloqueadores los edificios y pabellones. La vegetación no los tapa, pero un edificio sí.
- **Una entidad no se tapa a sí misma**: las celdas del propio edificio no bloquean rayos hacia otras celdas del mismo edificio.

**Umbral de visibilidad del 30 %**: tras recolectar todas las celdas de cada entidad en el sector (visibles y bloqueadas), se descarta la entidad si `len(visibles) / total < 0.30`. **El umbral se aplica a TODAS las entidades**, incluidas las "siempre visibles": si un edificio entero tapa un cartel, su ratio cae a 0 % y se descarta junto con las demás. Antes de la Sub-fase M los carteles eran inmunes; ahora siguen siendo prioritarios y resistentes a la vegetación, pero **sí caen** cuando un edificio los oculta físicamente.

**Marcaje de `es_obstaculo`**: el flag no se edita a mano en QGIS; lo establece `scripts/marcar_obstaculos.py` recorriendo `Mapa.geojson` con los patrones de arriba y reescribiendo el fichero (`Mapa.geojson.bak_obstaculos` como copia de seguridad). Resultado: 7.598 celdas marcadas como obstáculo en 9 entidades del campus.

**Funciones exportadas:**

| Función | Descripción |
|---------|-------------|
| `analizar_entorno(grid, camino, idx)` | Función principal; devuelve dict completo de hitos por sector |
| `agrupar_entorno_simple(entorno, umbral)` | Fusiona 6 sectores en 4 macro-sectores para Neo4j |
| `vector_movimiento(camino, idx)` | Calcula el vector de avance normalizado entre waypoints |
| `angulo_relativo(origen, celda, vector)` | Ángulo relativo de una celda respecto al vector de avance |
| `clasificar_sector(angulo)` | Mapea un ángulo al nombre de sector |
| `_es_obstaculo_grande(nombre)` / `_es_obstaculo_vegetal(nombre)` | Clasificación por altura para el ray-casting |
| `_hay_obstaculo_entre(...)` | Test de oclusión con regla de altura + parámetro `solo_grandes` |
| `_prioridad_canonica(nombre, prioridad_qgis)` | Aplica `_REGLAS_PRIORIDAD` antes de leer QGIS |

---

### 4.3 `generador_instrucciones.py`

**Función:** Toma el inventario de hitos calculado por el analizador y genera el texto de la instrucción de navegación en tres partes narrativas. Soporta dos modos: determinista (por plantillas) y LLM (Groq).

**Estructura de salida de una instrucción:**

```json
{
  "indice": 3,
  "origen": "CP2",
  "destino": "CP3",
  "distancia_m": 34.0,
  "tiempo_s": 28,
  "parte1": "Desde donde estás verás el acceso de escaleras a tu derecha...",
  "parte2": "Mientras avanzas, el edificio principal queda a tu izquierda...",
  "parte3": "Al llegar al checkpoint tendrás la rotonda delante...",
  "instruccion_completa": "Desde donde estás verás el acceso de escaleras...",
  "uso_llm": true,
  "_inventario": { "hitos": [...] }
}
```

**Modo determinista:** construye el texto por plantillas fijas:
- parte1 ← hito B1 en sector DELANTE del punto origen
- parte2 ← hito B2 en sector lateral durante el avance
- parte3 ← hito B1/B2 en sector DELANTE del punto destino

**Modo LLM (Groq):** envía el inventario completo de hitos (sector, distancia, prioridad, trayectoria) al modelo Llama 4 Scout y le pide que redacte el texto final en lenguaje natural. El LLM solo recibe datos ya calculados: nunca tiene que decidir qué hay a la derecha o a la izquierda.

**Función `nombre_humano()`:** convierte nombres internos del GeoJSON (e.g. `"ESCALERAS_EXTERIORES_SUR"`) en nombres legibles (`"escaleras exteriores sur"`). Usada también por `importar_a_neo4j.py`.

---

### 4.4 `importar_a_neo4j.py`

**Función:** Script de importación que construye el grafo de conocimiento completo en Neo4j. Se ejecuta fuera de línea (una sola vez o al actualizar el mapa) usando el driver Bolt nativo.

**Schema del grafo:**

```
Nodos:
  (:PuntoCamino {celda_id, col, fila, tipo, numero_ruta, es_inicial, es_final})
  (:Hito        {nombre, prioridad, centroide_col, centroide_fila, n_celdas})
  (:Tramo       {indice, distancia_m, tiempo_s, supera_umbral})
  (:Instruccion {parte1, parte2, parte3, instruccion_completa, uso_llm})

Relaciones:
  (PuntoCamino)-[:SIGUIENTE_PASO {distancia_m}]->(PuntoCamino)
  (PuntoCamino)-[:VE {sector, distancia_m, barrido, n_celdas}]->(Hito)
  (PuntoCamino)-[:NO_VE {razon, distancia_m}]->(Hito)
  (PuntoCamino)-[:ORIGEN_DE]->(Tramo)
  (PuntoCamino)-[:DESTINO_DE]->(Tramo)
  (Tramo)-[:TIENE_INSTRUCCION]->(Instruccion)
```

**La relación `:VE`** almacena el fingerprint de visibilidad de cada punto del camino: sector, distancia y número de barrido en que se detectó el hito. Esta información era el núcleo del sistema de localización por texto (hoy reemplazado por localización visual).

**La relación `:NO_VE`** registra los hitos que el peatón definitivamente NO puede ver, con dos razones posibles:
- `fuera_de_rango`: la distancia supera 40 m (radio máximo de barrido)
- `bloqueado`: el hito está dentro del radio pero hay obstáculos interpuestos (celdas con `es_obstaculo=1`)

**Acceso desde n8n vs. desde Python:**
- `importar_a_neo4j.py` → Bolt `bolt://127.0.0.1:7687` (driver `neo4j` nativo)
- n8n HTTP Request → API REST `http://host.docker.internal:7474/db/nav.eitedb/tx/commit`

Ambos acceden a la misma base de datos, pero por protocolos distintos. n8n usa HTTP porque es la única opción disponible desde su sandbox Docker sin módulos externos.

---

### 4.5 `docker-compose.yml` y workflow n8n

#### `docker-compose.yml`

Levanta n8n en Docker, exponiéndolo en `localhost:5678`:

```yaml
services:
  n8n:
    image: n8nio/n8n:latest
    ports: ["5678:5678"]
    environment:
      - N8N_BASIC_AUTH_ACTIVE=true
      - N8N_BASIC_AUTH_USER=admin
      - N8N_BASIC_AUTH_PASSWORD=<TU_PASSWORD_N8N>
    extra_hosts:
      - "host.docker.internal:host-gateway"  # permite al contenedor acceder a Neo4j en el host
    volumes:
      - nav_elite_n8n_data:/home/node/.n8n
```

La entrada `extra_hosts` es crítica: sin ella, n8n corriendo en Docker no puede resolver `host.docker.internal` (el nombre DNS que apunta al host) y las llamadas HTTP a Neo4j fallarían con error de conexión.

#### `infra/Nav Elite - Sistema de Navegacion.json`

Workflow n8n que actúa como el orquestador del sistema. Se importa en la UI de n8n una sola vez. Contiene los siguientes nodos:

| Nodo | Tipo | Función |
|------|------|---------|
| Webhook | Trigger | Recibe POST en `/webhook/nav-elite` |
| Switch | Lógica | Ramifica según `event_type` |
| Prep Instruccion | Code | Construye el body de la consulta Cypher para Neo4j |
| HTTP Request Neo4j | HTTP | POST a la API transaccional de Neo4j |
| Formatear Instruccion | Code | Extrae y formatea los datos de la respuesta JSON |
| Respond to Webhook | Response | Devuelve el JSON final al cliente |

**Flujo de `iniciar_navegacion` / `checkpoint_superado`:**

```
Webhook → Switch → Prep Instruccion
                       ↓ (construye neo4j_body con la consulta Cypher)
                   HTTP Request Neo4j
                       ↓ (consulta: MATCH (t:Tramo {indice:N})-[:TIENE_INSTRUCCION]→...)
                   Formatear Instruccion
                       ↓ (extrae parte1/parte2/parte3, maneja errores)
                   Respond to Webhook
                       ↓ {ok:true, accion:"instruccion", parte1, parte2, parte3}
```

**Problema de doble codificación resuelto:**  
Al serializar el body de la consulta Neo4j desde un nodo Code a un nodo HTTP Request, n8n v4 con `specifyBody: "string"` re-escapaba el JSON ya serializado. La solución fue usar `specifyBody: "json"` con `JSON.parse()`:

```json
{
  "contentType": "json",
  "specifyBody": "json",
  "jsonBody": "={{ JSON.parse($('Prep Instruccion').first().json.neo4j_body) }}"
}
```

`JSON.parse()` convierte el string a objeto JavaScript antes de que n8n lo serialice, evitando el doble escape.

---

### 4.6 `cliente_n8n.py`

**Función:** Cliente HTTP Python que encapsula toda la comunicación con el webhook de n8n. Actúa como capa de abstracción entre Streamlit y n8n.

**API pública:**

```python
iniciar_navegacion(sesion_id: str | None) → dict
checkpoint_superado(sesion_id: str, tramo_siguiente: int, contexto: dict) → dict
input_usuario(sesion_id: str, texto: str, contexto: dict) → dict  # ver nota
ping() → bool
contexto_vacio() → dict
actualizar_contexto(ctx: dict, respuesta: dict) → dict
```

> **Nota sobre `input_usuario()`:** Esta función era el punto de entrada para el sistema de localización por texto (el usuario describía lo que veía y n8n consultaba el grafo `:VE`/`:NO_VE` para inferir su posición). Con la migración a localización visual por foto, ya no se usa en el flujo principal, pero se mantiene en el código por si se quiere recuperar esa funcionalidad o hibridarla con la visual.

**Sistema de logging:**  
Todo el tráfico se registra en `nav_elite.log` con timestamp. El formato distingue envíos (`>>> SEND`) y respuestas (`<<< RESP`), permitiendo reproducir exactamente la secuencia de llamadas de una sesión fallida:

```
2025-05-06 10:32:15 [DEBUG] >>> SEND [iniciar_navegacion]  {"event_type": "iniciar_navegacion", ...}
2025-05-06 10:32:16 [DEBUG] <<< HTTP 200  body='{"ok":true,"accion":"instruccion",...}'
```

**Manejo de errores sin excepción:**  
`_post()` captura todos los errores (`ConnectionError`, `Timeout`, respuesta vacía, respuesta no-JSON) y los convierte en `{"ok": False, "error": "..."}`. Streamlit siempre recibe un dict con clave `ok`, lo que simplifica enormemente el código de la UI.

**Función `actualizar_contexto()`:**  
Integra la respuesta de n8n en el contexto local acumulando hitos confirmados y descartados entre turnos. El contexto se transmite de vuelta a n8n en cada llamada como memoria de la conversación.

---

### 4.7 `memoria_sesion.py`

**Función:** Gestiona el estado completo de una sesión de navegación, persistiéndolo en `sesiones/<id>.json` (el directorio se crea automáticamente). Permite reanudar sesiones interrumpidas y auditar el historial completo.

**Estructura de un fichero de sesión:**

```json
{
  "sesion_id": "a1b2c3d4",
  "timestamp_inicio": "2025-05-06T10:30:00+00:00",
  "timestamp_ultimo": "2025-05-06T10:45:23+00:00",
  "situacion": "en_ruta",
  "turno": 12,
  "tramo_actual": 4,
  "checkpoints_superados": ["CP1", "CP2", "CP3"],
  "waypoint_confirmado": null,
  "candidatos_waypoint": [],
  "hitos_confirmados": [
    {"nombre": "Rotonda", "sector": "delante", "turno": 7}
  ],
  "hitos_descartados": [],
  "historial_dialogo": [
    {"turno": 1, "rol": "sistema", "texto": "Desde la entrada verás..."},
    {"turno": 2, "rol": "usuario", "texto": "He llegado al checkpoint"}
  ],
  "eventos": [
    {"turno": 3, "tipo": "checkpoint_superado", "checkpoint": "CP1"}
  ]
}
```

**Máquina de estados de la sesión** (distinta de la UI):

> Esta máquina de estados es la de la *sesión de navegación* persistida en JSON, no la de la interfaz Streamlit. La UI tiene sus propios estados (`idle → navegando → localizando → completado`); los estados de sesión reflejan la situación geográfica del usuario, no el estado de la pantalla.

```
en_ruta ──► localizando ──► fuera_de_ruta
   ▲              │                │
   └──────────────┴────────────────┘
                  │
              completada
```

**Integración con el LLM:**  
`construir_payload_llm()` combina el system prompt base + el contexto de sesión en lenguaje estructurado + los últimos N turnos del historial de diálogo, generando el array de mensajes listo para cualquier API compatible con OpenAI. Esto garantiza que el LLM siempre tiene acceso al estado completo de la sesión.

> **Nota:** Las funcionalidades de `hitos_confirmados` y `hitos_descartados` fueron diseñadas para el sistema de localización por texto (preguntar al usuario si ve la rotonda). Con la migración a localización visual por foto, estos campos no se usan en el flujo principal, pero permanecen en la estructura por si se recupera esa funcionalidad.

---

### 4.8 `visor_analizador.py`

**Función:** Interfaz web completa del sistema, implementada en Streamlit. Sirve tanto de herramienta de análisis y depuración del mapa (pestañas técnicas) como de interfaz de usuario final para la navegación (pestaña Navegación).

**Caché de Streamlit — `@st.cache_data` vs `@st.cache_resource`:**

Streamlit rerenderiza todo el código Python en cada interacción del usuario. Sin caché, el GeoJSON (41.072 features) se cargaría desde disco en cada click. Se usan dos tipos de caché distintos:

| Decorador | Cuándo usarlo | En este proyecto |
|-----------|--------------|-----------------|
| `@st.cache_data` | Datos serializables (JSON, DataFrames, listas) | GeoJSON, instrucciones, index.json fotos |
| `@st.cache_resource` | Objetos no serializables (modelos ML, conexiones) | `LocalizadorVisual` (DINOv2 cargado en memoria) |

`@st.cache_resource` garantiza que el modelo DINOv2 (~1.1 GB en RAM) se inicializa exactamente una vez por sesión del servidor, no una vez por usuario ni una vez por interacción.

**Cabecera y sidebar de estado del sistema (Fase 10, mayo 2026):**

La cabecera del visor se simplificó para enfocarse en la identidad de producto: título "🚶 Navegador por visión EITE" con favicon `🚶`, sin subtítulo técnico ni cinco `st.metric` (Celdas grid, Celdas camino, etc.) en el Home. El estado de los servicios se trasladó a la **sidebar**, sección "Estado del sistema", cacheada con `@st.cache_data(ttl=15)`:

| Componente | Check | Cómo se valida |
|---|---|---|
| n8n | 🟢/🔴 | `requests.get("http://localhost:5678", timeout=1.0)` |
| Neo4j | 🟢/🔴 | `socket.create_connection(("127.0.0.1", 7687), timeout=0.5)` (puerto Bolt, sin autenticar) |
| LM Studio | 🟢/🔴 | `requests.get("http://127.0.0.1:1234/v1/models", timeout=1.0)` |
| Descripciones | 🟢/🟡/🔴 | `len(json.loads(fotos_streetview/descripciones.json))` vs 320 |
| Embeddings | 🟢/🟡/🔴 | `np.load(fotos_streetview/embeddings.npz)["zona_ids"].shape[0]` vs 320 |

Sobre los checks, una mini-card con métricas relevantes de la ruta activa (`distancia`, `tiempo estimado`, `checkpoints`). Las métricas internas (Celdas grid, Celdas camino) se eliminaron por no aportar al usuario.

**Icono de carga del status widget:**  
Streamlit muestra por defecto un SVG animado que parece una persona corriendo/silla. Se inyecta CSS que oculta el SVG (`opacity:0`) y superpone un spinner circular CSS (`::before` con border-radius 50% + animación `rotate`) sobre el contenedor `[data-testid="stStatusWidget"]`, manteniendo el layout intacto.

**Pestañas de la interfaz (estado actual):**

| Pestaña | Audiencia | Contenido |
|---------|-----------|-----------|
| 🧭 Navegación | Usuario final | Flujo de navegación interactivo completo + panel de reorientación con bearing exacto |
| 🗺 Mapa | Desarrollador | Vista general del campus (matplotlib, sin leyenda flotante) |
| 🎯 Malla interactiva | Desarrollador | Plotly interactivo: barridos B1/B2/B3, sectores, hitos; layout 2 columnas (malla + datos) |
| 🔀 Trazas de movimiento | Desarrollador | Zoom matplotlib por checkpoint (izquierda) + tabla coloreada (derecha) |
| 📦 JSON | Desarrollador | Exportación cruda de los tramos |
| 🎙 Simulación | Desarrollador/Demo | Simulación guiada animada con frames pre-renderizados (sin parpadeo) |

**Funciones auxiliares de visualización:**

| Función | Descripción |
|---------|-------------|
| `_pintar_mapa(grid, camino, corredor)` | Mapa global matplotlib; sin leyenda (solo visible en pantalla completa) |
| `_pintar_zoom_checkpoint(grid, camino, idx, radio, corredor)` | Zoom matplotlib en celda concreta: sectores, anillos B1/B2/B3, rombos, flecha avance |
| `_pintar_malla_interactiva(grid, camino, idx, radio)` | Malla Plotly interactiva: scrollZoom interno, `use_container_width=True` (responsiva al zoom del navegador) |
| `_pintar_mapa_reorientacion(grid, corredor, col_u, fila_u, ...)` | Malla centrada en el usuario para el panel de reorientación. Acepta `waypoint_destino` (punto azul), `waypoints_camino` (línea discontinua azul hasta el checkpoint) y `bearing_grados` (flecha roja en el ángulo exacto, no a una cardinal) |
| `_prerenderizar_frames_simulacion(path_mapa, path_ruta, n_celdas)` | Pre-renderiza las 42 figuras matplotlib de la simulación a PNG (bytes), cacheado con `@st.cache_data`. Evita el parpadeo gris al avanzar entre celdas |
| `_estado_sistema()` | Cacheada con `ttl=15`. Pings a n8n, Neo4j, LM Studio + recuentos de descripciones/embeddings. Alimenta la sección "Estado del sistema" del sidebar |
| `_df_entorno(entorno)` | DataFrame con hitos detectados por sector, columnas Barrido (B1/B2/B3) y Prioridad (P1/P2/P3) |
| `_resaltar_prioridad(texto, hitos)` | Envuelve nombres de hitos en `<span>`: P1=MAYÚSCULAS+azul, P2=Title Case+rojo, P3=Title Case+verde |
| `_render_chat(msgs)` | Burbujas de chat: sistema (izquierda, fondo azul), usuario (derecha, fondo verde) |
| `_render_instruccion_cards(inst, hitos)` | Tres tarjetas ➊➋➌ con resaltado de prioridad (fondos coloreados por prioridad) |
| `_sim_fragment(path_mapa, path_ruta, instrucciones, tramos)` | Fragmento de simulación animada (`@st.fragment`); 5 fases: IDLE→INSTRUCCIÓN→CAMINANDO→CHECKPOINT→COMPLETADO. Usa frames pre-renderizados (`st.image(bytes)`) en lugar de `st.pyplot` para evitar parpadeo |

**Simulación animada (`@st.fragment`):**

La simulación usa `@st.fragment` + `st.rerun(scope="fragment")` para animar sin recargar la página completa. Adicionalmente, los 42 frames matplotlib se **pre-renderizan a PNG (bytes)** al abrir la pestaña (`_prerenderizar_frames_simulacion`, cacheado con `@st.cache_data`), y la simulación los pinta con `st.image(_frames_sim[idx])` en lugar de `st.pyplot()`. Esto evita que matplotlib re-recorra las 14.708 celdas del grid en cada paso y elimina por completo el parpadeo gris que percibía el usuario. Coste: ~8-15 s la primera vez por sesión, después cada paso es un swap de `<img src>`.

Las 5 fases comparten un layout 2 columnas:

```
│ Mapa/zoom (izquierda, más ancho) │ Chat + instrucciones + botones (derecha) │
```

Estado almacenado en `st.session_state`: `sim_fase`, `sim_celda`, `sim_animando`, `sim_mensajes`. Delays por paso: Lenta 1,2 s · Normal 0,65 s · Rápida 0,3 s (ajustados en Fase 10 para compensar que el swap de imagen es instantáneo y el ritmo previo se sentía atropellado).

**Máquina de estados del tab Navegación (estado final tras Fase 11 + retoques de mayo 2026):**

```
                    ┌─────────────────┐
                    │      idle       │ ← pantalla inicial, ping n8n
                    └────────┬────────┘
                             │ "Comenzar a navegar"  (cronómetro: t0 = perf_counter)
                             ▼
                    ┌─────────────────┐
        ┌──────────►│   navegando     │ ← instrucción activa (tarjetas ➊➋➌)
        │           └──┬────────┬─────┘
        │              │        │
        │  foto FUERA  │        │  ✅ He llegado al checkpoint
        │  de ruta     │        │     (checkpoint_superado)
        │              │        │
        │  Caso 4      │        ├──► tramo+1 (mismo estado, tarjetas renovadas)
        │              │        │
        │              │        └──► completado (si tramo == último)
        │              │
        │              │  foto EN RUTA:
        │              ├──► Caso 2: mensaje verde inline, no cambia de pantalla
        │              │
        │              └──► Caso 3: salto de checkpoints (avanza tramo + msg verde)
        │
        │  Caso 4 (zona sin celdas de ruta)
        ▼
   ┌───────────────────────┐
   │     reorientando      │ ← pantalla dedicada
   │  · cabecera roja      │
   │  · panel + malla      │
   │  · "He llegado"       │ ──► detecta tramo del waypoint:
   │  · "Cancelar"         │      · si > tramo_actual: checkpoint_superado
   │  · evaluación ✅/❌    │      · si ≤ tramo_actual: re-emite tarjetas del actual
   └───────────────────────┘
```

**Los 4 casos de uso del Cap 7 al subir una foto:**

| Caso | Cuándo | Pantalla resultante | Acción del sistema |
|------|--------|--------------------|-------------------|
| **1** | El usuario sigue las tarjetas y los botones de checkpoint, sin subir foto | `navegando` → `navegando` (tramo+1) | `N8N.checkpoint_superado(tramo+1)`, `replace_tipo="instruccion"` |
| **2** | Foto cae en zona con `es_ruta=1` y `tramo_max_zona == tramo_actual` | `navegando` (no cambia) | Mensaje verde inline *"Estás actualmente en la ruta, sigue en esta dirección"* bajo las tarjetas |
| **3** | Foto cae en zona con `es_ruta=1` y `tramo_max_zona > tramo_actual` | `navegando` (tarjetas renovadas) | `N8N.checkpoint_superado(tramo_max_zona)`, CPs intermedios marcados como superados, mensaje *"🟢 Saltaste N checkpoint(s). Ahora estás en el tramo X de 9"* |
| **4** | Foto cae en zona sin `es_ruta` | `navegando` → `reorientando` | `recovery_sweep(zona_id)` → mensaje rojo + panel de reorientación con malla, bearing, fotos N/E/S/W del origen y galería del destino |

La detección del Caso 3 usa el dict `_celda_a_tramo: dict[celda_id, int]` precomputado al cargar el visor (recorre `tramos` y marca cada celda del camino con su tramo 1..9). Para cada celda de la zona localizada se mira su tramo y se toma el **máximo**; si supera al activo, se dispara `checkpoint_superado`.

**Orden de bloques dentro del estado `navegando`** (estado final tras los retoques de Cap 7):
1. **Barra de progreso** `Tramo X de N · CPi → CPj`.
2. **Tarjetas ➊➋➌** del tramo activo (leyenda P1/P2/P3 + *Desde donde estás verás* / *Mientras avanzas* / *Al llegar tendrás*).
3. **Mensajes localizado/verde** (Casos 2 y 3 cuando se sube foto y la zona es de ruta).
4. **Botones de avance**: *✅ He llegado al checkpoint* + *↩ Reiniciar navegación*.
5. **¿Te has perdido?** + `st.file_uploader` para subir foto.
6. **Evaluación humana (Cap 7)** al final: *✅ Respuesta correcta* / *❌ Respuesta incorrecta*.

Subir una foto en (5) que cae en zona de ruta añade un mensaje en (3) **sin cambiar de pantalla**. Si cae fuera de ruta, el visor cambia a `reorientando` y se limpian las tarjetas (no aportan información mientras el usuario está perdido).

**Orden de bloques dentro del estado `reorientando`:**
1. **Cabecera roja** *"🧭 Modo reorientación — sigue la flecha de la malla hasta el punto azul"*.
2. **Panel `_panel_reorientacion()`** (ver detalle abajo).
3. **Botones**: *✅ He llegado al punto* (avanza el tramo si corresponde) + *↩ Cancelar reorientación* (vuelve a navegando sin marcar `en_ruta`).
4. **Evaluación humana (Cap 7)** con claves `btn_eval_ok_reor` / `btn_eval_mal_reor`.

**Sistema de carga (file uploader + spinners):**

| Acción del usuario | Indicador de carga | Llamadas en serie |
|---|---|---|
| Pulsar *"🚶 Comenzar a navegar"* | `st.spinner("Preparando la ruta…")` | `N8N.iniciar_navegacion(sesion_id)` |
| Pulsar *"✅ He llegado al checkpoint"* | `st.spinner("Cargando siguiente tramo…")` | `N8N.checkpoint_superado(tramo+1)` |
| Subir foto en `navegando` | `st.spinner("Localizando por foto…")` → `st.spinner("Calculando camino de regreso…")` (solo si fuera de ruta) o `st.spinner("Actualizando guía al tramo X…")` (solo si Caso 3) | DINOv2 + 3 rondas Qwen/Groq → `loc.recovery_sweep()` ó `N8N.checkpoint_superado()` |
| Pulsar *"🧭 Reoriéntame"* en el panel | Spinner inline `"Calculando la ruta para reorientarte…"` en la columna contigua al botón | Activa `show_arrow=True` (la flecha y la galería ya estaban precomputadas) |
| Pulsar *"✅ He llegado al punto"* en reorientación | `st.spinner("Cargando guía desde el tramo X…")` (solo si tramo_destino > tramo_actual) | `N8N.checkpoint_superado(tramo_destino)` |

La detección de "foto nueva" se hace comparando `f"{foto.name}_{foto.size}"` con `st.session_state["_ultima_foto_nav"]` para evitar procesar la misma foto dos veces en la misma sesión.

**Validación humana del Cap 7** (sistema de logs estructurado):

Cada respuesta del sistema arranca un cronómetro con `_set_resp_ms(t0 = time.perf_counter())` al inicio del bloque y lo cierra al terminar. El valor en milisegundos queda en `st.session_state.nav_last_response_ms`. Los botones ✅/❌ persistentes en `navegando`, `reorientando` y `completado` invocan `_log_validacion(resultado)` que escribe dos rastros:

- **`nav_elite.log`** — línea `>>> EVAL CORRECTA caso=4 tramo=3 t_ms=9437` intercalada con los `SEND`/`RESP` de `cliente_n8n` para reconstrucción forense de sesión.
- **`logs/validacion_cap7.csv`** — fila estructurada con cabecera `timestamp_utc;caso;tramo;tiempo_respuesta_ms;veredicto`. La cabecera se escribe solo si el fichero no existe.

El **caso activo** (1-4) se selecciona en un `st.expander("🧪 Caso de prueba activo …")` al principio del tab Navegación con un `st.radio` horizontal. El valor se guarda en `st.session_state.nav_caso_validacion` y viaja con cada validación. `scripts/resumen_validacion.py` lee el CSV y genera un resumen agregado por caso (`docs/resumen_cap7.md` con `--md`).

**Helper `_msg(rol, texto, tipo, replace_tipo, foto, fotos_360, dir_ruta, extra)`:**  
Centraliza la escritura de mensajes en `st.session_state.nav_mensajes`. `replace_tipo` filtra mensajes anteriores del mismo tipo antes de añadir el nuevo, evitando que las instrucciones se acumulen al avanzar de tramo. `fotos_360` adjunta un dict `{N/E/S/W → filename}` para mostrar el grid panorámico; `dir_ruta` indica cuál dirección marcar como "HACIA LA RUTA". El parámetro `extra: dict` propaga al entry cualquier campo del `recovery_sweep` (`zona_id`, `celdas_zona`, `celda_centroide`, `bearing_grados`, `dirs_para_mirar`, `celda_ruta_col`, `celda_ruta_fila`, `waypoints_siguientes`, `fotos_destino`, `descripcion_origen`, `descripcion_destino`, `dist_ruta_m`) o de la respuesta n8n (`parte1`, `parte2`, `parte3`, `hitos`) que el panel de reorientación y las tarjetas leen después.

**Helper `_procesar_foto_localizacion(foto_file)`:**  
Orquesta el flujo completo de localización con cronómetro envolvente:
1. Abre la foto con PIL.
2. `_get_localizador()` (caché `@st.cache_resource`) → `LocalizadorVisual`.
3. `loc.localizar(img)` → `zona_id`, `celdas`, `celda_centroide`, `similitud_clip`, `es_ruta_zona`, `n_celdas_ruta`.
4. **Si `es_ruta_zona == 1`**: calcula `tramo_max_zona = max(_celda_a_tramo[c] for c in celdas)`.
   - Si > tramo activo → **Caso 3** (n8n + tarjetas renovadas).
   - Si ≤ tramo activo → **Caso 2** (mensaje verde inline).
   - En ambos: `nav_estado = "navegando"` (no cambia de pantalla).
5. **Si `es_ruta_zona == 0`** → **Caso 4**: `loc.recovery_sweep(zona_id)` + `N8N.input_usuario()` notificando a n8n + mensaje rojo con todos los campos del sweep en `extra` + se limpian las tarjetas anteriores + `nav_estado = "reorientando"`.
6. `_set_resp_ms(t0)` se llama en TODOS los caminos (incluido el `return` anticipado por error de modelo), para que `nav_last_response_ms` quede siempre poblado.

**Panel de reorientación (`_panel_reorientacion`, decorado `@st.fragment`):**  
Layout actual del panel (solo se invoca en estado `reorientando`):

- **Cabecera con metadatos** de la zona (`zona_id`, nº de celdas) y la celda centroide (`col`, `fila`), sobre fondo oscuro `#1e293b`.
- **Columna izquierda** (`_pc`, ratio 3:2). Dentro, una sub-columna `[5, 1]` que estrecha el contenido al 83 % de la columna para **alinear el ancho del banner con el ancho de la malla**:
  - 🧭 **Banner naranja** *"Dirección a seguir"*: *"Camina ~Xm hacia el norte"* o *"Camina ~Xm entre el norte y el este (bearing 47°). Ve por en medio de las dos vistas inferiores"*.
  - 👀 **Banner azul claro** *"Tu entorno ahora"*: descripción cacheada del LLM sobre el entorno del usuario en las cardinales relevantes.
  - **Malla matplotlib 5,5 × 5,5 in** con `_pintar_mapa_reorientacion()`: aro azul sobre el centroide, celdas de la zona en azul claro, corredor de ruta, punto azul fuerte sobre el waypoint de retorno, línea discontinua azul hasta el siguiente checkpoint (estrella azul "CP"), flecha roja en el bearing exacto si `show_arrow=True`. Renderizada con `st.pyplot(_fig_r, use_container_width=False)` para que el zoom del navegador escale la imagen como un PNG estático, sin re-render del plot.
- **Columna derecha** (`_pd`):
  - **Selector N/E/S/W siempre visible** (sub-fragment `_selector_direccion`): cada botón es un toggle — pulsar la cardinal activa la oculta (`nav_reor_dir → None`), pulsar otra la cambia. Al seleccionar una cardinal se muestra debajo la foto correspondiente del catálogo Street View; si esa cardinal pertenece a `dirs_para_mirar`, el caption añade *"← HACIA LA RUTA"*.
  - **Tras pulsar *"🧭 Reoriéntame"***: aparece *"Mira entre estas dos vistas — la ruta está en medio"* con las 1-2 fotos relevantes + mensaje verde *"Dirígete entre el norte y el este para volver a la ruta"*. Si hay galería del destino, se carga dentro de un `st.expander("📷 Imágenes: lo que verás al llegar", expanded=False)` colapsado por defecto para no saturar el panel.
  - **Botón *"🧭 Reoriéntame"*** (oculto tras pulsarlo): vive en una sub-columna `[1, 1]` con el spinner *"Calculando la ruta para reorientarte…"* en la columna contigua. `st.rerun(scope="fragment")` actualiza solo el panel.

**Bug del tramo al "He llegado al punto" (corregido en Sub-fase N, mayo 2026):**  
El botón *"✅ He llegado al punto"* del estado `reorientando` antes restauraba las tarjetas del **tramo en el que el usuario se había perdido** (el anterior), no las del tramo del waypoint de retorno. Ahora:

1. Recupera `wp_col`, `wp_fila` del último mensaje `fuera_ruta`.
2. Construye `wp_celda_id = f"C_{wp_col:04d}_{wp_fila:04d}"` y consulta `_celda_a_tramo[wp_celda_id]` → `tramo_destino`.
3. Si `tramo_destino > tramo_actual` → `N8N.checkpoint_superado(tramo_destino)`, marca los CPs intermedios como superados en la sesión, actualiza `nav_tramo`/`nav_inst`/`nav_ctx` y emite mensaje *"✅ Reorientación completada. Estás de vuelta en la ruta. Ahora continúas en el tramo X de 9"*.
4. Si `tramo_destino ≤ tramo_actual` → se re-emiten las tarjetas del tramo activo intactas.

En ambos casos se limpian los mensajes `fuera_ruta` del chat y se devuelve al estado `navegando`.

---

### 4.9 `scripts/descargar_streetview.py`

**Función:** Script de preparación (offline) que construye el catálogo `fotos_streetview/` consultando la **Google Street View Static API** y agrupando los panos por `pano_id`. Sustituye al antiguo `mapeo_fotos.py` (que vinculaba celdas con fotos del compañero de TFG, ver §4.12) tras detectar un desalineamiento sistemático ~10 celdas con el grid del campus.

**Dos fases:**

1. **Sondeo (gratuito).** Para cada una de las 1.835 celdas con `transitable=1`, llamada a `streetview/metadata?location=lat,lon`. Devuelve `pano_id` o `ZERO_RESULTS`. Las celdas con el mismo `pano_id` se agrupan en una **zona única** identificada como `Z_NNNN`. Resultado: 80 zonas que cubren las 1.835 celdas (resolución espacial real ~21 m por zona).
2. **Descarga.** Para cada `pano_id` único, descarga las 4 cardinales `streetview?pano=<id>&heading=<0|90|180|270>`. Total: 80 × 4 = 320 imágenes JPG.

**Sistema de referencia:** Street View devuelve coordenadas en WGS84. La conversión al grid EPSG:32628 se hace al cargar `index.json` en `localizador.py`. Ya no hay mezcla de CRS heredada del antiguo catálogo (TFG_MAPAv2 usaba EPSG:3857).

**`index.json` resultante:** array de 80 entradas, una por zona, con la estructura:

```json
{
  "zona_id": "Z_0042",
  "pano_id": "CAESQEZ...",
  "pano_lat": 28.07124,
  "pano_lon": -15.45312,
  "celdas": ["col113_fila48", "col114_fila48", "col113_fila49", ...],
  "n_celdas": 22,
  "n_celdas_ruta": 8,
  "celda_centroide": "col113_fila48",
  "es_ruta": 1,
  "fotos": {
    "N": "Z_0042_N.jpg",
    "E": "Z_0042_E.jpg",
    "S": "Z_0042_S.jpg",
    "W": "Z_0042_W.jpg"
  }
}
```

`celda_centroide` es la celda de la zona más próxima al pano (sirve de "pose" para los cálculos de bearing). `es_ruta=1` cuando al menos una de las celdas de la zona tiene `es_ruta=1` en `Mapa.geojson`.

**Resultados de la ejecución:**

| Métrica | Valor |
|---------|-------|
| Celdas transitables sondeadas | 1.835 |
| Zonas únicas (pano_id distintos) | 80 |
| Imágenes descargadas (80 × 4) | 320, 0 errores |
| Cobertura de las 300 celdas de ruta | 100 % |
| Tamaño medio de zona | ~22 celdas |
| Distancia mediana al waypoint más cercano (zonas fuera de ruta) | 38 m |
| Coste real | Cubierto por el crédito gratuito de Google Maps Platform |

---

### 4.10 `scripts/generar_embeddings_streetview.py`

**Función:** Procesa las 320 fotos de `fotos_streetview/` (80 zonas × N/E/S/W) con DINOv2 ViT-L/14 y guarda los vectores en `fotos_streetview/embeddings.npz`. Sustituye al antiguo `generar_embeddings.py` que trabajaba sobre el catálogo desalineado `fotos_mapa/`.

**¿Por qué DINOv2 ViT-L/14 específicamente?**
- `ViT-L` (Large): 307M parámetros — mayor capacidad que ViT-B pero ejecutable en CPU
- `/14`: patch size de 14 píxeles — mayor resolución de atención que /16 o /32
- Auto-supervisado (DINO v2): aprende características visuales puras sin texto ancla, ideal para VPR
- Dimensión de salida: 1024 (CLS token `x_norm_clstoken`) — más discriminativo que CLIP 768-dim

**Proceso de embedding y normalización:**

```python
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", verbose=False)

# Procesamiento en batches de 8 (CPU, sin saturar RAM)
for batch in batches:
    tensor = torch.stack([_DINO_TRANSFORM(img) for img in batch]).to(device)
    with torch.no_grad():
        feats = model.forward_features(tensor)["x_norm_clstoken"]  # (B, 1024)
        feats = feats / feats.norm(dim=-1, keepdim=True)            # normalización L2
    embeddings.append(feats.cpu().numpy())
```

**Por qué la normalización L2 es imprescindible:**  
La similitud coseno entre dos vectores `a` y `b` es `cos(θ) = a·b / (|a|·|b|)`. Si ambos vectores están normalizados (`|a|=|b|=1`), entonces `cos(θ) = a·b` — el simple producto escalar. Esto permite calcular las similitudes de la foto del usuario contra las 320 fotos indexadas con una sola operación matricial:

```python
sims = emb_index @ emb_usuario   # shape: (320,)  — una similitud por foto
```

Sin normalización, se necesitaría dividir por las normas en cada comparación, añadiendo operaciones innecesarias.

**Fichero `fotos_streetview/embeddings.npz`:**

| Array | Shape | Dtype | Descripción |
|-------|-------|-------|-------------|
| `embeddings` | (320, 1024) | float32 | Vectores DINOv2 normalizados |
| `zona_ids` | (320,) | str | ID de zona (`Z_NNNN`) — clave principal del catálogo |
| `orientaciones` | (320,) | str | Dirección: N/E/S/W |
| `pano_lats` / `pano_lons` | (320,) | float64 | Coordenadas del pano Street View (WGS84) |
| `es_ruta_zona` | (320,) | int8 | 1 si alguna celda de la zona tiene `es_ruta=1`, 0 si no |
| `n_celdas` / `n_celdas_ruta` | (320,) | int | Número de celdas que comparten el pano / cuántas son de ruta |
| `celda_centroide` | (320,) | str | `celda_id` representativo de la zona |

---

### 4.11 `localizador.py`

**Función:** Módulo central de localización visual zona-céntrica. Contiene la clase `LocalizadorVisual` con dos métodos públicos: `localizar()` para identificar la **zona** en la que está el usuario y `recovery_sweep()` para calcular cómo volver a la ruta.

**Catálogo zona-céntrico (Fase 11):**  
El catálogo del sistema vive en `fotos_streetview/` con 80 zonas únicas (panos de Google Street View) que cubren las 1.835 celdas transitables. Cada zona agrupa ~22 celdas que comparten el mismo panorama original. El localizador devuelve `zona_id` en lugar de `celda_id`: reconoce honestamente la resolución espacial real (~21 m) en lugar de fingir precisión de 2 m.

**Arquitectura híbrida LM Studio + Groq con rotación de 3 keys (Fase 11):**  
El flujo LLM se divide en dos rutas según el tipo de payload:

- **`_chat_visual(content)`**: multimodal (incluye imágenes). **LM Studio (Qwen 2.5-VL local)** primario por calidad. Groq fallback. Se usa para describir la foto del USUARIO — la única llamada multimodal real, ya que las descripciones del catálogo están pre-generadas.
- **`_chat_texto(content)`**: solo texto. **Groq (Llama 4 Scout) primario** por velocidad (~1 s vs ~30 s en LM Studio). Las **3 rondas de matching texto-texto** van por aquí. Si una key Groq devuelve 429/rate-limit, `_call_groq` rota automáticamente a la siguiente (3 keys disponibles en `groq_keys.json`). La que funciona se queda como "activa" para reducir rotaciones innecesarias.

Las descripciones de origen y destino del `recovery_sweep` ya **no se generan al vuelo**: se leen del caché `fotos_streetview/descripciones.json` por `{zona_id}_{orient}` (latencia 0 ms). Solo se cae al LLM si la zona no está cacheada.

Cada descripción que Qwen genera para la foto del usuario se persiste en `logs/desc_usuario.jsonl` con timestamp y top-1 DINOv2 (auditoría).

**Inicialización y caché:**  
La clase carga DINOv2 ViT-L/14, `embeddings.npz` (320 vectores), `descripciones.json` (320 entradas con clave `{zona_id}_{orient}`), `index.json` (mapeos `zonas_by_id` + `celda_a_zona`) y `Ruta.geojson` en `self._ruta_meta` (dict `celda_id → {col, fila, numero_ruta, es_checkpoint}`) además del set `self._waypoint_ids` con los 40 waypoints clave. En Streamlit se instancia con `@st.cache_resource`, garantizando que el modelo (~1.1 GB en RAM) se carga una sola vez.

**Método `localizar(imagen, top_k=15)`:**

```
Entrada: PIL.Image (foto del usuario)

1. DINOv2.forward_features(img)["x_norm_clstoken"] → embedding (1024-dim, L2)
2. sims = self._emb @ emb_usuario  → vector (6023,) de similitudes coseno
3. top_15 = argsort(sims, descending)[:15]  → 15 candidatos iniciales
4. Si backend LLM disponible + descripciones cargadas:
     · _chat: describe foto usuario → texto (1 llamada, 220 tokens)
     · Ronda 1 (texto): comparar desc. usuario vs. 15 refs → top-5
     · Ronda 2 (texto): análisis detallado → top-3
     · Ronda 3 (texto): checklist 5 criterios → 1 ganador (o 0 = ninguno)
5. Fallback: comparación imagen-a-imagen vía _chat (multimodal)
6. Devolver: {ok, celda_id, lat, lon, orient, similitud_clip, confirmado_groq, desc_usuario, candidatos}
```

**Método `recovery_sweep(celda_id, idx_json)` (ampliado en Fase 10):**

```
Entrada: celda_id localizada (fuera de ruta) + datos de index.json

1. Obtener (lat0, lon0) de la celda localizada desde index.json
2. Filtrar a los 40 waypoints con numero_ruta != null
3. haversine_vec(lat0, lon0, lats_wp, lons_wp) → distancias
4. np.argmin(distancias) → waypoint más cercano + dist_m
5. bearing = _bearing(lat0, lon0, lat_wp, lon_wp)  [0°=norte, 90°=este]
6. dirs_para_mirar = _bearing_to_dirs(bearing):
     · 1 cardinal si el bearing está a <=35° de una pura (N/E/S/W)
     · 2 cardinales si queda en la franja diagonal (35°–55° de cualquier
       cardinal, ≤10° del 45°/135°/225°/315° exacto), p. ej. ["N","E"] a 45°
7. Cargar fotos N/E/S/W de la celda del USUARIO (origen)
8. _describir_360(imgs_origen, dirs_mirar, contexto="origen")
     → "Hacia el norte: ... · Hacia el este: ..." (1-2 frases por cardinal)
9. Localizar el waypoint en _ruta_meta → col, fila, numero_ruta, es_checkpoint
10. Iterar waypoints siguientes (numero_ruta > N_actual) hasta encontrar
    uno con es_checkpoint → lista [(col, fila, numero_ruta, es_cp), ...]
11. Cargar fotos N/E/S/W del waypoint DESTINO
12. _describir_360(imgs_destino, dirs_mirar, contexto="destino")
     → "Al llegar verás hacia el norte: ..." (1-2 frases)
13. Devolver: {ok, dir_ruta, fotos_360, dist_ruta_m, descripcion,
              celda_ruta_id, bearing_grados, dirs_para_mirar,
              celda_ruta_col, celda_ruta_fila, waypoints_siguientes,
              fotos_destino, descripcion_destino}
```

**¿Por qué filtrar a los 40 waypoints con `numero_ruta`?**  
La ruta tiene 300 celdas `es_ruta=1` pero solo 40 tienen `numero_ruta` asignado en `Ruta.geojson`: son los puntos clave (giros, rotondas, cambios de dirección). Orientar hacia uno de estos 40 waypoints da una referencia significativa. Usar las 300 celdas introducía un sesgo sistemático: muchas están agrupadas geográficamente y el `argmin` de haversine tendía a apuntar siempre hacia el extremo con mayor densidad.

**Cálculo de bearing esférico:**

```python
def _bearing(lat1, lon1, lat2, lon2):
    dlon = math.radians(lon2 - lon1)
    r1, r2 = math.radians(lat1), math.radians(lat2)
    x = math.sin(dlon) * math.cos(r2)
    y = math.cos(r1)*math.sin(r2) - math.sin(r1)*math.cos(r2)*math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360  # [0, 360)
```

**Mapeo bearing → cardinal/es:**

Hay dos helpers, con propósitos distintos. `_bearing_to_cardinal` (legacy, compat) devuelve una sola cardinal:
- 315°–360° y 0°–45° → **N** · 45°–135° → **E** · 135°–225° → **S** · 225°–315° → **W**

`_bearing_to_dirs` (Fase 10, **umbral subido a 35° en mayo 2026**) devuelve 1 o 2 cardinales según el bearing. La franja N/E/S/W cubre ±35° alrededor de cada cardinal pura: si el bearing está a ≤35° de una pura devuelve solo esa, p. ej. `["E"]` para bearing 80°. Solo cuando el bearing queda cerca de una diagonal exacta (entre 35° y 55° de cualquier cardinal, es decir a ≤10° del 45°/135°/225°/315°) devuelve las dos cardinales adyacentes, p. ej. `["N", "E"]` para bearing 45°. El visor usa esto para indicar *"ve entre la foto Norte y la foto Este"* cuando la ruta no está en una cardinal pura. Subir el umbral a 35° reduce drásticamente los falsos diagonales que aparecían cuando el bearing era prácticamente cardinal pero quedaba justo fuera del antiguo ±22,5°.

---

### 4.12 `TFG_MAPAv2/`

Carpeta del sistema de localización visual del compañero de TFG. Nav Elite reutiliza únicamente las fotos físicas; no usa el resto de la pipeline del compañero.

| Archivo/Carpeta | Descripción |
|----------------|-------------|
| `fotos_campus/` | 797 fotos `.jpg` del campus en orientaciones N/E/S/W |
| `bd2_fotos.db` | SQLite: schema `fotos(id, celda_id, orientacion, ruta_foto, fuente, descripcion)` |
| `CuadriculaTrue.geojson` | 93.227 polígonos del campus en EPSG:3857 con `celda_id` |

**Nomenclatura de fotos:** `celda_{id}_{orient}_001.jpg`  
Ejemplo: `celda_AH624_N_001.jpg` → celda AH624, orientación norte, toma 1.

**Schema de `bd2_fotos.db`:** contiene `celda_id` y `orientacion` pero **no coordenadas geográficas**. Las coordenadas de cada celda se obtienen de `CuadriculaTrue.geojson` cruzando por `celda_id`.

**Sistema TFG vs. Nav Elite:**

| Aspecto | TFG_MAPAv2 | Nav Elite |
|---------|-----------|-----------|
| Modelo de embeddings | DINOv2 ViT-G/14 (1536-dim) | DINOv2 ViT-L/14 (1024-dim) |
| Base vectorial | ChromaDB | numpy (.npz) |
| Confirmación | LLaVA (local) | Groq Vision (API) |
| Segmentación | YOLO + SegFormer | No aplica |
| Requiere GPU | Sí | No |
| Fotos fuente | Mismas (compartidas) | Mismas (compartidas) |

---

### 4.13 `fotos_streetview/`

Catálogo visual zona-céntrico generado por los scripts `descargar_streetview.py`, `generar_descripciones_streetview.py` y `generar_embeddings_streetview.py`. No se incluye en el repositorio (≈25 MB). Sustituye al antiguo `fotos_mapa/` (heredado de TFG_MAPAv2) que estaba desalineado ~10 celdas respecto al grid.

| Archivo | Tamaño aprox. | Descripción |
|---------|---------------|-------------|
| `*.jpg` (320 archivos) | ≈22 MB | Fotos Street View `{zona_id}_{orient}.jpg` (Z_NNNN_N/E/S/W) |
| `index.json` | ~250 KB | Array de 80 zonas con `pano_id`, `pano_lat/lon`, `celdas` (lista), `n_celdas_ruta`, `celda_centroide`, `fotos` |
| `embeddings.npz` | ~1.2 MB | DINOv2 (320 × 1024) + arrays `zona_ids`, `orientaciones`, `pano_lats`, `pano_lons`, `es_ruta_zona`, `n_celdas`, `celda_centroide` |
| `descripciones.json` | ~150 KB | 320 descripciones semánticas Qwen 2.5-VL, clave `{zona_id}_{orient}` |

**Cobertura**: las 80 zonas cubren el 100 % de las celdas transitables. **28 zonas tocan la ruta** (alimentan los Casos 2 y 3 del Cap 7: usuario en ruta sobre el tramo activo o sobre un tramo posterior) y **52 zonas son exclusivamente fuera de ruta** (alimentan el Caso 4: reorientación). Tamaño medio de zona: ~22 celdas. Distancia mediana al waypoint más cercano desde zonas fuera de ruta: 38 m. Detalle cuantitativo en `docs/cobertura_streetview.md`.

---

### 4.14 Archivos de configuración y persistencia

| Archivo/Carpeta | Ubicación | Descripción |
|----------------|-----------|-------------|
| `groq_keys.json` | raíz | Claves API de Groq con índice de rotación (3 keys para rotación automática en 429) |
| `streetview_key.txt` | raíz | API key de Google Maps Platform (Street View Static + Metadata) |
| `docker-compose.yml` | raíz | Configuración del contenedor n8n |
| `infra/Nav Elite - Sistema de Navegacion.json` | `infra/` | Workflow n8n (archivo definitivo) |
| `infra/n8n_workflow.json` | `infra/` | Copia de respaldo del workflow n8n |
| `infra/neo4j_datos.txt` | `infra/` | Notas y comandos Cypher de referencia para el grafo |
| `logs/nav_elite.log` | `logs/` | Log de depuración generado por `cliente_n8n.py` (con marcadores `>>> SEND`/`<<< RESP`/`>>> EVAL`) |
| `logs/validacion_cap7.csv` | `logs/` | CSV estructurado del Cap 7: `timestamp_utc;caso;tramo;tiempo_respuesta_ms;veredicto` |
| `logs/desc_usuario.jsonl` | `logs/` | Auditoría de las descripciones que Qwen genera de la foto del usuario |
| `docs/DESARROLLO.md` | `docs/` | Historial de desarrollo y toma de decisiones |
| `docs/REGLAS_DISENO.md` | `docs/` | Parámetros de diseño inmutables del sistema |
| `docs/pruebas_cap7.md` | `docs/` | Plantilla de registro de pruebas del Cap 7 por caso |
| `docs/resumen_cap7.md` | `docs/` | Síntesis agregada generada por `scripts/resumen_validacion.py --md` |
| `Mapa.geojson.bak_obstaculos` | raíz | Backup automático antes de `scripts/marcar_obstaculos.py` |
| `sesiones/` | raíz | Directorio auto-creado con ficheros `{id}.json` de cada sesión |

> **Nota sobre logs:** `cliente_n8n.py` escribe `nav_elite.log` en su propio directorio (`Path(__file__).parent`). Dado que el módulo reside en raíz, los logs nuevos se crean en raíz; mover manualmente a `logs/` solo limpia ejecuciones anteriores.

---

## 5. Flujo completo de una sesión de navegación

```
┌─────────────────────────────────────────────────────────────────────┐
│  [Usuario abre http://localhost:8501]                               │
│   Sidebar: estado del sistema (n8n, Neo4j, LM Studio, índices)      │
│                                                                     │
│   ──────────────────────────────────────────────────────────────    │
│   Selector de Caso de prueba activo (1-4) — expander al inicio      │
│   ──────────────────────────────────────────────────────────────    │
│                              │                                      │
│             ┌────────────────▼──────────────────┐                  │
│             │            Estado: idle            │                  │
│             │  · ping a n8n                      │                  │
│             │  · bienvenida + botón "Comenzar"   │                  │
│             └────────────────┬──────────────────┘                  │
│                              │ "🚶 Comenzar a navegar"              │
│                              │   _set_resp_ms(t0)                   │
│                              ▼                                      │
│           SesionNavegacion.nueva() → sesiones/{id}.json             │
│           N8N.iniciar_navegacion(sesion_id)                         │
│           → POST /webhook/nav-elite {event_type:"iniciar_nav..."}   │
│           → n8n → Neo4j: MATCH (t:Tramo {indice:1})...              │
│           → {ok, accion:"instruccion", parte1, parte2, parte3}      │
│                              │                                      │
│             ┌────────────────▼──────────────────┐                  │
│             │          Estado: navegando         │                  │
│             │  1. barra de progreso              │                  │
│             │  2. tarjetas ➊➋➌ + leyenda P1/P2/P3│                  │
│             │  3. (mensajes verdes opcionales)   │                  │
│             │  4. botones avance / reinicio      │                  │
│             │  5. uploader "¿Te has perdido?"    │                  │
│             │  6. evaluación humana ✅/❌         │                  │
│             └─┬──────────────┬──────────────┬────┘                  │
│       Caso 1 │       Casos  │       Caso 4 │                       │
│       (CP)   │       2 y 3  │     (foto)   │                       │
│              │       (foto) │              │                       │
│              ▼              ▼              ▼                       │
│   ┌──────────────┐ ┌──────────────┐ ┌──────────────────────────┐   │
│   │ checkpoint   │ │ _procesar_   │ │ _procesar_foto_          │   │
│   │ _superado    │ │ foto_loc()   │ │ localizacion()           │   │
│   │ (tramo+1)    │ │ DINOv2+Qwen+ │ │ DINOv2+Qwen+Groq         │   │
│   │              │ │ Groq         │ │ → zona sin es_ruta       │   │
│   │              │ │ es_ruta_zona │ │ recovery_sweep(zona_id)  │   │
│   │              │ │ ==1          │ │ → bearing, fotos N/E/S/W │   │
│   │              │ │              │ │ → desc origen + destino  │   │
│   └───────┬──────┘ └──────┬───────┘ └────────────┬─────────────┘   │
│           │               │                       │                 │
│           │     ┌─────────┴────────┐              │                 │
│           │     │ tramo_max_zona   │              │                 │
│           │     │ > tramo_actual?  │              │                 │
│           │     └─┬──────────────┬─┘              │                 │
│           │      NO             SÍ                │                 │
│           │       │   N8N.checkpoint_superado     │                 │
│           │       │      (tramo_max_zona)         │                 │
│           │       ▼              │                ▼                 │
│           │  mensaje verde   tarjetas       Estado: reorientando    │
│           │  inline +        renovadas + msg cabecera roja          │
│           │  tarjetas        "🟢 Saltaste N CPs" panel + malla       │
│           │  intactas        │                  "He llegado"        │
│           │       │              │              "Cancelar"          │
│           ▼       ▼              ▼              evaluación ✅/❌      │
│       tramo+1 (mismo estado: navegando)            │                 │
│            │                                       │                 │
│            │ (si tramo == último)                  │ "He llegado":   │
│            ▼                                       │  · busca tramo  │
│   ┌─────────────────────┐                          │    del waypoint │
│   │ Estado: completado  │                          │  · si > actual: │
│   │  · st.balloons()    │                          │    n8n.cp_sup() │
│   │  · evaluación ✅/❌  │                          │  · re-emite ➊➋➌ │
│   └─────────────────────┘                          │  · estado:      │
│                                                    │    navegando    │
│                                                    └─────────────────┘
└─────────────────────────────────────────────────────────────────────┘
```

**Casos de uso al subir foto:**

- **Caso 1**: el usuario nunca sube foto. Avanza pulsando *✅ He llegado al checkpoint* hasta el destino.
- **Caso 2**: foto cae en zona de ruta del **mismo tramo** que el activo. Sin cambio de pantalla, mensaje verde inline *"Estás actualmente en la ruta, sigue en esta dirección"* bajo las tarjetas.
- **Caso 3**: foto cae en zona de ruta de **tramo posterior**. `checkpoint_superado(tramo_max_zona)`, CPs intermedios marcados como superados, tarjetas renovadas con mensaje *"🟢 Saltaste N checkpoint(s). Ahora estás en el tramo X de 9"*.
- **Caso 4**: foto cae en zona **sin celdas de ruta**. Cambio de pantalla a `reorientando`, malla + panel + galería del destino. *He llegado al punto* avanza el tramo si el waypoint de retorno pertenece a un tramo posterior.

Cada respuesta del sistema cronometra con `time.perf_counter()` y deja el valor en `nav_last_response_ms`. Los botones ✅/❌ persistentes anexan una línea a `logs/validacion_cap7.csv` con `timestamp_utc;caso;tramo;tiempo_respuesta_ms;veredicto`. El agregado de los 4 casos se genera con `py -X utf8 scripts/resumen_validacion.py --md`.

---

## 6. Subsistema de localización visual

### Por qué localización visual y no por texto

La alternativa original era localización por texto: el usuario describía lo que veía ("tengo un edificio grande a mi derecha y la rotonda delante") y n8n consultaba el grafo Neo4j con las relaciones `:VE` para encontrar el punto que más se ajustara a esa descripción.

El problema es doble: primero, las personas describen mal el espacio —"un edificio a mi derecha" puede ser cualquier edificio del campus. Segundo, el lenguaje natural añade ambigüedad que requiere múltiples turnos de diálogo para resolver.

La localización visual es más directa: una foto contiene toda la información espacial necesaria sin ambigüedad lingüística.

### Flujo técnico de localización

```
[Usuario sube foto JPG/PNG]
           │
           ▼
PIL.Image.open() → RGB
           │
           ▼
DINOv2.forward_features(img)["x_norm_clstoken"] → vector (1024,)
           │
 feats / feats.norm() → vector unitario (L2=1)
           │
           ▼
sims = emb_index (320×1024) @ emb_usuario (1024,) → sims (320,)
           │
           ▼
top_15 = argsort(sims)[::-1][:15]  → 15 candidatos iniciales
           │
           ├── [sin LLM disponible] → devolver candidatos[0]
           │
           └── [con LM Studio (Qwen) y/o Groq]
                │
                _chat_visual: Qwen 2.5-VL describe foto usuario → texto
                              (Groq fallback si LM Studio caído)
                │
                _chat_texto (Groq Llama 4 Scout primario, ~1 s):
                  Ronda 1: desc. usuario vs. 15 refs → top-5
                  Ronda 2: análisis detallado       → top-3
                  Ronda 3: checklist 5 criterios    → 1 ganador
                │
                ▼
           {ok, zona_id, celdas, celda_centroide, similitud_clip,
            es_ruta_zona, n_celdas_ruta, ...}
                │
    ┌───────────┴──────────────────┐
    │ ¿es_ruta_zona == 1?          │
    └───┬───────────────────┬──────┘
       SÍ                  NO
        │                   │
        ▼                   ▼
   tramo_max_zona     recovery_sweep(zona_id, idx_json)
   > tramo_actual?         │
        │              haversine vs. 40 waypoints con numero_ruta
   ┌────┴────┐             │
  NO       SÍ          waypoint más cercano + dist_m
   │        │             │
   │   "Saltaste N    bearing exacto (no redondeado)
   │    CPs" (Caso     │
   │    3) + tarjetas   _bearing_to_dirs:
   │    renovadas       · 1 cardinal si ≤35° de pura
   │                    · 2 si en franja diagonal (±10° de 45°/...)
   │                    │
   │              cargar fotos origen N/E/S/W (cache 'descripciones')
   │              cargar fotos destino N/E/S/W (cache 'descripciones')
   │                    │
   │              {bearing_grados, dirs_para_mirar,
   │               celda_ruta_col/fila, waypoints_siguientes,
   │               fotos_destino, descripcion_origen,
   │               descripcion_destino, dist_ruta_m}
   │                    │
   ▼                    ▼
"Estás actualmente   Estado: reorientando
 en la ruta"         · cabecera roja
 (Caso 2)            · banner naranja "Dirección a seguir"
                     · banner azul "Tu entorno ahora"
                     · malla 5,5×5,5 in (use_container_width=False)
                       con aro azul, zona, ruta, waypoint, línea
                       discontinua, flecha en el bearing exacto
                     · selector N/E/S/W (toggle) en sub-fragment
                     · "🧭 Reoriéntame" → fotos 1-2 + expander destino
                     · "✅ He llegado" → cp_superado si el waypoint
                                          está en un tramo posterior
```

### Modo DINOv2-solo (sin Groq ni LM Studio)

Si **ni `groq_keys.json` ni LM Studio** están disponibles, `LocalizadorVisual` se inicializa con `self._backend_activo = "ninguno"`. En ese caso:

- `localizar()` devuelve directamente el candidato de mayor similitud coseno DINOv2 (sin descripción ni confirmación).
- `recovery_sweep()` devuelve la malla con flecha y la dirección calculada, pero sin descripción del entorno en lenguaje natural (`descripcion = ""`, `descripcion_destino = ""`).

La localización sigue funcionando —aunque con menor precisión en zonas ambiguas— porque DINOv2 tiene una tasa de error estimada de ~8-12 % en el campus, aceptable para demostración. Es el modo *offline puro* del sistema.

### Rendimiento medido (CPU Intel Core i7-12ª gen, sin GPU)

| Operación | Tiempo |
|-----------|--------|
| Descarga modelo DINOv2 primera vez (≈ 1.1 GB pesos) | 5-10 min |
| Carga desde caché PyTorch Hub (ejecuciones sucesivas) | 3-5 s |
| Preprocessing de 1 imagen | ~50 ms |
| Embedding DINOv2 de 1 imagen (CPU) | ~800-1200 ms |
| Búsqueda coseno (320 zonas en `.npz`, ~1,2 MB) | < 1 ms |
| Descripción foto usuario (LM Studio Qwen 2.5-VL local, CPU) | 6-9 s |
| Descripción foto usuario (Groq Vision fallback) | 2-5 s |
| 3 rondas de confirmación textual (Groq Llama 4 Scout) | 1-3 s |
| `recovery_sweep()` con cache de descripciones origen+destino | 0,1-0,5 s adicionales |
| **`recovery_sweep()` completo con Qwen + Groq** | **~8-10 s end-to-end** |
| `iniciar_navegacion` / `checkpoint_superado` (n8n + Neo4j) | ~0,1-0,2 s |

> **Aclaración de tamaños**: el modelo DINOv2 ViT-L/14 pesa ~1.1 GB y se descarga una vez a la caché de PyTorch Hub (`~/.cache/torch/hub/`). El fichero `embeddings.npz` que usa `localizador.py` en tiempo real pesa solo **~1,2 MB** (320 × 1024 float32, vectores precomputados de las 80 zonas × 4 cardinales).

---

## 7. Base de datos de conocimiento: Neo4j

La base de datos `nav.eitedb` es la única fuente de verdad consultada por n8n en tiempo real. No cambia durante la navegación: es un grafo estático generado offline por `importar_a_neo4j.py`.

**Estadísticas del grafo (tras `scripts/importar_a_neo4j.py --limpiar`):**

| Tipo | Cantidad aproximada |
|------|-------------------|
| Nodos `:PuntoCamino` | 300 (waypoints de la ruta) |
| Nodos `:Hito` | ~45 (landmarks del campus) |
| Nodos `:Tramo` | 9 |
| Nodos `:Instruccion` | 9 |
| Relaciones `:SIGUIENTE_PASO` | 299 |
| Relaciones `:VE` | ~1.200 (300 puntos × ~4 hitos visibles de media) |
| Relaciones `:NO_VE` | ~12.000 (300 puntos × ~40 hitos no visibles de media) |
| Relaciones `:TIENE_INSTRUCCION` | 9 |
| **Total nodos** | **~363** |
| **Total relaciones** | **~13.500** |

### Consultas principales

**Obtener instrucción de un tramo (usada por n8n):**

```cypher
MATCH (t:Tramo {indice: $tramo})-[:TIENE_INSTRUCCION]->(i:Instruccion)
RETURN i.parte1    AS parte1,
       i.parte2    AS parte2,
       i.parte3    AS parte3,
       t.distancia_m AS distancia_m,
       t.tiempo_s    AS tiempo_s
```

**Listar todos los hitos visibles desde un punto del camino:**

```cypher
MATCH (p:PuntoCamino {celda_id: $celda_id})-[r:VE]->(h:Hito)
RETURN h.nombre, r.sector, r.distancia_m, r.barrido
ORDER BY r.distancia_m ASC
```

**Fingerprinting: encontrar puntos donde se ve un hito concreto (legacy):**

```cypher
MATCH (p:PuntoCamino)-[r:VE]->(h:Hito {nombre: $hito})
RETURN p.celda_id, r.sector, r.distancia_m, r.barrido
ORDER BY r.distancia_m ASC
LIMIT 10
```

**Verificar la secuencia de la ruta:**

```cypher
MATCH path = (ini:PuntoCamino {es_inicial:1})-[:SIGUIENTE_PASO*]->(fin:PuntoCamino {es_final:1})
RETURN length(path) AS pasos_totales
```

### Protocolo de acceso según el componente

| Componente | Protocolo | Endpoint |
|-----------|-----------|---------|
| `importar_a_neo4j.py` | Bolt (driver nativo) | `bolt://127.0.0.1:7687` |
| n8n (HTTP Request) | HTTP REST transaccional | `http://host.docker.internal:7474/db/nav.eitedb/tx/commit` |

La diferencia: el driver Bolt es más eficiente pero requiere el módulo `neo4j` de Python. n8n no puede usar módulos externos en sus nodos, por lo que usa la API HTTP estándar de Neo4j.

---

## 8. Decisiones de diseño relevantes

### ¿Por qué Streamlit en lugar de una aplicación móvil nativa?

La opción más natural para un sistema de navegación peatonal sería una app móvil (iOS/Android) con GPS integrado, cámara nativa y notificaciones. Se eligió Streamlit por tres razones:

1. **Scope del TFG**: el objetivo es probar la viabilidad del sistema de navegación basado en hitos visuales, no desarrollar un producto de consumo. Streamlit permite construir una demo funcional en días, no meses.
2. **Accesibilidad inmediata**: cualquier dispositivo con navegador y conexión a la misma red puede usar la app, incluyendo tablets, portátiles y teléfonos — sin instalación.
3. **Integración Python**: el analizador geométrico, el cliente n8n y el localizador son Python. Streamlit los integra directamente sin capa API intermedia.

La limitación es que acceder a la cámara requiere `st.camera_input` (disponible pero no implementado — se usa `st.file_uploader` que acepta fotos de la galería).

### ¿Por qué n8n en lugar de un backend Python directo?

n8n permite modificar la lógica de orquestación (qué preguntar a Neo4j, qué responder) desde su UI visual sin tocar código Python ni reiniciar el servidor. Para un TFG en evolución, esto es valioso: se puede ajustar la consulta Cypher o cambiar el formato de respuesta en segundos.

La contrapartida es la dependencia de Docker y la complejidad de depurar errores dentro del sandbox de n8n (sin acceso al filesystem ni a módulos externos).

### ¿Por qué DINOv2 + Groq en lugar del pipeline completo del compañero?

El sistema TFG_MAPAv2 usa DINOv2 ViT-G/14 (1536-dim) + ChromaDB + YOLO + SegFormer para análisis semántico. Requiere GPU para tiempos de respuesta aceptables en el pipeline completo.

Nav Elite usa **DINOv2 ViT-L/14** (1024-dim): mismo modelo base del compañero en variante L (más liviana), ejecutable en CPU (~1 s/foto). DINOv2 supera a CLIP para VPR porque está entrenado de forma auto-supervisada sobre características visuales puras, sin ancla textual. Groq actúa como capa de confirmación semántica mediante comparación de descripciones de texto (3 rondas progresivas 15→5→3→1), sin requerir infraestructura local adicional.

### ¿Por qué el catálogo Street View en lugar de las fotos del compañero?

El proyecto empezó usando las fotos de TFG_MAPAv2 reindexadas con `mapeo_fotos.py`. Tras dos rondas de remapeo el catálogo seguía desalineado ~10 celdas respecto al grid EPSG:32628 del campus, lo que producía localizaciones sistemáticamente erróneas. La decisión final fue **reemplazar el catálogo entero por Street View Static API**, donde cada pano está georreferenciado directamente por (lat, lon).

Cifras finales del catálogo Street View: **80 zonas únicas × 4 cardinales = 320 fotos** que cubren las 1.835 celdas transitables (100 %). Al estar agrupadas por `pano_id` se reconoce honestamente que la resolución espacial de Google es ~21 m por zona, no 2 m por celda. El localizador devuelve `zona_id`, no `celda_id`. Coste de descarga: cubierto por el crédito gratuito mensual de Google Maps Platform.

### ¿Por qué un solo `embeddings.npz` en lugar de una base de datos vectorial?

320 fotos × 1024 dimensiones × 4 bytes = **~1,2 MB** en RAM. La búsqueda coseno con numpy tarda < 1 ms. Una base de datos vectorial (Qdrant, ChromaDB, FAISS) añadiría un servicio adicional, latencia de red y complejidad de infraestructura sin ningún beneficio medible a esta escala.

El umbral natural para considerar FAISS sería en torno a 50.000 vectores (≈ 200 MB), donde numpy empieza a ser perceptiblemente lento (~30 ms).

### ¿Por qué `replace_tipo` en `_msg()`?

Streamlit rerenderiza todo el código en cada interacción del usuario. Sin `replace_tipo`, cada instrucción nueva se añadía al historial append-only, acumulando todas las instrucciones anteriores en pantalla. El filtrado por tipo antes de añadir el nuevo mensaje garantiza que solo la instrucción actual es visible en el chat.

---

## 9. Limitaciones conocidas y trabajo futuro

### Limitaciones actuales

| Limitación | Impacto | Causa |
|-----------|---------|-------|
| Una sola ruta fija | No escala a otras rutas/destinos | El grafo Neo4j codifica una ruta específica |
| Interfaz web, no app móvil | Requiere WiFi en campus | Decisión de scope del TFG |
| Sin umbral de confianza DINOv2 | Puede localizar erróneamente si la foto es muy distinta | No se rechaza ninguna foto por baja similitud |
| Resolución espacial real ~21 m por zona | No distingue celdas vecinas dentro del mismo pano | Google Street View pasa solo por las vías principales del campus |
| n8n en localhost | No accesible desde internet | Docker con puertos locales |
| Latencia LM Studio en CPU (~6-9 s) | Caso 4 tarda ~9-10 s end-to-end | Qwen 2.5-VL local en CPU; Groq Vision fallback existe pero produce menor coherencia léxica con el catálogo |

### Trabajo futuro prioritario

| Mejora | Complejidad | Beneficio esperado |
|--------|------------|-------------------|
| `st.camera_input` en lugar de file_uploader | Baja | Fotografía directa desde el móvil |
| Umbral mínimo de similitud DINOv2 | Baja | Rechazar fotos con similitud < 0.5 |
| Ampliar catálogo de fotos del campus | Media | Mejor cobertura, especialmente en interiores |
| Migrar embeddings a FAISS | Media | Escalar a miles de fotos |
| Integrar localización visual en n8n | Alta | Unificar todos los flujos en el workflow |
| Soporte multi-ruta y multi-destino | Alta | Escalar a todo el campus |
| Modo TTS (text-to-speech) | Alta | Accesibilidad para usuarios con discapacidad visual |
| App móvil nativa (React Native / Flutter) | Muy alta | Producto de consumo real |
