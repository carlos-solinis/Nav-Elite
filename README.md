# Nav Elite — Sistema de Navegación Asistida por IA para el Campus EITE

> **Trabajo de Fin de Grado** · Universidad de Las Palmas de Gran Canaria (ULPGC)
> Escuela de Ingeniería en Telecomunicación y Electrónica (EITE)
> Grado en Ingeniería en Tecnologías de la Telecomunicación · Mención en Telemática
>
> **Autor:** Carlos Andrés Solinis Divin
> **Tutor:** Miguel Ángel Quintana Suárez · **Cotutor:** Francisco José Cazorla Hernández
> **Fecha:** junio 2026

Nav Elite es un prototipo de **navegación peatonal asistida sin GPS** que guía a una persona por
hitos visuales del campus (un edificio, una rotonda, un cartel) mediante un analizador geométrico
determinista, un modelo de lenguaje anclado por una arquitectura **RAG** sobre un grafo de
conocimiento, y un módulo de **relocalización visual** por semejanza de imagen.

Repositorio: <https://github.com/carlos-solinis/Nav-Elite>

---

## Índice

1. [Descripción general](#1-descripción-general)
2. [Capacidades](#2-capacidades)
3. [Arquitectura del sistema](#3-arquitectura-del-sistema)
4. [Estructura del repositorio](#4-estructura-del-repositorio)
5. [Tecnologías](#5-tecnologías)
6. [Requisitos](#6-requisitos)
7. [Instalación y despliegue](#7-instalación-y-despliegue)
8. [Uso](#8-uso)
9. [Datos del proyecto](#9-datos-del-proyecto)
10. [Configuración y credenciales](#10-configuración-y-credenciales)
11. [Limitaciones y trabajo futuro](#11-limitaciones-y-trabajo-futuro)
12. [Autoría y contexto académico](#12-autoría-y-contexto-académico)

---

## 1. Descripción general

La señal GPS se degrada entre los edificios, patios y pasillos cubiertos de un campus
universitario. Nav Elite resuelve ese problema sobre un recorrido concreto del **Campus de Tafira**:
**desde la entrada peatonal hasta el edificio principal de la EITE** (~600 m), guiando al usuario
por **hitos visuales** del entorno en lugar de coordenadas.

El recorrido se modela como una secuencia ordenada de celdas sobre una cuadrícula del campus.
En cada paso, un analizador determinista clasifica los hitos visibles por sector angular y distancia,
y un modelo de lenguaje redacta la instrucción de guiado **a partir de hechos ya calculados**: el
cálculo decide qué hay a la izquierda o a la derecha, el modelo solo lo pone en palabras. Cuando el
usuario se desorienta, sube una foto y el sistema lo reubica por semejanza visual y lo devuelve a la
ruta.

Es un **prototipo de investigación para un TFG**: cubre una ruta fija y se ejecuta como aplicación
web local para demostración y evaluación académica, no como producto de consumo.

## 2. Capacidades

| Capacidad | Tecnología |
|---|---|
| Análisis geométrico del entorno | Python puro (trigonometría sobre cuadrícula GeoJSON) + *ray-casting* de Bresenham con reglas de altura |
| Instrucciones de navegación en lenguaje natural | Generador determinista (plantillas) + LLM (Groq, Llama 3.3 70B) |
| Grafo de conocimiento | Neo4j (`nav.eitedb`) |
| Orquestación de flujos | n8n (Docker, *webhook* HTTP) |
| Interfaz de usuario | Streamlit (web, sin instalación de cliente) |
| Catálogo visual | Google Street View Static API · 80 zonas × 4 cardinales = 320 fotos |
| Relocalización visual por foto | DINOv2 ViT-L/14 (1024-dim) + descripciones Qwen 2.5-VL + 3 rondas de confirmación con Groq (Llama 4 Scout) |
| Recuperación fuera de ruta | Rumbo geográfico al *waypoint* más cercano + galería del destino + malla con flecha exacta |
| Persistencia de sesión | JSON local en `sesiones/` |

## 3. Arquitectura del sistema

El sistema tiene dos *pipelines* diferenciadas: **preparación** (se ejecuta una sola vez para
construir el conocimiento) y **ejecución** (en tiempo real durante la navegación).

```
╔══════════════════════════════════════════════════════════════════════╗
║                   PIPELINE DE PREPARACIÓN (offline)                  ║
╚══════════════════════════════════════════════════════════════════════╝

 QGIS (edición manual sobre ortofoto)
    │
    ├──► Mapa.geojson  (41.072 celdas, 2 m) ─┐
    │                                         ▼
    └──► Ruta.geojson  (300 celdas, 9 tramos) ──► scripts/preparacion_offline/importar_a_neo4j.py
                                                  │
                                                  ▼
 Google Street View Static API              Neo4j: nav.eitedb (grafo de conocimiento)
    │  scripts/preparacion_offline/descargar_streetview.py
    │   · sondeo de metadata + descarga de 4 cardinales por zona
    ▼
 fotos_streetview/ (320 fotos + index.json)
    │
    ├──► generar_descripciones_streetview.py  (Qwen 2.5-VL) ──► descripciones.json
    └──► generar_embeddings_streetview.py      (DINOv2 ViT-L/14) ──► embeddings.npz (320 × 1024)

╔══════════════════════════════════════════════════════════════════════╗
║                   PIPELINE DE EJECUCIÓN (tiempo real)               ║
╚══════════════════════════════════════════════════════════════════════╝

 scripts/ejecucion/visor_analizador.py (interfaz Streamlit)
    │
    ├──► cliente_n8n.py ──► n8n workflow (Docker :5678)
    │                          └──► Neo4j HTTP REST ──► instrucción JSON
    │
    ├──► memoria_sesion.py (persiste estado en sesiones/<id>.json)
    │
    └──► localizador.py (cuando el usuario sube una foto)
         ├── DINOv2: embedding de la foto → similitud coseno (top-15 sobre 320)
         ├── Qwen 2.5-VL describe la imagen · Groq Vision como alternativa
         ├── 3 rondas de confirmación con Groq Llama 4 Scout (15 → 5 → 3 → 1)
         └── reorientación: rumbo al waypoint más cercano + galería del destino
```

## 4. Estructura del repositorio

```
Nav-Elite/
├── README.md                                   # esta guía
├── docker-compose.yml                          # contenedor n8n
├── Mapa.geojson                                # malla del campus, 41.072 celdas de 2 m
├── Ruta.geojson                                # corredor de la ruta, 300 celdas
│
├── scripts/
│   ├── ejecucion/                              # módulos que intervienen en tiempo real
│   │   ├── analizador_entorno_geometrico.py    # núcleo geométrico (sectores, anillos, oclusión)
│   │   ├── generador_instrucciones.py          # instrucción en 3 partes (determinista + LLM)
│   │   ├── localizador.py                       # relocalización visual (DINOv2 + Groq)
│   │   ├── cliente_n8n.py                       # cliente HTTP hacia el webhook de n8n
│   │   ├── memoria_sesion.py                    # estado de la sesión de navegación
│   │   └── visor_analizador.py                 # interfaz web Streamlit (punto de entrada)
│   │
│   └── preparacion_offline/                    # se ejecutan una sola vez
│       ├── importar_a_neo4j.py                 # construye el grafo de conocimiento en Neo4j
│       ├── descargar_streetview.py             # sondeo + descarga del catálogo Street View
│       ├── generar_descripciones_streetview.py # descripción por foto (Qwen 2.5-VL)
│       └── generar_embeddings_streetview.py    # embeddings DINOv2 de las 320 fotos
│
├── fotos_streetview/                           # catálogo visual del campus (~25 MB)
│   ├── *.jpg                                   # 320 fotos (80 zonas × N/E/S/W)
│   ├── index.json                             # 80 zonas con pano_id, lat/lon y celdas
│   ├── embeddings.npz                         # matriz DINOv2 (320 × 1024) + arrays auxiliares
│   └── descripciones.json                     # 320 descripciones, clave {zona}_{orientación}
│
├── sesiones/                                   # sesiones de navegación persistidas (JSON)
│
└── infra/
    └── n8n_workflow.json                      # workflow de orquestación (se importa en n8n)
```

> Los módulos de `scripts/ejecucion/` se importan entre sí y `visor_analizador.py` es el punto de
> entrada de la aplicación. Los de `scripts/preparacion_offline/` solo se usan para (re)construir el
> grafo y el catálogo. Todos los comandos de este README se ejecutan **desde la raíz del repositorio**.

## 5. Tecnologías

| Componente | Uso en el sistema |
|---|---|
| **Python 3.12 / 3.13** | Lenguaje de todos los módulos |
| **QGIS** | Cartografía manual del campus (genera `Mapa.geojson` y `Ruta.geojson`) |
| **Neo4j** | Grafo de conocimiento: puntos del camino, hitos, tramos e instrucciones |
| **n8n** (Docker) | Orquestador: traduce los eventos de la app a consultas Cypher sobre Neo4j |
| **Streamlit** | Interfaz web de navegación y de análisis |
| **DINOv2 ViT-L/14** | Embeddings visuales de 1024 dimensiones para la relocalización |
| **Groq** | Llama 3.3 70B (redacción de instrucciones) y Llama 4 Scout (confirmación del lugar) |
| **Qwen 2.5-VL** (LM Studio) | Descripción de las fotografías del catálogo (motor de visión local) |
| **Google Street View Static API** | Origen georreferenciado del catálogo visual del campus |

## 6. Requisitos

| Componente | Versión | Notas |
|---|---|---|
| Python | 3.12 o 3.13 | Usar siempre el mismo intérprete |
| Docker Desktop | ≥ 4.x | Para ejecutar n8n |
| Neo4j Desktop | 5.x | Crear la base de datos `nav.eitedb` |
| QGIS | 3.x | Solo si se desea regenerar el mapa o la ruta |

**Claves de API:**
- **Groq** (capa gratuita) — obligatoria para el guiado por LLM y la confirmación visual.
- **Google Maps Platform** (Street View Static + Metadata) — solo si se quiere **regenerar** el
  catálogo; el repositorio ya incluye `fotos_streetview/` listo para usar.
- **LM Studio** con *Qwen 2.5-VL-7B-Instruct* — opcional; si no está disponible, el sistema usa Groq
  Vision como alternativa.

## 7. Instalación y despliegue

Todos los comandos se ejecutan desde la **raíz del repositorio**. En Windows con varias versiones de
Python, usar `py -m pip` y `py -X utf8` para fijar intérprete y codificación.

### Paso 0 · Clonar el repositorio

```bash
git clone https://github.com/carlos-solinis/Nav-Elite.git
cd Nav-Elite
```

### Paso 1 · Dependencias de Python

```bash
py -m pip install streamlit pandas matplotlib plotly
py -m pip install neo4j requests pyproj numpy
py -m pip install torch torchvision Pillow groq
```

### Paso 2 · Neo4j

1. Abrir Neo4j Desktop y crear una base de datos llamada **`nav.eitedb`**.
2. Configurar `bolt://127.0.0.1:7687`, usuario `neo4j`, contraseña propia.
3. Arrancar la base de datos.

### Paso 3 · n8n (Docker)

```bash
docker-compose up -d
```

Acceder a `http://localhost:5678` (usuario y contraseña definidos en `docker-compose.yml`). En la UI
de n8n: *Workflows → Import from file* → seleccionar `infra/n8n_workflow.json` y **activar** el
workflow.

### Paso 4 · Claves de Groq

Crear `groq_keys.json` en la raíz del repositorio:

```json
{
  "keys": ["gsk_tu_clave_aqui", "gsk_clave_de_respaldo"],
  "current_index": 0
}
```

`current_index` permite rotar entre varias claves para sortear los límites de la API gratuita.

### Paso 5 · Construir el grafo de conocimiento

```bash
py -X utf8 scripts/preparacion_offline/importar_a_neo4j.py --limpiar
```

Tarda varios minutos la primera vez. Solo es necesario repetirlo si cambian el mapa o la ruta.

### Paso 6 · (Opcional) Regenerar el catálogo visual

El catálogo `fotos_streetview/` ya está incluido. Para reconstruirlo desde cero:

```bash
py -X utf8 scripts/preparacion_offline/descargar_streetview.py             # requiere clave de Street View
py -X utf8 scripts/preparacion_offline/generar_embeddings_streetview.py    # descarga DINOv2 (~1,1 GB) la 1ª vez
py -X utf8 scripts/preparacion_offline/generar_descripciones_streetview.py # requiere LM Studio con Qwen 2.5-VL
```

### Paso 7 · Lanzar la interfaz

```bash
py -m streamlit run scripts/ejecucion/visor_analizador.py
```

Streamlit abre el navegador en `http://localhost:8501`.

## 8. Uso

En la pestaña **Navegación**, el usuario pulsa *Comenzar a navegar* y recibe la instrucción del primer
tramo en tres tarjetas. El sistema cubre cuatro casos de uso:

| Caso | Situación | Comportamiento |
|---|---|---|
| **1** | Navegación guiada A → B sin foto | El usuario avanza por los 9 tramos pulsando *He llegado al checkpoint*. n8n + Neo4j responden en ~0,1 s |
| **2** | Foto en la zona del tramo activo | Mensaje verde *"Estás actualmente en la ruta"*, sin cambio de pantalla |
| **3** | Foto en la zona de un tramo posterior | Salto automático de *checkpoints* y mensaje *"Saltaste N checkpoint(s)"* |
| **4** | Foto fuera de ruta | Pantalla de reorientación con malla, flecha al rumbo exacto, galería del destino y botón *He llegado al punto* |

La foto se sube con `st.file_uploader` (galería del dispositivo).

## 9. Datos del proyecto

- **`Mapa.geojson`** — 41.072 polígonos cuadrados de 2 m (EPSG:32628, UTM 28N). Cada celda lleva sus
  atributos semánticos: si es transitable, si pertenece a la ruta, si es un hito y su prioridad
  (P1 cartel/escalera/rotonda · P2 edificio · P3 vegetación), entre otros.
- **`Ruta.geojson`** — 300 celdas en orden de recorrido, divididas en **9 tramos** por **8 checkpoints**
  (los puntos de decisión donde el usuario confirma su llegada).
- **Catálogo visual** — **320 fotos** agrupadas en **80 zonas** (una por `pano_id`) que cubren las
  1.835 celdas transitables. La resolución espacial real de Street View es ~21 m por zona, por lo que
  el localizador devuelve `zona_id`, no celda concreta.

## 10. Configuración y credenciales

Este repositorio **no contiene credenciales reales**. Antes de desplegar, configura las tuyas:

| Dónde | Qué configurar |
|---|---|
| Neo4j Desktop | Contraseña de la base de datos `nav.eitedb` |
| `scripts/preparacion_offline/importar_a_neo4j.py` | Misma contraseña de Neo4j (driver Bolt) |
| `infra/n8n_workflow.json` (nodo HTTP a Neo4j) | Misma contraseña de Neo4j (API REST) |
| `docker-compose.yml` | Usuario/contraseña de n8n y clave de Groq |
| `groq_keys.json` | Tus claves de Groq (archivo no versionado) |

> El acceso a Neo4j usa **dos protocolos**: `importar_a_neo4j.py` por **Bolt**
> (`bolt://127.0.0.1:7687`) y n8n por **HTTP REST** (`http://host.docker.internal:7474/db/nav.eitedb/tx/commit`).
> Si cambias la contraseña, actualízala en **ambos** sitios. La URL del *webhook* de n8n está en
> `cliente_n8n.py` como constante `WEBHOOK_URL`.

## 11. Limitaciones y trabajo futuro

**Limitaciones actuales:**

| Limitación | Causa |
|---|---|
| Una sola ruta fija | El grafo Neo4j codifica un recorrido concreto |
| Interfaz web, no app móvil | Decisión de alcance del TFG (requiere red WiFi en el campus) |
| Sin umbral de confianza en DINOv2 | No se rechaza ninguna foto por baja similitud |
| Resolución espacial real ~21 m por zona | Street View solo recorre las vías principales del campus |
| n8n en localhost | No accesible desde internet |
| Latencia del modelo de visión en CPU (~6–9 s) | El caso 4 tarda ~9–10 s de extremo a extremo |

**Trabajo futuro:** captura directa con `st.camera_input`; umbral mínimo de similitud DINOv2;
ampliación del catálogo (incluido interior); migración de los *embeddings* a FAISS para escalar;
soporte multi-ruta y multi-destino; modo TTS para accesibilidad; y, a largo plazo, una app móvil
nativa.

## 12. Autoría y contexto académico

Trabajo de Fin de Grado del **Grado en Ingeniería en Tecnologías de la Telecomunicación** (Mención en
Telemática) de la **Escuela de Ingeniería en Telecomunicación y Electrónica (EITE)** de la
**Universidad de Las Palmas de Gran Canaria (ULPGC)**.

- **Autor:** Carlos Andrés Solinis Divin
- **Tutor:** Miguel Ángel Quintana Suárez
- **Cotutor:** Francisco José Cazorla Hernández

Proyecto desarrollado con fines **académicos y de investigación**. El código se publica como
documentación del TFG; reutilízalo citando la autoría y la memoria del trabajo.
