# Diseño — Alura Agente: agente RAG corporativo (challenge Alura)

**Fecha:** 2026-07-25
**Estado:** Aprobación pendiente

## Contexto y objetivo

Challenge final de Alura: construir un agente de IA corporativo que responda
preguntas de colaboradores en lenguaje natural con base en documentos internos
de una empresa ficticia, y desplegarlo en la nube con acceso público.

El agente debe procesar **múltiples formatos de archivo** y funcionar como una
base de conocimiento conversacional, sin restricción de acceso.

## Decisiones tomadas

| Decisión | Elección | Notas |
|---|---|---|
| Tema / empresa ficticia | SaaS / plataforma digital ("NovaDesk", nombre ajustable) | Base de conocimiento, FAQ, precios, términos de uso |
| Formatos de documentos | PDF, Markdown, CSV, JSON, HTML (5 formatos) | Cubre el requisito de "múltiples formatos" sin implementar los 8 |
| LLM y embeddings | Google Gemini (`gemini-2.0-flash` + `text-embedding-004`) | Tier gratuito; una sola API key |
| Orquestación | LangChain | Sugerido por el reto |
| Vector store | FAISS local, persistido en `vectorstore/` | Sin infraestructura externa; el índice viaja en la imagen Docker |
| Backend | FastAPI + uvicorn | `POST /ask`, `GET /` (chat UI), `GET /health` |
| UI | Página de chat mínima en HTML/JS vanilla servida por FastAPI | El reto pide función, no apariencia |
| Deploy | **GCP Cloud Run** (contenedor Docker) | Decisión del autor: el reto pide OCI, pero se usa la cuenta GCP free tier disponible. El README justifica la desviación. El contenedor es portable a OCI sin cambios si se necesita después. |
| Idioma | Respuestas, documentos y README en español | Código e identificadores en inglés |

**Riesgo aceptado:** los requisitos formales del reto exigen "al menos un
servicio de OCI". Se decide conscientemente desplegar solo en GCP y explicar
la equivalencia en el README. Mitigación: el mismo Dockerfile se puede
desplegar en OCI Compute más adelante.

## Arquitectura

Dos fases separadas:

### 1. Ingesta (offline, `src/ingest.py`)

1. Recorre la carpeta `data/` y selecciona un loader por extensión:
   - `.pdf` → PyPDF
   - `.md` → TextLoader
   - `.csv` → CSVLoader (una fila = un documento)
   - `.json` → JSONLoader
   - `.html` → BSHTMLLoader
2. Trocea el texto en chunks de ~1000 caracteres con solape de 200
   (`RecursiveCharacterTextSplitter`).
3. Genera embeddings con Gemini y construye el índice FAISS.
4. Persiste el índice en `vectorstore/`.

Se ejecuta manualmente cuando cambian los documentos; el resultado se incluye
en la imagen Docker (build-time o commiteado), de modo que el servicio arranca
sin dependencias externas.

### 2. Servicio (online, `src/app.py`)

Al arrancar: valida `GOOGLE_API_KEY`, carga el índice FAISS y construye la
cadena RAG (`src/rag_chain.py`): retriever top-4 → prompt con contexto →
Gemini → respuesta.

Flujo de una pregunta:

```
UI → POST /ask {"question": "..."}
   → embedding de la pregunta → FAISS devuelve 4 chunks más cercanos
   → prompt: "responde SOLO con base en este contexto"
   → Gemini redacta la respuesta
   → JSON {answer, sources: [archivo/página]}
   → la UI la muestra
```

## Documentos ficticios a generar (SaaS "NovaDesk")

| Documento | Formato |
|---|---|
| Base de conocimiento del producto (funcionalidades, guías) | PDF |
| Términos de uso | Markdown |
| Planes y precios (nombre, precio, límites, features) | JSON |
| Preguntas frecuentes de soporte | HTML |
| Catálogo de integraciones / límites por plan | CSV |

Contenido generado con datos ficticios coherentes entre sí, de modo que las
preguntas de ejemplo del README tengan respuestas verificables.

## Estructura del repositorio

```
AgentUP/
├── data/                      # documentos ficticios (5 formatos)
├── src/
│   ├── ingest.py              # data/ → chunks → embeddings → FAISS
│   ├── rag_chain.py           # construcción de la cadena LangChain
│   └── app.py                 # FastAPI: /ask, /, /health
├── static/index.html          # chat UI mínima
├── tests/
├── vectorstore/               # índice FAISS generado
├── Dockerfile
├── requirements.txt
├── .env.example               # GOOGLE_API_KEY
└── README.md
```

## Manejo de errores

- Pregunta vacía o ausente → HTTP 400.
- Fallo de la API de Gemini → HTTP 502 con mensaje claro, sin stack trace.
- Contexto sin la respuesta → el prompt obliga a responder "no encuentro esa
  información en los documentos" (control de alucinaciones).
- `GOOGLE_API_KEY` ausente → error explícito al arrancar el servicio, no en
  mitad de una request.

## Testing

- Unitarios: selección de loader por extensión, chunking (sin llamar APIs).
- Endpoint `/ask` con la cadena RAG mockeada (respuestas y errores).
- Verificación manual end-to-end local con las preguntas de ejemplo del README
  antes del deploy.

## Deploy (GCP Cloud Run)

1. `Dockerfile`: `python:3.12-slim`, deps de `requirements.txt`, uvicorn en el
   puerto `$PORT`.
2. `gcloud run deploy` desde el código fuente (Cloud Build construye la
   imagen); región con free tier.
3. `GOOGLE_API_KEY` como variable de entorno del servicio (nunca en el repo).
4. URL pública HTTPS automática; captura/video para el README.

## Entregables

- Repo público en GitHub con historial de commits incrementales.
- README con: descripción de arquitectura (diagrama), ejemplos de
  preguntas/respuestas, instrucciones de ejecución local y de deploy, evidencia
  (captura o video) del agente corriendo en Cloud Run, y justificación del uso
  de GCP en lugar de OCI.

## Fuera de alcance (YAGNI)

- Autenticación/roles (el reto pide acceso abierto).
- Subida dinámica de documentos en caliente.
- Formatos Word, Excel y PowerPoint (con 5 formatos ya se cumple "múltiples").
- UI elaborada, historial de conversación persistente, streaming de tokens.
