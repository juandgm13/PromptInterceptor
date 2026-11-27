# Strata como backend de PromptInterceptor

[Strata](https://github.com/Niko1221/Strata) ejecuta modelos MoE grandes en tu PC.
Las partes del modelo que se usan poco (los "expertos") van en la RAM, y lo que más se usa, en la GPU.
Sirve una API compatible con OpenAI y Anthropic, así que PromptInterceptor puede ponerse delante igual que con Ollama:

```
OpenCode / Claude Code
    ↓  :8080
PromptInterceptor  (backend: "strata")
    ↓  :8081
Strata
```

## ¿Merece la pena frente a Ollama?

Strata **no** ejecuta los modelos de Ollama, como un Qwen 27B denso. Ejecuta sus propios packs:
Qwen3.8-Flash-Next, Qwen3.6-35B-A3B e Inkling-2-Mini.

Velocidades publicadas por Strata para una RTX 3090 24 GB con Qwen3.8-Flash-Next (`docs/DETAILS.md` de Strata).
Son lectura de prompt / salida, en tokens por segundo, con un margen de ±20 %. No es una garantía:

| Pack | 32K | 128K | 262K |
|---|---|---|---|
| Q2_0 | ~521 / ~130 | ~495 / ~100 | ~453 / ~85 |
| IQ2_XS | ~451 / ~103 | ~430 / ~85 | ~398 / ~78 |
| IQ3_XXS | ~396 / ~89 | ~378 / ~71 | – |

**Lo que manda es la RAM.** Qwen3.8-Flash-Next necesita en RAM los expertos más unos 10 GB
(los expertos de Q2_0 ocupan 34 GB y los de IQ2_XS 35,5 GB).

| Tu PC | Sugerencia |
|---|---|
| 48 GB o más de RAM | `--family qwen --model Q2_0`; IQ2_XS si tienes 56 GB o más |
| 32 GB de RAM + GPU de 24 GB | `--family inkling-2-mini --model SQ-20`, o Q2_0 con `--low-ram on` (lee del SSD, más lento) |
| GPU de 16 GB | `inkling-2-mini` SQ-15 |
| GPU de 12 GB | `inkling-2-mini` SQ-10 |

Para saber qué te conviene, ejecuta **`tools\strata\strata-check.bat`**. No instala nada:
- comprueba los requisitos;
- detecta tu RAM y tu GPU;
- sugiere el modelo;
- te da el comando de `START-HERE.bat`, o los pasos sin internet si no hay conexión.

```bat
tools\strata\strata-check.bat C:\Strata
tools\strata\strata-check.bat C:\Strata -DataDir E:\Strata-data --save
```

`--save` guarda el informe en `strata-check.txt`. Sirve para mirar el informe de un PC desde el otro.

## Instalar Strata desde el código fuente (Windows, con internet)

```bat
git clone https://github.com/Niko1221/Strata.git C:\Strata
cd /d C:\Strata
START-HERE.bat --family qwen --model Q2_0 --context 131072 --port 8081 --data-dir D:\Strata-data
```

- Usa **`--port 8081`**. El puerto por defecto de Strata es 8080, el mismo que el de PromptInterceptor.
- La primera vez, `START-HERE.bat` descarga lo que le falte:
  - Python 3.12 (con winget);
  - los paquetes pip;
  - el motor para tu GPU (desde GitHub);
  - el modelo (66-76 GB desde Hugging Face);
  - la capa MTP (~6 GB).
- Después arranca el modelo. Para volver a arrancarlo, usa el `run-<modelo>.bat` que deja en la carpeta. Para actualizar, `UPDATE.bat`.
- Solo necesitas Visual Studio 2022 C++ y el CUDA toolkit si no hay un motor precompilado para tu GPU.

Comprobación:

```bat
curl http://127.0.0.1:8081/health
curl http://127.0.0.1:8081/v1/models
```

## PC sin internet: preparar y copiar

Una vez instalado, Strata no necesita internet para servir el modelo. Lo que necesita internet es la instalación.
Por eso se prepara en un PC con internet y se copia.

**En el PC con internet** (usa las mismas rutas que tendrás en el otro PC; aquí `C:\Strata`, con un disco externo en `E:`):

```bat
cd /d C:\Strata
START-HERE.bat --family qwen --model Q2_0 --context 131072 --data-dir E:\Strata-data --no-start --yes
terminal\.venv\Scripts\python.exe -m pip download -r terminal\requirements.txt -d E:\wheels
```

Copia también al disco:
- el instalador `python-3.12.x-amd64.exe`;
- la carpeta `C:\Strata` entera (el motor va dentro, en `terminal\engine`);
- el instalador del **driver NVIDIA 580.65 o más nuevo** para la GPU del PC sin internet.

**En el PC sin internet:**

1. Instala el driver NVIDIA y Python 3.12. Python, en la **misma ruta** que en el otro PC (el `.venv` guarda rutas absolutas).
2. Copia la carpeta a `C:\Strata` y conecta el disco como `E:`.
3. En `cmd`:

   ```bat
   set PIP_NO_INDEX=1
   set PIP_FIND_LINKS=E:\wheels
   set HF_HUB_OFFLINE=1
   set STRATA_OFFLINE=1
   cd /d C:\Strata
   START-HERE.bat --setup --family qwen --model Q2_0 --context 131072 --port 8081 --data-dir E:\Strata-data
   ```

   `--setup` vuelve a configurar para la RAM y la GPU de **este** PC.
   Por ejemplo, con 64 GB los expertos van en RAM, aunque el otro PC (32 GB) usara el modo low-RAM.

Limitaciones:
- **GPU distinta en cada PC** (por ejemplo, preparar con una RTX 3090 y usar en una RTX 4090): funciona.
  El motor de Windows (variante `cuda13`) trae código para RTX 20, 30, 40 y 50.
  Los ajustes de cada GPU se deciden al arrancar, y `--setup` rehace la configuración en el PC de destino.
  Ese motor pide el driver **580.65 o más nuevo**; `strata-check.bat` avisa si el tuyo es más antiguo.
- Solo hay que compilar el motor (`--build`, con Visual Studio 2022 C++ y el CUDA toolkit instalados a mano) si cambias de marca (NVIDIA ↔ AMD) o tu GPU es anterior a la RTX 20.
- Si falta la capa MTP (`E:\Strata-data\mtp`), añade `--mtp off`. Funciona, pero un poco más lento.
- Si ya tienes los ficheros GGUF del modelo en otra carpeta, `--gguf-dir CARPETA` los usa: comprueba su SHA-256 y no descarga nada.
- Este proceso no está probado por Strata en un PC sin red; está montado a partir de sus opciones (`--no-start`, `--setup`, `--gguf-dir`, la política offline).
  Si un paso falla, el mensaje de `START-HERE.bat` dice qué intentó descargar.

## Configurar PromptInterceptor

**Launcher** (`python -m prompt_interceptor`):
1. En el paso 1 elige **Server: Strata**.
2. Pon de host `127.0.0.1` (se entiende el puerto 8081) o `127.0.0.1:PUERTO`, y pulsa **Check Strata**.
3. Elige el modelo y lanza OpenCode.

El launcher escribe en `opencode.json` un proveedor `strata`. Lleva el modelo de Strata y sus límites
`limit.context`, `limit.input` y `limit.output`, sacados del `context_length` que da `/v1/models`.
OpenCode necesita `limit.input` para compactar la conversación. Después abre `opencode --model strata/<id>`.
Tu proveedor `ollama` no se toca.

**Sin launcher** (`prompt_interceptor/config.json`):

```json
{
  "backend": "strata",
  "target": "http://127.0.0.1:8081"
}
```

Con `backend: "strata"`:
- no se inyecta `options.num_ctx`, porque Strata fija el contexto al arrancar (`--context`);
- el % de contexto del dashboard se calcula con el `context_length` de `GET /v1/models`;
- la salud del destino se comprueba con `GET /health`;
- la columna GPU del dashboard queda vacía, porque Strata no tiene `/api/ps`;
- la cabecera `Authorization` se reenvía, así que si arrancas Strata con API key, configúrala en el cliente.
