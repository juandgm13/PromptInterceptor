# Strata as the PromptInterceptor backend

[Strata](https://github.com/Niko1221/Strata) runs large mixture-of-experts (MoE) models on your own PC.
The parts of the model that are rarely used (the "experts") live in system RAM; the most used ones are cached on the GPU.
It serves an OpenAI- and Anthropic-compatible API, so PromptInterceptor sits in front of it just as it does with Ollama:

```
OpenCode / Claude Code
    ↓  :8080
PromptInterceptor  (backend: "strata")
    ↓  :8081
Strata
```

## Is it worth it compared with Ollama?

Strata does **not** run Ollama's models (for example a dense Qwen 27B). It runs its own packs:
Qwen3.8-Flash-Next, Qwen3.6-35B-A3B and Inkling-2-Mini.

Speeds published by Strata for an RTX 3090 24 GB with Qwen3.8-Flash-Next (Strata's `docs/DETAILS.md`).
They are prompt reading / output, in tokens per second, ±20 %. They are a reference, not a guarantee:

| Pack | 32K | 128K | 262K |
|---|---|---|---|
| Q2_0 | ~521 / ~130 | ~495 / ~100 | ~453 / ~85 |
| IQ2_XS | ~451 / ~103 | ~430 / ~85 | ~398 / ~78 |
| IQ3_XXS | ~396 / ~89 | ~378 / ~71 | – |

**RAM decides.** Qwen3.8-Flash-Next needs its experts in RAM plus about 10 GB
(Q2_0's experts take 34 GB, IQ2_XS's 35.5 GB).

| Your PC | Suggestion |
|---|---|
| 48 GB of RAM or more | `--family qwen --model Q2_0`; IQ2_XS with 56 GB or more |
| 32 GB of RAM + a 24 GB GPU | `--family inkling-2-mini --model SQ-20`, or Q2_0 with `--low-ram on` (reads from the SSD, slower) |
| 16 GB GPU | `inkling-2-mini` SQ-15 |
| 12 GB GPU | `inkling-2-mini` SQ-10 |

To find out what suits your PC, run **`tools\strata\strata-check.bat`**. It installs nothing:
- it checks the requirements;
- it detects your RAM and GPU;
- it suggests a model;
- it prints the `START-HERE.bat` command, or the offline steps when there is no internet.

```bat
tools\strata\strata-check.bat C:\Strata
tools\strata\strata-check.bat C:\Strata -DataDir E:\Strata-data --save
```

`--save` writes the report to `strata-check.txt`, so you can read one PC's report on the other.

## Install Strata from source (Windows, with internet)

```bat
git clone https://github.com/Niko1221/Strata.git C:\Strata
cd /d C:\Strata
START-HERE.bat --family qwen --model Q2_0 --context 131072 --port 8081 --data-dir D:\Strata-data
```

- Use **`--port 8081`**. Strata's default port is 8080, the same as PromptInterceptor's.
- The first time, `START-HERE.bat` downloads whatever is missing:
  - Python 3.12 (through winget);
  - the pip packages;
  - the engine for your GPU (from GitHub);
  - the model (66-76 GB from Hugging Face);
  - the MTP draft layer (~6 GB).
- Then it starts the model. To start it again later, use the `run-<model>.bat` it leaves in the folder. To update, run `UPDATE.bat`.
- You only need Visual Studio 2022 C++ and the CUDA toolkit when there is no ready-made engine for your GPU.

Check that it answers:

```bat
curl http://127.0.0.1:8081/health
curl http://127.0.0.1:8081/v1/models
```

## Starting it again, on the local network

After the first `START-HERE.bat` run, `tools\strata\strata-launcher.bat` starts the installed model again:

```bat
tools\strata\strata-launcher.bat -StrataDir C:\Strata              :: network mode, port 8081
tools\strata\strata-launcher.bat -StrataDir C:\Strata -Local       :: this PC only
tools\strata\strata-launcher.bat -StrataDir C:\Strata -ApiKey KEY  :: clients must send the key
```

- It runs the same command as the `run-<model>.bat` that setup wrote, with `--host` (`0.0.0.0`, or `127.0.0.1` with `-Local`) and `--port` added.
  With one model installed it says which one it uses; with several it lists them and asks for a number (Enter = the most recently set up). `-Model q2_0` picks one without asking.
- In network mode it creates the Windows Firewall rule `Strata Server <port>` the first time.
  Windows asks for administrator rights only for that step; the server itself runs without them.
- It prints the addresses to use from other PCs, and does not start a second copy when Strata already answers on the port.
- The context and every other setting stay as setup saved them. To change them, run `START-HERE.bat --setup` again.

On the other PC, in the PromptInterceptor launcher choose **Engine: Strata** and enter the IP it printed as **Host**.
With `-ApiKey`, the launcher's **Check Strata** cannot list the models yet (it sends no key), so use `config.json`
(`"backend": "strata"`, `"target": "http://<IP>:8081"`) and put the key in your client.

## A PC without internet: prepare and copy

Once installed, Strata needs no internet to serve the model. It is the installation that needs internet,
so you prepare it on a PC that has a connection and copy it over.

**On the PC with internet** (use the same paths you will have on the other PC; here `C:\Strata`, with an external disk as `E:`):

```bat
cd /d C:\Strata
START-HERE.bat --family qwen --model Q2_0 --context 131072 --data-dir E:\Strata-data --no-start --yes
terminal\.venv\Scripts\python.exe -m pip download -r terminal\requirements.txt -d E:\wheels
```

Also copy to the disk:
- the `python-3.12.x-amd64.exe` installer;
- the whole `C:\Strata` folder (the engine is inside it, in `terminal\engine`);
- the **NVIDIA driver 580.65 or newer** installer for the GPU of the offline PC.

**On the PC without internet:**

1. Install the NVIDIA driver and Python 3.12. Install Python in the **same path** as on the other PC (the `.venv` stores absolute paths).
2. Copy the folder to `C:\Strata` and connect the disk as `E:`.
3. In `cmd`:

   ```bat
   set PIP_NO_INDEX=1
   set PIP_FIND_LINKS=E:\wheels
   set HF_HUB_OFFLINE=1
   set STRATA_OFFLINE=1
   cd /d C:\Strata
   START-HERE.bat --setup --family qwen --model Q2_0 --context 131072 --port 8081 --data-dir E:\Strata-data
   ```

   `--setup` configures Strata again for the RAM and GPU of **this** PC.
   For example, with 64 GB the experts go into RAM, even if the other PC (32 GB) used low-RAM mode.

Notes and limits:
- **A different GPU on each PC** (for example, prepared on an RTX 3090 and used on an RTX 4090) works.
  Strata's Windows engine (the `cuda13` variant) carries code for RTX 20, 30, 40 and 50.
  The per-GPU settings are chosen when the engine starts, and `--setup` redoes the configuration on the target PC.
  That engine needs driver **580.65 or newer**; `strata-check.bat` warns when yours is older.
- You only need to build the engine (`--build`, with Visual Studio 2022 C++ and the CUDA toolkit installed by hand) when you switch vendor (NVIDIA ↔ AMD) or your GPU is older than the RTX 20 series.
- If the MTP layer is missing (`E:\Strata-data\mtp`), add `--mtp off`. It works, a little slower.
- If you already have the model's GGUF files in another folder, `--gguf-dir FOLDER` uses them: it checks their SHA-256 and downloads nothing.
- Strata has not tested this procedure on a PC without a network; it is built from its options (`--no-start`, `--setup`, `--gguf-dir`, the offline policy).
  If a step fails, the `START-HERE.bat` message says what it tried to download.

## Configure PromptInterceptor

**Launcher** (`python -m prompt_interceptor`):
1. In Step 1 choose **Engine: Strata**. (**Python App** disappears from the AI Client list: it only speaks Ollama's API.)
2. Enter the host `127.0.0.1` (port 8081 is implied) or `127.0.0.1:PORT`, and click **Check Strata**.
3. Pick the model and launch OpenCode.

The launcher writes a `strata` provider into `opencode.json`. It carries the Strata model and its
`limit.context`, `limit.input` and `limit.output`, taken from the `context_length` that `/v1/models` reports.
OpenCode needs `limit.input` to compact the conversation. The launcher then opens `opencode --model strata/<id>`.
Your `ollama` provider is left untouched.

**Without the launcher** (`prompt_interceptor/config.json`):

```json
{
  "backend": "strata",
  "target": "http://127.0.0.1:8081"
}
```

With `backend: "strata"`:
- no `options.num_ctx` is injected, because Strata fixes the context when it starts (`--context`);
- the dashboard's context % uses the `context_length` from `GET /v1/models`;
- the target health check uses `GET /health`;
- the dashboard's GPU column stays empty, because Strata has no `/api/ps`;
- the `Authorization` header is forwarded, so if you start Strata with an API key, set it in the client.
- **Python App** keeps speaking Ollama's native API, so it does not work with Strata.
