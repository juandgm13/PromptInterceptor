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
Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B and Inkling-2-Mini.

Speeds published by Strata for an RTX 3090 24 GB with Qwen3.8-Flash-Next (Strata's `docs/DETAILS.md`).
They are prompt reading / output, in tokens per second, ±20 %. They are a reference, not a guarantee:

| Pack | 32K | 128K | 262K |
|---|---|---|---|
| Q2_0 | ~521 / ~130 | ~495 / ~100 | ~453 / ~85 |
| IQ2_XS | ~451 / ~103 | ~430 / ~85 | ~398 / ~78 |
| IQ3_XXS | ~396 / ~89 | ~378 / ~71 | – |

**RAM decides.** Qwen3.8-Flash-Next needs its experts in RAM plus about 10 GB
(Q2_0's experts take 34 GB, IQ2_XS's 35.5 GB). Qwen4-35B-A3B is a smaller model that is chosen by
**VRAM**: its `.strata` builds are made for a card of 12 GB (Compact, 11.5 GB), 24 GB (Balanced, 22.6 GB)
or 32 GB (Ultra, 28.1 GB), and only its PLE table (11.5 GB, or 21.8 GB at Q8_0 when RAM allows) stays
in RAM (Strata's `terminal/strata_control/qwen4_fit.py`). Below 48 GB of RAM it comes first; above,
it is the faster alternative to the bigger Flash-Next.

| RAM | GPU | Suggestion |
|---|---|---|
| 120 GB or more | any supported GPU, 8 GB or more | `--family unsloth --model UD-Q5_K_XL` (all ~108 GB of experts in RAM, 94.6% same top token as Q8_0); alternative: Qwen4-35B-A3B for the card (below) |
| 100 GB or more | any supported GPU, 8 GB or more | `--family unsloth --model UD-Q4_K_XL` (~88 GB, 93.1%); alternative: Qwen4-35B-A3B |
| 64 GB or more | any supported GPU, 8 GB or more | `--family qwen --model IQ3_S` (ISTA-DASLab's best pack, 87.7%); alternative: Qwen4-35B-A3B |
| 48 GB or more | any supported GPU, 8 GB or more | `--family qwen --model Q2_0` (IQ2_XS also fits with 56 GB or more); alternative: Qwen4-35B-A3B |
| 24-47 GB | 32 GB | `--family qwen4-35b-a3b --model Ultra`; alternative `inkling-2-mini` SQ-20 |
| 24-47 GB | 24 GB | `--family qwen4-35b-a3b --model Balanced`; alternative `inkling-2-mini` SQ-20 (Q2_0 with `--low-ram on` also runs, reading from the SSD, slower) |
| 24-47 GB | 12-16 GB | `--family qwen4-35b-a3b --model Compact`; alternative `inkling-2-mini` SQ-15 / SQ-10 |
| 24-47 GB | less than 12 GB | `inkling-2-mini` SQ-10; alternative Qwen4 Compact (part of its experts in RAM, slower) |
| less than 24 GB | any | `inkling-2-mini` SQ-20 / SQ-15 / SQ-10 for a 24 / 16 / 12 GB card |

Qwen4-35B-A3B for the card: Ultra from 32 GB of VRAM, Balanced from 24 GB, Compact below. Speeds reported to Strata:
Ultra on an RTX 3090 24 GB about 92 tok/s output and 2,065 tok/s prompt reading at 16K; the Unsloth UD-Q4_K_XL build on an
RTX 4070 12 GB about 133 / 4,580.

**RAM decides which pack fits, VRAM decides the speed.** Qwen3.8-Flash-Next keeps its experts in RAM, and the card caches the busiest ones,
so a bigger card is faster but does not lower the RAM needed (Strata's `docs/MODELS.md`).
- **The speeds in this guide were measured on 24 GB cards.** With Q2_0 at 128K, an RTX 3090 24 GB writes about 100 tok/s and an RTX 5060 Ti
  16 GB about 62.
- **8 GB cards work,** noticeably slower (Strata ran it on an RTX 2060 SUPER 8 GB). With 8-15 GB, `strata-check` uses a 64K context to leave
  the card more room for experts.
- **Pictures** are read on the GPU from 24 GB, and on the CPU below that (a few seconds per picture).
- **A supported GPU is required:** an NVIDIA RTX 20-50 or a supported Radeon.

Quality is the share of tokens where the pack picks the same most likely token as Q8_0, from Strata's `docs/QUANTS.md`.
More bits are slower: on a Radeon AI PRO R9700, IQ3_S writes about 75-95 tok/s, UD-Q4_K_XL 63-88 and UD-Q5_K_XL 57-83.
UD-Q6_K_XL (~118 GB) gives the same quality as Q5 and leaves too little for the OS on 128 GB.

To find out what suits your PC, run **`tools\strata\strata-check.bat`**. It installs nothing:
- it checks the requirements;
- it detects your RAM and GPU;
- it suggests a model for its RAM, with a note on what its GPU means for speed (and no suggestion without a supported GPU);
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
- Then it starts the model. To start it again later, use [`strata-launcher.bat`](#starting-it-again-strata-launcherbat) (or the `run-<model>.bat` it leaves in the folder, for this PC only). To update, run `UPDATE.bat`.
- You only need Visual Studio 2022 C++ and the CUDA toolkit when there is no ready-made engine for your GPU.

Check that it answers:

```bat
curl http://127.0.0.1:8081/health
curl http://127.0.0.1:8081/v1/models
```

## Starting it again: `strata-launcher.bat`

`START-HERE.bat` installs and starts the model the first time. After that, start it with
**`tools\strata\strata-launcher.bat`**. It works like a one-click start script for Ollama:
it starts the model for this PC only or for the whole local network, and opens the port in Windows Firewall.

```bat
tools\strata\strata-launcher.bat -StrataDir C:\Strata                   :: local network, port 8081
tools\strata\strata-launcher.bat -StrataDir C:\Strata -Local            :: this PC only
tools\strata\strata-launcher.bat -StrataDir C:\Strata -Model q2_0       :: a given model, no question
tools\strata\strata-launcher.bat -StrataDir C:\Strata -ApiKey KEY       :: clients must send the key
tools\strata\strata-launcher.bat -StrataDir C:\Strata -Port 8082        :: another port
```

### Options

| Option | Default | What it does |
|---|---|---|
| `-StrataDir` | the current folder, `.\Strata`, `C:\Strata`, `%USERPROFILE%\Strata` or `%USERPROFILE%\Documents\Repositories\Strata` | The Strata folder (the one with `START-HERE.bat`). |
| `-Local` | off (network mode) | Listen on `127.0.0.1` only. The firewall is not touched. |
| `-Port` | `8081` | The port Strata listens on. `8080` is refused: it is PromptInterceptor's. |
| `-Model` | asked when several models are installed | The model to start, as in its `run-<model>.bat` name (`-Model q2_0` for `run-q2_0.bat`). |
| `-ApiKey` | none | Clients must send this key (`Authorization: Bearer KEY`). It is hidden in the printed command. |

### What it does, step by step

1. **Finds the installed models.** It looks for the `run-<model>.bat` files that setup writes, in `terminal\` and in the Strata folder.
   - None: it asks you to run `START-HERE.bat` once first.
   - One: it says `Using model: <name>`.
   - Several: it lists them with the date each was set up and asks `Model number [1]`.
     Enter takes 1, the most recently set up; `q` quits; any other answer asks again.
2. **Builds the command.** It uses the same command as that `run-<model>.bat`, with `--host` and `--port` added.
   It leaves out `--open`, so no browser opens.
   The model files, the context and every other setting stay as setup saved them; to change them, run `START-HERE.bat --setup` again.
3. **Opens the firewall** (network mode only). It creates the inbound rule `Strata Server <port>` (TCP) the first time.
   - Windows asks for administrator rights only for this step; the server itself runs as you.
   - If you refuse, the model still starts, but other PCs cannot reach it.
   - Remove the rule with `netsh advfirewall firewall delete rule name="Strata Server 8081"` (as administrator).
4. **Prints the addresses** to use from other PCs, for example `http://192.168.1.24:8081`.
   Without `-ApiKey` it reminds you that anyone on your network can use the model.
5. **Checks the port.**
   - If Strata already answers there, it says so and does not start a second copy.
   - If another program uses the port, it stops and asks you to pick another one with `-Port`.
6. **Starts the server** in the same window. Loading the model can take a few minutes. Close the window, or press Ctrl+C, to stop it.

### Connecting from another PC

In the PromptInterceptor launcher on the other PC:
1. choose **Engine: Strata**;
2. enter the IP the launcher printed as **Host** (port 8081 is implied);
3. if Strata was started with `-ApiKey`, type the key in **API Key** (the field only appears with Strata);
4. click **Check Strata**.

Check from that PC with `curl http://<IP>:8081/health`; it should answer `"status": "ok"`.

With a key, **Check Strata** sends it and saves it as `strata_api_key`. From then on the proxy adds it to every request from this PC that has no key
(see [What changes in the proxy](#what-changes-in-the-proxy-with-backend-strata)), so OpenCode works with its `ollama` provider and no key in `opencode.json`.
A wrong or missing key is reported as "Strata needs an API key (or the key is wrong)".

## A PC without internet: prepare and copy

Once installed, Strata needs no internet to serve the model. It is the installation that needs internet,
so you prepare it on a PC that has a connection and copy it over.

**On the PC with internet** (use the same paths you will have on the other PC; here `C:\Strata`, with an external disk as `E:`):

```bat
cd /d C:\Strata
START-HERE.bat --family qwen --model Q2_0 --context 131072 --data-dir E:\Strata-data --no-start --yes
```

Then bundle Python into the Strata folder, from PromptInterceptor:

```bat
tools\strata\strata-pack-python.bat -StrataDir C:\Strata
```

It builds `C:\Strata\terminal\python` from this PC's Python plus every package setup installed in `terminal\.venv` (NVIDIA's CUDA
libraries included), copies setup's "already installed" stamp, and checks that the bundled Python starts. About 1 GB.
Strata's `START-HERE.bat` uses `terminal\python\python.exe` before `.venv` when it exists, so **the offline PC needs no Python at all**:
not the same version, not the same folder, not the same Windows user name.
On this PC, `START-HERE.bat` now uses the bundled Python too (same packages). Delete `terminal\python` to go back to `.venv`, and run the
script again with `-Force` after a Strata update.

Copy to the disk:
- the whole `C:\Strata` folder: the engine (`terminal\engine`) and the bundled Python (`terminal\python`) are inside it;
- the **NVIDIA driver 580.65 or newer** installer for the GPU of the offline PC.

**On the PC without internet:**

1. Install the NVIDIA driver.
2. Copy the folder to `C:\Strata` and connect the disk as `E:`.
3. Nothing to install for Python. (Without the bundled Python, see [Alternative: Python installed on the offline PC](#alternative-python-installed-on-the-offline-pc).)
4. In `cmd`:

   ```bat
   set PIP_NO_INDEX=1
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

### Alternative: Python installed on the offline PC

If you skipped `strata-pack-python.bat`, the copied `terminal\.venv` needs a Python of the **same minor version** (3.12) on the offline PC.
`terminal\.venv\pyvenv.cfg` names the folder of the Python it was made with (`home = C:\Users\<user>\AppData\Local\Programs\Python\Python312`).
With another Windows user name, that folder does not exist and `START-HERE.bat` finds no Python. Install Python 3.12 (any folder) and run once:

```bat
tools\strata\strata-fix-venv.bat -StrataDir C:\Strata
```

It finds the local Python 3.12, backs up `pyvenv.cfg` to `pyvenv.cfg.bak`, rewrites its `home`, `executable` and `command` lines, and checks
that the environment starts. Add `-Python "C:\path\to\python.exe"` to choose the Python yourself. By hand: edit those three lines.
Do not delete `.venv` to rebuild it: setup also installed NVIDIA's CUDA libraries there, and they cannot be downloaded offline.

## Configure PromptInterceptor and OpenCode

Two different files are involved. Keep them apart:

| File | Who reads it | What it says |
|---|---|---|
| `prompt_interceptor/config.json` | PromptInterceptor | Where the proxy forwards to: `backend`, `target`, `strata_api_key` |
| `opencode.json` (`~/.config/opencode/` or `<work dir>/.opencode/`) | OpenCode | Where OpenCode sends its requests: the proxy (`http://localhost:8080/v1`), never Strata directly |

OpenCode talks to the proxy, and the proxy talks to Strata. So OpenCode's `baseURL` is the proxy's address,
exactly as with Ollama, and only PromptInterceptor's `config.json` knows that Strata is behind it.

### Your existing `ollama` provider also sees Strata's model

OpenCode 2.x lists the models of an Ollama provider by itself, by asking Ollama's `/api/tags` and `/api/show`.
Strata has no such endpoints, so with `backend: "strata"` PromptInterceptor answers them itself, in Ollama's format,
from Strata's `/v1/models` (the model id, its `context_length` as `strata.context_length`, and `tools` / `vision` capabilities).

So the `ollama` provider you already have, pointing at the proxy (`http://localhost:8080/v1`), lists Strata's model with no change to `opencode.json`.
A separate `strata` provider (below) is optional; it is useful to pin OpenCode's `limit.input` / `limit.output` and the API key.
To see those calls in the dashboard, tick **Show model discovery**; the proxy console also prints one line per answer
(`[PromptInterceptor] STRATA GET /api/tags -> 200 (1 model(s))`).

**The provider key must be exactly `ollama`.** OpenCode only auto-discovers models for a provider named `ollama`.
If you rename it (for example to `promptinterceptor`), OpenCode shows only the models written in its `models` block,
and a pinned Ollama model name then fails on Strata. The display `name` can be anything.

### With the launcher (recommended)

Run `python -m prompt_interceptor`:
1. In Step 1 choose **Engine: Strata**. (**Python App** disappears from the AI Client list: it only speaks Ollama's API.)
2. Enter the host `127.0.0.1` (port 8081 is implied) or `IP:PORT`. If Strata requires a key, fill **API Key** (shown only with Strata).
3. Click **Check Strata**, pick the model and launch Open Code.

The launcher saves `config.json` and writes the `strata` provider into `opencode.json` for you, then opens `opencode --model strata/<id>`:
- **Shape:** it writes OpenCode 2.x's shape (`providers` / `settings`) when your file already uses it or the detected OpenCode is 2.0 or newer,
  and 1.x's (`provider` / `options`) otherwise.
- **Merging:** it merges into your file. Your `ollama` provider and anything you added stay as they are.
  A new `strata` entry copies the package key (`npm` or `package`) and the `timeout` / `headerTimeout` / `chunkTimeout` settings from
  your other provider, so a long Strata prompt is not cut by a client timeout.
- **Limits:** the model gets `limit.context`, `limit.input` and `limit.output` from the `context_length` that `/v1/models` reports.
  OpenCode needs `limit.input` to compact the conversation.
- **API key:** with one, it sets `apiKey` in `settings` (or `options`), so OpenCode sends `Authorization: Bearer <key>` and the proxy
  forwards it to Strata. Clearing the field removes it.

### By hand

**1. PromptInterceptor's `prompt_interceptor/config.json`:**

```json
{
  "backend": "strata",
  "target": "http://127.0.0.1:8081",
  "strata_api_key": ""
}
```

`strata_api_key` is only needed when Strata was started with a key. `config.json` is not committed to git.

**2. OpenCode's `opencode.json`** (2.x shape). Add a `strata` provider next to your `ollama` one; both point at the proxy:

```json
{
  "providers": {
    "ollama": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Ollama",
      "settings": { "baseURL": "http://localhost:8080/v1", "timeout": false, "headerTimeout": false, "chunkTimeout": false },
      "models": { "qwen3.8-27b_XS": { "name": "qwen3.8-27b_XS_128k", "limit": { "context": 131000 } } }
    },
    "strata": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Strata",
      "settings": { "baseURL": "http://localhost:8080/v1", "timeout": false, "headerTimeout": false, "chunkTimeout": false },
      "models": {
        "<model id>": { "name": "Qwen3.8-Flash-Next Q2_0", "limit": { "context": 131072, "input": 126976, "output": 16384 } }
      }
    }
  }
}
```

- **`<model id>`:** the `id` that `curl http://127.0.0.1:8081/v1/models` prints.
- **`limit`:** `context` is its `context_length`; `input` is `context - 4096`; `output` is `context / 8`, at least 4096.
  This is what Strata's own OpenCode adapter uses.
- **With an API key:** add `"apiKey": "<key>"` inside `settings`.
- **Choosing the model:** in OpenCode choose `strata/<model id>`. Both providers reach whatever engine PromptInterceptor's `config.json`
  points at, so pick the provider that matches the engine you started.

### What changes in the proxy with `backend: "strata"`

- No `options.num_ctx` is injected, because Strata fixes the context when it starts (`--context`).
- The dashboard's context % uses the `context_length` from `GET /v1/models`.
- The target health check uses `GET /health`.
- The dashboard's GPU column stays empty, because Strata has no `/api/ps`.
- **API key:** a client's own `Authorization` (or `x-api-key`) header is forwarded unchanged.
  A request **from this PC** (a loopback address) without a key gets `Authorization: Bearer <strata_api_key>` added on its way to Strata,
  so OpenCode's `ollama` provider needs no key in `opencode.json`.
  A client **on another PC** that reaches the proxy port must send the key itself; without it Strata answers 401, so its protection holds on the network.
  The added key is only on the outbound request: it is never written to the logs.
  The proxy also uses `strata_api_key` for its own `/v1/models` lookups (models list, context %).
- **Python App** keeps speaking Ollama's native API, so it does not work with Strata.
