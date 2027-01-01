# VideoToText Transcription App 📝

[![CI](https://github.com/marko2212/video-to-text/actions/workflows/ci.yml/badge.svg)](https://github.com/marko2212/video-to-text/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Streamlit web app that transcribes speech to text — using either the **OpenAI audio API** or a **local, offline Whisper model** (`faster-whisper`). It accepts both video files (the audio track is extracted automatically) and audio files directly, and can export subtitles (`.srt`).

![Picking a recording from a folder, leaving its silent tail out with the slider, and transcribing the rest with the local engine](docs/screenshots/demo.gif)

*A made-up meeting whose recorder ran on for eight minutes: the slider leaves the silent tail out, so it is neither sent nor paid for. The waits are sped up.*

## Features ✨

* Upload **video** files in MKV, MP4, MOV, AVI, WebM, M4V, WMV, FLV, MPEG/MPG, 3GP, TS/MTS/M2TS, OGV, or VOB format.
* Upload **audio** files directly in MP3, WAV, M4A, AAC, FLAC, OGG, Opus, WMA, AIFF, or AMR format.
* **Or open them from a folder on this computer** — pick a recording from your recordings folder (OBS, Teams, a phone's folder), newest first, each with its length. Nothing is uploaded or copied, so large recordings work even when memory is short (a browser upload holds the whole file in memory).
* **Several files at once:** drop them all into the uploader and they are transcribed one after another, in the order listed, with the settings chosen once — each goes to History as it finishes, and the page says which file is done, which is being transcribed and which still waits.
* **Also from the command line:** `transcribe`, `estimate`, `latest` and `pending` answer in JSON, so a script or an AI agent (Claude Code) can transcribe a recording and find the text beside it (see [Command line](#command-line-)).
* **A live transcript of a meeting (Windows):** the **Live** tab writes out what is said *while it is said* — what the computer's speakers play (a call in Teams, Zoom or any other app; no bot joins and no virtual cable is needed) and what the microphone hears — through OpenAI's live model. Each paragraph says who spoke, **Me** or **Them**, from which of the two devices was loud. Select the text or copy it whole at any moment, and ask about the meeting so far in a box under it. **Pause** it for a break or for a part of the talk that is not to be written down, and **mark** a moment to find it again afterwards. Two bars show how loud the speakers and the microphone are, so a session that listens to the wrong device is seen at once. A small window on top of the others, one short row with Pause and Stop, shows that it is listening; it opens to the whole transcript (who said what and when, to read back and copy without going to the browser) and is then pulled larger or smaller with the mouse, is left out of screenshots and screen sharing, and is hidden and shown again with a shortcut. The session ends by itself once nothing has been said for ten minutes. Also `live` on the command line, where an AI agent can start it, follow it and be told when it has ended (see [Live transcript](#live-transcript-)).
* **Automatic preparation:** audio from a video is extracted automatically on upload (no manual step); audio files are used as-is.
* **Built-in audio player** to listen to the uploaded/extracted audio before transcribing — including phone recordings (AMR) that browsers cannot play natively; videos and large files get a small MP3 preview so the page stays fast.
* **A picture of the sound, and a slider to leave part of it out:** the loudness of the whole recording is drawn next to the player, so an empty tail — a recording left running for two hours after the meeting ended — or minutes recorded by mistake at the start are plain to see; drag the ends of the slider to send only the part between them. Nothing else is sent or paid for, the times in the transcript stay the recording's own, and screenshots are taken only within that part.
* **Two engines:** the **OpenAI API** (`gpt-4o-transcribe`, `gpt-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1`) or a **local, offline Whisper** model (`faster-whisper`) that runs on your machine — free, private, no API key.
* **Pick the offline model size** in the UI (`tiny` … `large-v3-turbo`, all OpenAI's open-source Whisper); it downloads on first use. An optional **batched** mode makes the offline engine about 1.5× faster on a long recording.
* **Model hints in the dropdowns:** each OpenAI model shows its release year, what it is good at and its price per minute — `gpt-4o-transcribe` (2025) is the more accurate one and, billed per token, usually the cheaper (~$0.004/min measured on real meetings, against `whisper-1`'s fixed $0.006/min). `gpt-transcribe` (2026, $0.0045/min) is OpenAI's successor of all the others, which it retires on 2027-02-26; `gpt-4o-mini-transcribe` is the cheap one (~$0.002/min) and less accurate.
* **Readable transcripts** — time markers and automatic paragraph breaks instead of one wall of text: exact `(M:SS)` with `whisper-1` and the local engine, approximate `(~M:SS)` per paragraph with `gpt-4o-transcribe` (exact too after a local verification pass, see below).
* **On-screen context (video):** optionally pull the frames where the picture changed, have a vision model describe them, and place those notes in the transcript at their time — so slides, diagrams and shared screens are captured, not just speech.
* **AI title (optional):** after each run a chat model names the transcript from its content, in the transcript's own language and script, and History and downloaded files use that name — instead of the file name, or after it; a live transcript gets its title when it is stopped, and older transcripts can be titled from History (see [AI title](#ai-title-)).
* **Optional timestamps & subtitle export** (`.srt`) — with `whisper-1` and with any local model.
* **Flexible API key:** read from `.env` if present, otherwise entered on the **Settings** tab (kept only for the session).
* **Settings on a tab of their own:** what is chosen once and then left alone — the AI title, the Serbian script, everything a live transcript starts with — stands on the **Settings** tab, in the open, with the working files and their clean-up button. Each change is saved as it is made and kept across sessions.
* **Long recordings:** audio is sent in chunks of a few minutes, cut in pauses rather than mid-word, and short enough that the model never runs out of room to write (see [Configuration](#configuration-)).
* **An incomplete answer is noticed, not trusted:** `gpt-4o-transcribe` can return part of a chunk with no error. A chunk whose answer has fewer than three quarters of the words per minute of speech of the rest of the run is sent again in two halves (real chunks that had lost speech came back at 56–68 % of the rest; four chunks in five of ordinary speech are above 85 %) — the first chunk too, once the others are back to compare it with, unless it is simply silent; a chunk with nothing to compare with (a recording of one chunk, or one whose other chunks are nearly silent) is held against slow speech instead, 80 words a minute, and sent again under three quarters of that, with a note that says so (whole answers of one-chunk recordings came back at 82 words a minute of speech or more, answers that had lost all of it at 0–11) — and so is a chunk whose answer **repeats itself** (the model can write one sentence over and over where the rest of the chunk should be; 12 % or more of its eight-word runs repeating an earlier one counts, which ordinary speech never reached on 298 real chunks). Whatever still comes back thin or looped is then **filled from local Whisper**, if the offline backend is installed: that part alone — not the whole recording — is transcribed on this computer (`medium` by default), and the words the OpenAI answer lacked are added where they were spoken, marked `🧩` (see [Parts still incomplete](#parts-still-incomplete-filled-by-local-whisper-)). What even that cannot fill, or everything without the backend, is marked `⚠️` in the transcript, in a warning under the result and in History. Words are counted against the seconds of speech the app measures in each chunk, so a stretch that is mostly silence is not mistaken for lost speech. Every answered chunk leaves a line in `data/logs/app.log` (bounds, size, request time and id, tokens, words per minute of speech, seconds of speech and silence, mean volume, and what was sent: model, response format, language, prompt, chunking strategy), its record is saved with the history entry, and the raw answers of a finished run are kept in `data/runs/<entry id>/` until the entry is deleted — including the first answer of a chunk that was sent again in halves, and each chunk's share of repeated text — so a transcript can be checked and rebuilt afterwards.
* **Verify with local Whisper (optional):** the parts known to be incomplete are filled by the offline engine automatically (above); beyond that, after an OpenAI run, the whole recording can be transcribed by the offline engine too; the two texts are aligned word by word, every paragraph gets the recording's own time, and any stretch the OpenAI answer lacked is added from the local pass, marked `🧩`. Free, but it takes time (see [Verify with local Whisper](#verify-with-local-whisper-)).
* **Paid work is kept:** every finished chunk and screenshot description is saved on disk, so if a run stops — no credit, lost connection, the Stop button — pressing Start again sends only what is missing. A run that stops part-way shows what it has, clearly marked.
* **Clear errors:** a bad key or an empty OpenAI balance is reported in one sentence after one request, not retried and not shown as raw JSON.
* **Serbian in one script (optional):** **Write Serbian in Latin script** on the Settings tab (or `SERBIAN_LATIN=true`) rewrites Serbian Cyrillic in Latin script, in recorded and live transcripts alike, since the models can switch scripts from one stretch to the next.
* Displays the transcription progress (with elapsed time) and the finished transcript, read-only, with a button that copies it. The controls are locked while a run works, so a stray click cannot cancel it; History stays usable.
* Download the transcript as a TXT file (and subtitles as SRT).
* **Persistent history** of past transcriptions stored in a local SQLite database (survives the "Clean temporary files" action).
* Working copies (uploads, extracted audio) are deleted automatically after a day; a button cleans up all temporary working files (`temp/`, `uploads/`) at once.

## Screenshots 📸

The recordings, the transcripts and the older history entries below are made up for the screenshots. The pictures were taken before 2026-12-06, when the settings moved from a sidebar to a **Settings** tab of their own: the page now has four tabs (Transcribe, Live, History, Settings) and no sidebar; the steps themselves look the same.

**1. Choose a recording** — upload a file, or pick one from a folder on this computer: newest first, each with its length, read where it lies. The OpenAI key loads from `.env`, or type it on the Settings tab (or skip it entirely and use the offline engine).

![The recording list of a folder, each recording with its length](docs/screenshots/home.png)

**2. Leave out what you don't need, then transcribe** — the picture of the sound shows where the talking stops; here the slider leaves out the tail of a recording nobody stopped, which is then neither sent nor paid for. Choose OpenAI API (`gpt-4o-transcribe` / `whisper-1`) or a local, offline Whisper model; the transcript appears next to the controls, with how long the run took and what it cost.

![The trim slider over the picture of the sound, the engine choice and the transcript](docs/screenshots/transcribe.png)

**3. Persistent history** — browse, re-download (TXT/SRT), and delete past transcriptions; each entry shows what it took and cost, and with **AI title** on, a title made from its content.

![The transcription history, one entry open](docs/screenshots/history.png)

## Requirements 🛠️

* **Python:** Version 3.12 or higher. The repo pins **3.13** in `.python-version` — the version tested and used day to day — and `uv` fetches it automatically if you don't have it.
* **uv:** Used to manage the virtual environment and dependencies. Install from [the uv docs](https://docs.astral.sh/uv/getting-started/installation/).
* **ffmpeg:** This external tool (with `ffprobe`, which comes with it) **must be installed and accessible** for the application to work. See installation instructions below. (**5.1 or newer** is recommended — older builds still work, but the on-screen context feature falls back to a deprecated flag.)
* **OpenAI API Key (optional):** only needed for the OpenAI engine. The local offline engine needs no key. You might incur costs depending on your OpenAI usage.
* **Python Packages:** Declared in `pyproject.toml` and locked in `uv.lock` — installed via `uv sync` (`uv sync --extra local` for the offline backend; see the note in [Offline mode](#offline-mode-no-api-key-)).

## Installation ⚙️

1. **Clone or Download the Repository:**

    ```bash
    git clone https://github.com/marko2212/video-to-text.git # Or download the ZIP and extract
    cd video-to-text
    ```

2. **Install ffmpeg:** `ffmpeg` must be installed system-wide and accessible via your system's `PATH`.

    * **Windows — one command** (Windows 10/11; no administrator rights needed). In PowerShell or Command Prompt:

        ```powershell
        winget install --id Gyan.FFmpeg.Essentials -e
        ```

        winget puts `ffmpeg` and `ffprobe` on your `PATH`. Then **open a new terminal** and check both:

        ```powershell
        ffmpeg -version
        ffprobe -version
        ```

        A terminal that was already open — and the app, if it was already running — keeps the old `PATH`: close it and start it again. If the app cannot find ffmpeg, it says so in a red box at the top of the page.

    * **Windows — by hand** (if winget is not available):
        1. Go to the official FFmpeg download page: [https://ffmpeg.org/download.html](https://ffmpeg.org/download.html)
        2. Navigate to the Windows builds section (often linked under "Windows EXE Files"). Recommended sources are `gyan.dev` or `BtbN`.
        3. Download one of the builds (e.g., the "essentials" build from gyan.dev is usually sufficient). It will likely be a `.zip` or `.7z` archive.
        4. Extract the downloaded archive. You'll get a folder (e.g., `ffmpeg-6.1.1-essentials_build`).
        5. Move this extracted folder to a permanent location, for example, `C:\ffmpeg`.
        6. **Add FFmpeg to PATH:**
            * Search for "Environment Variables" in the Windows Start Menu and select "Edit the system environment variables".
            * In the System Properties window, click the "Environment Variables..." button.
            * In the "System variables" section (or "User variables" if you prefer), find the `Path` variable, select it, and click "Edit...".
            * Click "New".
            * Enter the **full path to the `bin` folder** inside your ffmpeg directory (e.g., `C:\ffmpeg\bin`).
            * Click "OK" on all open windows to save the changes.
        7. **Verify:** Open a **new** Command Prompt or PowerShell window (important!) and type `ffmpeg -version`, then `ffprobe -version`. If both show version information, you're set (restart the app if it was running).

    * **macOS (using Homebrew):**
        If you don't have Homebrew, install it first from [https://brew.sh/](https://brew.sh/). Then, open Terminal and run:

        ```bash
        brew install ffmpeg
        ```

        Homebrew will handle adding it to your PATH. Verify with `ffmpeg -version`.

    * **Linux (using package manager):**
        Open your terminal and use your distribution's package manager:
        * Debian/Ubuntu: `sudo apt update && sudo apt install ffmpeg`
        * Fedora: `sudo dnf install ffmpeg` (You might need to enable the RPM Fusion repository first if it's not found).
        * Arch Linux: `sudo pacman -S ffmpeg`

        Verify with `ffmpeg -version`.

3. **Install `uv`** (if you don't have it already):
    See the official [uv installation docs](https://docs.astral.sh/uv/getting-started/installation/). On Windows, the one-liner is:

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

    On macOS/Linux:

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

4. **Install Python Dependencies:**
    A single command creates the virtual environment (`.venv/`), fetches a matching Python interpreter if needed, and installs every dependency from `uv.lock`:

    ```bash
    uv sync
    ```

    You do **not** need to manually create or activate a virtual environment — `uv run` (see below) handles that for you. Re-run it any time `pyproject.toml` or `uv.lock` changes — with `--extra local` if you use the offline engine, or simply `make sync`, which keeps it.

5. **Set up Environment Variables (optional):**
    * Only needed for the **OpenAI engine**. Copy `.env.example` to `.env` and write your key after `OPENAI_API_KEY=` (left empty, the app asks for one on its **Settings** tab).
    * You can skip this and either paste the key on the app's **Settings** tab at runtime, or use the **offline engine** (no key at all — see [Offline mode](#offline-mode-no-api-key-)).

## Running the Application 🚀

1. Run the Streamlit application from your terminal:

    ```bash
    uv run streamlit run app.py
    ```

    `uv run` automatically uses the project's `.venv` — no manual activation step needed.

2. Open `http://localhost:8501` in your web browser.

    The app listens on **this machine only** (`.streamlit/config.toml`): transcripts are often confidential and the app has no login, so other devices on your network cannot reach it. To open it to your network on purpose — knowing that anyone who can reach the port can read and delete the whole history — start it with `uv run streamlit run app.py --server.address=0.0.0.0`. Streamlit's anonymous usage statistics are switched off in the same file.

### Quick launch 🖱️

**Windows** — run once to put an app icon on your Desktop:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/create-shortcut.ps1
```

Then **double-click "Video & Audio Transcription"** on your Desktop — it starts the app (console minimized to the taskbar) and opens your browser automatically. To start it from the taskbar, right-click the icon → **Pin to taskbar** (Windows 11: *Show more options* first). The shortcut runs `uv run streamlit run app.py` itself and remembers where `uv.exe` is, so run the script again if you reinstall uv elsewhere. You can also double-click `scripts\run.bat` directly.

**Linux / macOS** — run `bash scripts/run.sh` (or simply `make run`).

## Run with Docker 🐳

Prefer containers? Docker **bundles ffmpeg** and every dependency, so the host needs nothing but Docker itself. (Running without Docker still works — see above — but then **you must install ffmpeg yourself**.)

```bash
docker compose up --build
```

Open `http://localhost:8501`. The port is published on `127.0.0.1` only, for the same reason as above; change it to `"8501:8501"` in `docker-compose.yml` to expose it deliberately. Provide `OPENAI_API_KEY` via a `.env` file or your shell (or just type it on the Settings tab). Transcription history (`data/`) and downloaded offline models (`models/`) persist via volumes.

To bake the **offline Whisper backend** into the image (bigger build):

```bash
INSTALL_LOCAL=true docker compose up --build
```

Docker is **optional** — it sits alongside the local `uv` / `make run` workflow; pick whichever you prefer. Two differences: only `OPENAI_API_KEY` is passed into the container (other `.env` settings are not), and `temp/` is not a volume, so saved parts of an unfinished run are lost when the container is recreated. *From a folder on this computer* is not offered there: the container listens on all interfaces, and the folder source is available only while the app listens on this machine alone.

## Usage 🖱️

Work in the **Transcribe** tab:

1. **Choose the file:** either **Upload a file** — a video (MKV, MP4, etc.) or an audio file (MP3, WAV, etc.); or several at once, which are transcribed one after another (see step 3) — or **From a folder on this computer**: press **Browse…** to choose the recording in Windows' own *Open* window (it opens in the folder you used last, shows only video and audio files, and stays on top of the browser — click into it), or type or paste the full path of the folder, then pick a recording from the list (newest first, only video and audio files, subfolders not included). Each entry starts with the recording's length, e.g. `47:12 · Sprint planning.mkv · 2026-09-30 15:22`; a recording that is still being recorded shows none until the recorder finishes it, and in a folder of more than 200 recordings only the newest 200 show one. Pasting the path of a single recording also works — in Explorer, Shift + right-click it → *Copy as path* — and picks that file. Recordings can live in different folders: each Browse goes wherever the file is. The folder and the choice between the two are remembered. If the chosen recording changes on disk afterwards (it is still being recorded), the page says so and offers **Load it again** rather than dropping the result it shows. The app's own working folders (`temp/`, `uploads/`) are not accepted. A file from the folder is read where it lies: nothing is uploaded or copied into `uploads/`, so use it for **large recordings** — a browser upload is held in memory while it arrives, and a big one can fail when memory runs short. The audio is prepared automatically — a video's audio track is extracted, and audio files are used directly. An audio player appears so you can listen first. Above it sits **Transcribe from – to**, a slider with two ends, and under the slider a picture of the sound: speech shows as tall bars, silence as a thin line. Drag the ends (or focus one and use the arrow keys, a second a press; Page Up/Down, ten seconds) to leave out the start or the end of the recording — a stretch recorded by mistake, or the empty tail of a recording nobody stopped. The part that will be sent stays in the accent colour (blue), the rest turns grey; the player plays only that part; the caption says what is left out ("**0:00 – 1:00:07** is sent: 1:00:07 of 1:15:00; 14:53 left out — not sent, not paid for"), and **Whole recording** puts the slider back. The times in the transcript stay the recording's own, so a transcript that starts at 10:00 still starts with `(10:00)`, and its first line says which part was transcribed. (For video, you can also download the extracted `.wav`.)
2. **Pick the engine & options:** Choose the **engine** — **OpenAI API** (`gpt-4o-transcribe` / `whisper-1`) or **Local (offline)** (pick a model size that downloads on first use). For video, you can tick **"Describe what's on screen"** (see [On-screen context](#on-screen-context-video-) below). Below it, tick **"Include timestamps & generate subtitles (.srt)"** where available (`whisper-1` and any local model). With `gpt-4o-transcribe` and the offline backend installed, you can tick **"Verify with local Whisper"** to have the transcript re-timed by, and filled in from, a local pass after the run (see [Verify with local Whisper](#verify-with-local-whisper-)). Whenever a local pass runs, **"Faster local Whisper (batched, about 1.5×)"** can speed it up; it is off unless ticked (see [Offline mode](#offline-mode-no-api-key-)). For the OpenAI engine, set your key in `.env` or on the **Settings** tab.
3. **Start Transcription:** Click "Start Transcription". Progress is shown part by part, with the elapsed time and, for the OpenAI engine, about how much time is left ("Transcribing part 3 of 11… about 1:30 left" — an estimate from the parts already back, which the page counts down every second until the next part brings a new one; this may take several minutes for long audio). The controls are locked until the run finishes, so a click cannot cancel it by accident; the History tab stays usable (an entry you open meanwhile fills in when the run ends). To cancel it, press **Stop** under Start (the toolbar's Stop does the same). The part already sent to OpenAI is paid for either way, so it is finished and kept: the page says "Stopping — waiting for the request in progress to finish…", and once that part is back — usually within a minute — the controls return with a note of how many parts are saved. **Start** then sends only the rest. A Local run stops within seconds; a video scan that is still running finishes first.
    **Several files at once** make a queue: the uploader lists them in order with a coloured mark for where each stands (green *done*, yellow *transcribing*, *next* in the accent colour, grey *waiting*) and a count such as **2 / 5 done**, the Transcription step says which file it is on (**File 3 of 5**), and the page prepares and shows the first not yet transcribed exactly as it would a single file. One click on **Start** transcribes them one after another with the settings on the page — not in parallel: each file gets its own run and its own History entry as it finishes, and the result panel shows the last one. The slider's stretch applies only to the file shown; the others are sent whole. A file that fails (no credit, a lost connection) stops the queue there: nothing after it is sent, the page shows its error and which files still wait, and **Start** takes that file again and then the rest. **Stop** stops the file in progress after its current part; the rest stay waiting. A file added to the uploader later joins the end of the queue; a file's ✕ removes it. Several uploads are all held in memory together while they arrive, so for big recordings use the folder instead.
4. **View & Download:** The transcript appears on the right, in a box that scrolls (with the mouse over it, the button in its corner copies all of it; it cannot be edited there), showing **how long the run took** and **what it cost** — the tokens OpenAI reported for the transcription and the screenshots, priced at the rates in `config.py` (a `≈` marks an estimate, e.g. when an answer carried no usage) — with download buttons (tinted in the accent colour) for the transcript, **Download transcript (.txt)**, and, when timestamps were enabled, the subtitles, **Download subtitles (.srt)**. The same figure is saved with each history entry; OpenAI's own [Usage page](https://platform.openai.com/usage) stays the authority for billing.
    If a part of the recording came back from `gpt-4o-transcribe` with far fewer words than the rest — the API can answer with part of a chunk and no error — the app has already sent that part again in two halves; whatever still came back thin is kept and marked `⚠️` in the transcript ("This part came back with far fewer words than expected (1 a minute of speech against about 120 in the rest), so speech here may be missing"). The same holds for a part whose answer kept repeating itself ("The model repeated itself here (36% of this part repeats earlier text), so speech here may be missing"). Someone who really reads the same passage twice is treated the same way: one request more, and the halves come back right, and a warning under the result names the stretch. With the offline backend installed, such a part is then transcribed by local Whisper too — that part only — and what the OpenAI answer lacked is added, marked `🧩`; its `⚠️` line becomes a `🔍` line that says so ("Local Whisper (medium) heard 380 words here and added the 312 that the OpenAI answer lacked"), and a note under the result lists what was filled (see [Parts still incomplete](#parts-still-incomplete-filled-by-local-whisper-)). A part where local Whisper heard nothing more keeps its `⚠️`, with what it heard. Listen to that stretch, or run it again with **Verify with local Whisper** ticked.
    If an OpenAI run stops part-way (no credit left, no connection), you see the **partial transcript** instead, ending with a `⚠️` line that says where it stops and why; it is not saved to history. The finished parts are kept on disk, so **Start** again transcribes only the rest — the app says so under the button when it finds saved parts for your file (if the slider was used, parts saved for the whole recording or for another stretch are reused wherever the part boundaries come out the same — leaving the tail out after a run of the whole recording stopped keeps every finished part that lies within the stretch — and the rest is sent).
5. **Clean Up:** working copies clear themselves: each time the page is opened, uploads stored in `uploads/` and the extracted audio (`.wav`) and player files (`.mp3`) in `temp/` that are more than a day old are deleted (never while a transcription is running). Different uploads of the same name are kept side by side (`call.wav`, `call (2).wav`); History shows the name you uploaded. A page still showing such a file prepares it again from its source, and saved parts of an unfinished run are still used. Transcript files (`.txt`, `.srt`) in `temp/` are not touched for now. The **Working files** box on the **Settings** tab shows how much space they take, and its **Clean temporary files** button (tinted red, like every button that deletes something, and asking once before it does) removes all working files from `temp/` and `uploads/` at once, including saved parts of unfinished runs, and empties the uploader and the folder choice; recordings in your own folder are never touched. It is unavailable while a transcription is running — in any tab, or from the [command line](#command-line-) — so it can never delete a live run's saved parts, and while a [live transcript](#live-transcript-) runs. Those saved parts contain transcript text, so they are also deleted automatically after 14 days without use. Your transcription **history is kept** (see below).

In the **History** tab you can browse, re-download (TXT/SRT), and delete past transcriptions (**Delete** stands in the row with the downloads and asks once — **Cancel** or **Yes, delete** — because a deleted entry cannot be brought back), each showing how long it took to produce and what it cost — listed under their AI title when that setting is on, with a button in each entry to make (or remake) its title. An entry whose run had a part that may have lost speech repeats the warning; one that was verified with local Whisper, or whose incomplete parts local Whisper filled, says what the check did. **Search** shows the entries that have every word you type, in any order and whatever its case, in the file name, the title, the model, the date or the transcript itself (so "what was that call where we spoke of the price list" is one word away); **Sort by date** lists them newest first or oldest first. An entry's text is loaded only when you open it, so a long history does not slow the page down. History is stored in a local SQLite database at `data/transcriptions.db`, so it persists across cleanups and restarts. Entries recorded before this was added simply omit the timing.

**A copy of the history:** `make backup` (or `uv run --no-sync python scripts/backup_history.py`) copies the database beside itself as `data/transcriptions.db-backup-<date>-<time>`, checks that the copy is whole and says how many entries it holds. The app may stay open. No copy is ever written over, and the app deletes none. It is on the same disk, so keep one elsewhere as well. To go back to a copy: close the app, move `transcriptions.db` aside together with `transcriptions.db-wal` and `transcriptions.db-shm` if they are there, and give the copy the name `transcriptions.db`.

Beside the database, the app keeps two things that make a transcript checkable afterwards: `data/logs/app.log` (rotated at 5 MB, five files kept) with one line per chunk sent to OpenAI — its bounds and length, the MP3 size, how long the request took, OpenAI's request id, the output tokens, characters, words and words per minute of speech, its seconds of speech and of silence and its mean volume, the request's parameters (`model`, `response_format`, `language`, `prompt`, `chunking_strategy`; `-` for one not sent), and whether it was flagged — and `data/runs/<entry id>/`, the raw answer of every chunk of a finished run (the same files the run saved while it worked), kept until the entry is deleted. When a chunk was sent again in halves, its first answer is kept there too, as `first_answer` (its text and its record) in `chunk_NNN.json` and in the split marker `part_NNN.json`, and the log line that announces the split quotes its first and last 120 characters. A part with less than 30 seconds of speech is never flagged: a rate over a few seconds says nothing. Both hold transcript text, like the database; both are ignored by git.

## Verify with local Whisper 🔍

`gpt-4o-transcribe` returns no times, so its paragraphs are stamped `(~M:SS)` by where they sit in their chunk, assuming an even speaking rate — and that estimate bends by up to a minute around any speech the answer lacks. (If you only want exact times and no local pass, `whisper-1` returns exact segment times natively — pick it instead.)

With the [offline backend](#offline-mode-no-api-key-) installed, tick **"Verify with local Whisper"** under the model (shown for `gpt-4o-transcribe` only) and pick a local model size (`base` by default). After the OpenAI run, the same audio — or the same stretch of it, if the slider was used — is transcribed on this computer, and the two texts are aligned word by word:

* every paragraph whose words the local pass also heard takes the recording's own time, written plain `(M:SS)`; a paragraph the local pass does not know keeps its estimate, moved like its nearest re-timed neighbour, still marked `(~M:SS)`;
* a stretch of at least 25 words that the local pass has and the OpenAI answer lacks is added where it belongs, as paragraphs marked `🧩` — the local model's wording, which is usually a little worse, but it is there;
* the first line of the transcript says what was done ("🔍 Checked against a local Whisper pass (base): 118 of 124 paragraphs carry the recording's own times; 2 stretch(es) with 312 words that the OpenAI answer lacked were added from it"), the same figures show under the result and in History, and the OpenAI text itself is not changed.

It costs no money, only time: `small` ran at about four times real time on a CPU (a 52-minute recording in about 13 minutes); `base` and `tiny` are faster, the bigger models slower. If the local pass fails, the transcript is written with its estimated times and a warning says so. A part the run had marked `⚠️` (see below) that the added text falls in gets the `🔍` line of a filled part instead.

### Parts still incomplete: filled by local Whisper 🧩

You do not have to tick anything for the parts that are known to be incomplete. When an OpenAI run (`gpt-4o-transcribe`, `gpt-transcribe`, `gpt-4o-mini-transcribe`) ends with parts still thin, looped or at the output cap after being sent again in halves, and the [offline backend](#offline-mode-no-api-key-) is installed, the app runs local Whisper over **those parts only** and aligns each with its OpenAI answer, the same way as above:

* the words the answer lacked are added where they were spoken, as `🧩` paragraphs, and the part's paragraphs take the recording's own times; the rest of the transcript is left as it came (for a looped part, its repeats are left out while looking for what is missing, so the loop cannot pass for the speech it replaced; the answer itself is still written as it came);
* the part's `⚠️` line becomes `🔍 (25:05–27:34) This part came back with far fewer words than expected (4 a minute of speech against about 160 in the rest). Local Whisper (medium) heard 380 words here and added the 371 that the OpenAI answer lacked, marked 🧩.`; a part where local Whisper heard nothing more keeps its `⚠️`, with what it heard;
* the transcript's first line, a note under the result and History say what was done ("Local Whisper (medium) filled 2 of 2 part(s) that came back incomplete from OpenAI, in 3:12: 20:00–22:29 (312 words), 25:05–27:34 (371 words), marked 🧩.").

It is free and takes the time of those parts, not of the recording: `medium` ran at about 0.7× the length on a laptop CPU, so a 2:30 half takes under two minutes. The model is loaded only when a part needs it; the first time, `medium` is downloaded (~1.5 GB). If it cannot be loaded or a part cannot be transcribed, the transcript keeps its `⚠️` lines and a warning says why. With **Verify with local Whisper** ticked, the whole recording is checked instead. `LOCAL_FILL=false` in `.env` turns this off, and `LOCAL_FILL_MODEL` picks another model (see [Configuration](#configuration-)); the page and the command line both follow it.

## On-screen context (video) 🖥️

Audio-only transcription misses whatever was *shown* rather than said. Tick **"Describe what's on screen"** when transcribing a video and the app extracts the frames where the picture actually changed, has a vision model describe them, and places those notes in the transcript at their time:

```
🖥️ (0:05) A slide shows the title "Roadmap 2026" with the heading "Phase 1: migration".

(0:12) Moving on to what we have planned for next year.
```

With `whisper-1` or the local engine the speech has exact times, so each note lands exactly where it belongs. `gpt-4o-transcribe` returns no times, so its paragraphs are stamped `(~M:SS)` from where they sit in their chunk — assuming an even speaking rate — and a note goes before the first paragraph that starts after it. That is usually within a minute; use `whisper-1` or the local engine when it has to be exact.

This needs an **OpenAI API key** even when you transcribe with the local offline engine. If OpenAI refuses the key or the account has no credit, a local run goes ahead without the notes (with a warning), while an OpenAI run stops at once — its transcription would be refused the same way. Descriptions are saved as they arrive, so if the run stops, running it again does not pay for them twice; they are deleted once the run succeeds. Screenshots that could not be described are counted in a warning, not dropped silently. Cost is bounded before you start: at most **200 screenshots per video** — about 12 cents on the default model for Full HD video, whose frames cost about 2,500 input tokens each (measured; `low` and `high` detail cost the same on the gpt-5.4 models) — and recordings where little changes on screen use far fewer. Raise or lower that ceiling with `FRAME_MAX_COUNT` in `.env`.

**"Screenshot at least every N seconds"** sets how often the app looks at the screen, even when nothing has changed — 5 to 300 seconds, 30 by default. A change of screen noticed in between is taken too (at most one every 2 seconds), and a look that shows the same picture as the one before is not sent: a screen that never changes costs one screenshot, whatever the interval. A lower value catches short slides and puts their notes closer to when they appeared; it costs more only when the screen really changes more often. Very short clips get a couple of extra samples so they are not represented by a single frame.

Ticking the box shows the settings at once. The caption under the slider gives the **most** the run can describe, and what that costs at the video's own picture size (a 4K screen costs several times what Full HD does). When only part of the recording is transcribed (the **Transcribe from – to** slider), the whole video is still scanned once — the scan is kept and serves any part — but only the screenshots within that part are described and counted:

> At most **124** screenshots (up to $0.07) — one every 30 s of this 1:01:40 video, if each look shows a new picture. A screen that changes faster (scrolling, a video) can add more, up to 200 (up to $0.12). Usually far fewer: a picture that repeats the one before is not described again. The exact number shows during the run.

The real number depends on how many *different* screens the video shows — a 115-minute meeting whose screen hardly changed gave 10. To find them, the run **scans the video once** after Start (about a minute and a half per hour of video) and describes exactly the screens it found. The scan is kept for a day, so another run of the same video does not repeat it.

If one look per interval would give more screenshots than the limit — say every 5 seconds across a 17-minute video — the limit's worth are **spread evenly across the whole video** instead, so you still get coverage from start to finish, at a coarser resolution. The caption says so rather than quietly ignoring your choice:

> At most **200** screenshots (up to $0.12), the limit per video: one every 5 s would give 205 for this 17:00 video, so they are spread evenly over it.

Frames that look alike share one image on disk during the scan; each screenshot that is described is still taken from the video at its own moment, so a note never describes an earlier screen.

Frames that show nothing useful — a face, a blank desktop — are dropped automatically, and near-identical frames are deduplicated. Note that two slides differing only in a word or a number may be treated as duplicates, since the deduplication compares layout rather than text.

## AI title 🏷️

Recordings often arrive with names like `Meeting in General-20260915_140312-Meeting Recording.mp4`. With **AI title** on, a chat model reads each finished transcript and names it in a few words, in the language the speakers use. The setting lives on the **Settings** tab, is set once and kept across sessions (in the history database):

* **Off** (default) — nothing is sent; names stay as they were.
* **Replace the file name** — History and downloads use the title: `Database migration plan.txt`.
* **Add to the end of the file name** — `Meeting in General-20260915_140312-Meeting Recording - Database migration plan.txt`.

With titles on, pick the model under it (`gpt-5.4-nano` by default, `gpt-5.4-mini` for a stronger one; the box is not shown while titles are off). A title costs about $0.004 per hour of recording on nano and about $0.014 on mini, and is counted in the run's cost. It uses your **OpenAI API key** after both engines, so with the setting on, a **Local** run's transcript is sent to OpenAI for its title. If the title cannot be made (no key, no credit, no connection), the transcript is still saved, without one, and a note says why.

**A [live transcript](#live-transcript-) is named when its session ends**, by the same setting and model, whoever started the session and however it ended (Stop on the page or in the small window, a command, by itself after the quiet minutes): the title goes to its History entry a few seconds after the end, and its cost is added to that entry's. From the command line, `live --title` names one session while the setting is off and `live --no-title` leaves one unnamed.

The title is stored beside the original file name, never over it: switching the mode renames earlier titled transcripts too, the original name stays visible in the entry, and **Off** brings the old names back.

**The title keeps to the transcript's script.** The smallest model once gave an English meeting a Chinese title. So the app tells the model which script the transcript is written in (Latin, Cyrillic…), and a title in a script that is not a main one of the transcript (a tenth of its letters — a stray line of Chinese that Whisper sometimes invents in silence does not count) is sent back once to be written again; if the second answer is no better, the transcript is saved without a title and a note says why. A retry sends the transcript again, so it costs as much as the first try (both are counted).

**Older transcripts, or a title you do not like:** open the entry in **History** and press **Make a title** (or **New title**). It uses the model chosen on the Settings tab, and its cost is added to that entry's cost (entries saved before costs were recorded show none). The button appears while the AI title setting is on.

## Offline mode (no API key) 🔒

You can transcribe entirely on your machine with a local Whisper model — free, private, and offline. Install the optional backend:

```bash
uv sync --extra local
```

(or `make sync-local`). **A later plain `uv sync` removes it again**, because `uv sync` installs exactly what it is asked for — add `--extra local` every time, or use `make sync`, which keeps the backend when it is installed. If the **Local (offline)** engine disappears from the app, this is why.

Then in the app choose the **Local (offline)** engine and a model size (`base` is a good default). The model downloads from Hugging Face on first use into `models/` and is cached afterwards. Local transcription runs on the **CPU** by default; if you have a working CUDA setup, set `LOCAL_DEVICE=cuda` in `.env`. The audio never leaves your machine; only [on-screen context](#on-screen-context-video-) and the [AI title](#ai-title-), when turned on, send screenshots or the transcript to OpenAI.

**"Faster local Whisper (batched, about 1.5×)"** is a box under the options, shown whenever a local pass runs (the Local engine, or [Verify with local Whisper](#verify-with-local-whisper-)), and off unless ticked. It cuts the recording at pauses into pieces of up to 30 seconds, has the model write 8 of them at once, and splits each piece back into sentences by its word times. On a laptop CPU with `base`, a 14-minute recording took 37 seconds instead of 62, with every word kept; a short clip gains less. The catch: each piece is written without the text before it and without a second try, so a name can be spelled differently from piece to piece and a garbled piece stays garbled. Try it on a recording you know before relying on it.

## Live transcript 🎙️

For a meeting that is happening now: the text appears while people speak, so you can read back what was just said, select it and paste it into any AI chat, or ask about it on the spot.

**What it listens to.** Whatever this computer's default speakers or headphones play — a call in Teams, Zoom, Meet or any other app, recorded through Windows' own loopback — and the default microphone, for your own voice. No bot joins the call and no virtual audio cable is needed. This part is Windows only and needs one more package:

```bash
uv sync --extra live
```

(or `make sync-live`). Add `--extra local` as well if you use the offline engine: a plain `uv sync` removes both, while `make sync`, `make sync-local` and `make sync-live` keep whichever is installed.

**On the page.** Open the **Live** tab and press **Start** (the tab says so while the session connects). Everything a session starts with is in the tab's own **Settings** box, first on the tab and closed until you open it, and is kept from then on (the Settings tab keeps what holds for the whole app: the key, the AI title, Latin script, the working files). In it: **the pause that ends a paragraph** (1 second unless you change it, 0.5 to 5: raise it when a speaker who stops to think, or somebody dictating, gets a paragraph for every half sentence; the words still appear as they are said, a longer pause only delays the moment a paragraph is final). **Test the sound** beside Start listens for five seconds first and says whether the speakers' sound and the microphone arrive, each with its device's name and its loudness: the commonest way a live transcript goes wrong is silently, because the call plays through another output device than Windows' default one or the microphone is muted. Let the call or a video play, and say something, while it listens: two bars show how loud the speakers and the microphone are at that moment (green once it is loud enough to count as speech), and the seconds left are counted down. Nothing is sent anywhere and it needs no key. Its answer is a line a device, what was heard first: a device that gave sound in green; speakers through which nothing was playing as a note, because that is no fault by itself (nothing arrives from them while nothing plays: play something and test again); a microphone that gave nothing, or is missing, as a warning. Also in the box: the **languages of the meetings** (empty until you set them, and then the model recognises the language itself; name them, for example `sr, en, mk`, when your meetings are always in the same few), **the model's delay** (how long the model waits for more of the sentence before it writes a word; `low` unless you choose another level: the words then come later and, by OpenAI's description, fewer of them are wrong), **Names and terms to recognise** (people, products, clients, systems: what the model would otherwise mishear, separated by commas; all of them are given to the model when a session starts, and the field shows exactly what is given: until you change it, what `LIVE_KEYWORDS` in `.env` names; emptied, none are given), **Also listen to the microphone** (on unless you switch it off; it holds for this page until the page is opened anew), **Mark who speaks**, **Stop after this many quiet minutes**, and what belongs to the small window: **Show a small window while it listens**, **Open the small window when the app starts**, **Mark button in the small window**, **Keep the small window out of screenshots and screen sharing** and **Shortcut that hides and shows the small window** (all described below). The tab says what is set, and how many names are given. Neither the languages nor the delay nor the pause nor the names change the price per minute. **A session that is running keeps what it started with**: a change in the Settings box holds from the next Start, and the running session's line on the tab says so. There are two exceptions. **The pause that ends a paragraph**: its field in the box stays over the running session, and a change there holds from the next pause in the speech on (sentences that come out as paragraphs of their own are seen only while it listens). And **Keep the small window out of screenshots and screen sharing**, which a window that is already there follows within a second. While a session listens, the same **two bars** as in the test show how loud the speakers and the microphone were in the last second, so a call that plays through another device, or a muted microphone, shows as a bar that stays empty. The transcript grows in a box that follows the newest text. **Copy all** over the box copies the whole transcript as it stands, wherever the box is scrolled to; or select in it: a selection stays, and widens, while the text grows. The words still being spoken are shown under the box until their stretch is final. **Stop** ends the session: the transcript stays on the tab with a download button, is kept as `data/live/live <date> <time>.txt`, and gets a History entry (with a title made from what was said, when [AI title](#ai-title-) is on). When the page or the app is opened anew, that last session is one closed line on the tab (when it started, how it ended, its length and cost) that opens to its text and its questions; its transcript is in History either way.

**Pause, and marks.** Beside Stop, **Pause** makes the session hear nothing until **Resume**: for a break, or for a part of the talk that is not to be written down. The session goes on running and keeping time, nothing is sent (or paid for) meanwhile, and the transcript says where it was paused and where it went on (`⏸️ (12:10) Paused: …`, `▶️ (15:42) Listening again.`). What was being said when the pause came still gets its text. A pause is quiet like any other: a session forgotten while paused ends by itself after the quiet minutes below. Pause is also in the small window and on the command line (`live --pause`, `--resume`). **Mark** puts a line into the transcript at this moment (`📌 (12:34) Marked.`), in its place among the paragraphs, so that the moment is found again afterwards; from the command line (`live --mark`) a mark can carry a few words. On the page it is a button in the small window, not on the tab (the small window is what is in sight during a call), and only once you switch on **Mark button in the small window** in the Live tab's Settings box: it is off unless you do, and the window then has Pause, Copy all and Show all. A change there holds from the next session on; `live --mark` marks either way.

Under the transcript, **Ask about the meeting so far** sends your question, the transcript as it stands and your earlier questions to a chat model (`gpt-5.4-mini` by default) and shows the answer; what the answers have cost so far is shown under them. Nothing is sent to that model until you ask, and nothing while the transcript is still empty.

The session is a process of its own: it keeps running when you close the browser tab, **and when the app itself is stopped**, until you press Stop (on the tab, in its small window, or with `live --stop`), until nothing has been said for ten minutes, or until its longest time is reached.

**It stops by itself when the meeting is over.** Once nothing has been said for **ten minutes** the session ends and says why (on the tab, in its window, in its answer). Ten, not two or three: silence is not sent, so waiting costs nothing, while a stop in the middle of a meeting, when somebody shares a screen and everybody reads, loses the rest of it. Set the minutes in the Settings box (**0** means never), with `LIVE_QUIET_STOP_MINUTES` or `--stop-after-quiet`. It counts from the last speech that became text, so a noise the model finds no word in (a door, a keyboard) does not keep a session alive; a video or music with words does. The minutes a lost connection was away are not counted. A session in which nothing at all was heard for that long ends with a hint that it may have listened to the wrong device. Stop it yourself when the meeting is over all the same: until those minutes have passed it still listens to the room.

**A small window shows that it is listening.** For as long as a session runs, whoever started it (the page, a command, an AI agent), a small window stays on top of the others. It is one short row, everything in it at the right: three dots for the window's menu, a red dot, how long it has listened, two thin bars for how loud the two sides are (blue for **Them**, the speakers, and green for **Me**, the microphone, the colours their names have in the transcript; grey while the sound is too quiet to count as speech), **Copy all**, an arrow that opens the transcript, a pause sign (then a triangle to go on), beside it a soft red square to stop, and ✕ in the corner. Rest the mouse on a sign and the window says what it does. A line appears under the row only when there is something to say: in amber two minutes before the session would end for lack of speech, when the connection is away and while the session is paused; that the last words are being finished; how the session ended. The newest words are not in the row: they are in the transcript its button opens. The window is grey and a little see-through, with rounded corners and rounded buttons (Windows 11 rounds the window and draws a thin line around it; on Windows 10 it is square, with a thin frame), and it never takes the keyboard from the window you are typing in. Drag it by the row wherever it is not in the way (it comes back there the next time). After Stop it goes by itself (the one that stands with the app goes back to its row with Start, see below); when a session ended by itself or failed, it stays until you close it, and says why. Switch it off with **Show a small window while it listens** in the Settings box, `LIVE_WINDOW=false` or `--no-window`.

**The arrow drops the whole transcript down under the row**, in a window exactly as wide as the row, so that the row's buttons and ✕ stay where they are and there is no empty room beside them (with no room under it the window is moved, and moved back when it is shut): who said what and when, with the times faint and **Me:** and **Them:** in two colours, so that you can read back without going to the browser. The button itself stays where it is, its arrow now pointing up, so the same click shuts the transcript back to the row; the window remembers which of the two you left it in. The text follows the newest words until you scroll away from them (the mouse wheel over the text, or the thin bar at its side: drag its thumb, or click above or under it for a page), and the words still being spoken stand last, fainter, until they are final. **Copy all**, in the row, copies the whole transcript as it stands, with the transcript open or shut (the copy stays on the clipboard after the window has closed), and **Mark**, once it is switched on, stands left of it; select a part with the mouse and it says **Copy part** and copies that (a drag over the text selects; the window is dragged by its row). **Pull the window larger or smaller with the mouse by any side or corner**, as any window: the sides you do not pull stay where they are, and it gets no smaller than the row and four lines of text. Pulled wider, it grows to the left and stays that wide for the session; the next time it opens it is as high as you left it and as wide as its row again. (The page's settings and the question box stay on the page.)

**The window comes up with the app, with Start in it.** When the app starts, the same small window comes up and stands there while nothing is listened to: the same short row, with **Ready** where the time is and a soft green **Start** where the red square is. One press starts a live transcript with what the Live tab's Settings box keeps (the microphone is listened to), without opening the browser; while the session comes up the row says so, and when nothing started it says why (it uses the key from `.env`; a key typed only into the page's Settings tab is not known to it). It shows every session that runs, whoever started it, so there is one small window, not two. As soon as a session is over, Start is there again, and how the session ended is said under the row for a few seconds (longer while the mouse rests on the window; an end that came by itself, or a failure, until Start or ✕). The window stays as you left it, open or shut, whether a session runs or not: open, the transcript of the session that was just over stays under the row, to read and to copy. While nothing runs, its arrow lists **the last live sessions** that History keeps (when, for how long, the title); a click on one opens its text under the row, **Copy all** copies it, and the first line leads back to the list. The window is a process of its own, like a session: it stays when the app is stopped, and the next start of the app brings it back on the screen. ✕ or the shortcut hides it; **Close the window** in its menu closes it until the app starts again or **Show the small window** on the Live tab is pressed. Switch it off with **Open the small window when the app starts** in the Settings box (on unless you do; Windows only): a window then comes up only with a session.

**Out of screenshots, and away with one shortcut.** Windows leaves the window out of screenshots, recordings and screen sharing (Windows 10 version 2004 and later): the words of the meeting are in it, and whoever shares a screen shows everything on it. To take a picture of the window, switch off **Keep the small window out of screenshots and screen sharing** in the Settings box; a window that is already there follows within a second. **`Ctrl+Shift+Space`** hides the window and shows it again from any program; with a shortcut set, ✕ hides it as well (the session goes on, and the shortcut brings the window back), and a session that ends by itself or fails shows it again to say so. **Show the small window**, beside Stop and Pause on the Live tab (and beside Start while nothing runs), brings it back too, for whoever does not remember the shortcut: a hidden window is shown where it was within a second, and where there is none (closed, or switched off in Settings) one is opened for the running session, which takes a few seconds. Name another shortcut in the Settings box (keys joined by `+`: `ctrl`, `alt`, `shift` and `win` with a letter, a digit, `F1` to `F24`, `space` or `\`; on a keyboard with AltGr avoid `ctrl+alt` with a letter), or empty the field for none: ✕ then closes the window for that session. A new shortcut holds from the next session on, and when another program holds the same keys the window goes without. Rest the mouse on ✕ and the window says which shortcut shows it again, and that the Live tab does.

**The three dots at the row's left end, or a click with the right button anywhere on the row, open a small menu** with what is reached for in the middle of a call: **Keep out of screenshots and screen sharing** and **Mark button** (the same two switches as in the Settings box; the window follows at once, and the page shows what the menu changed), **Hide the window** with its shortcut beside it, and **Reset size and place**. A switch leaves the menu open, so you see that it took; the menu closes at a choice, at a click on the row, at a second click on the dots, or once the mouse has left it for a moment.

While a recording is being transcribed on the page, the session goes on and its file grows, but the tab's view of it stands still and its controls wait for that run. **Clean temporary files** is not offered while a session runs. The tab is offered only where recordings from this computer's folders are: while the app listens on this machine alone.

**What it costs.** OpenAI's `gpt-live-transcribe`, $0.017 per minute of speech sent: about **$1 per hour of talk**. Silence is not sent and costs nothing. The cost shown is the app's own estimate (sound sent × price), because a live session reports no usage. A session stops by itself after four hours (`--max-minutes` on the command line; 0 there means no limit).

**How it works, and its limits.**

* The live model does not decide where a sentence ends; the app does, by loudness. A stretch of speech is closed after a pause of 1 s — or the pause you set on the Live tab, with `LIVE_PARAGRAPH_PAUSE` or `--paragraph-pause` (and, while a session runs, on the tab or with `--change-paragraph-pause`) — (after 0.3 s once it is 15 s long, and at 30 s wherever it stands, whatever the pause, so that its final text is not waited for longer), and its final text is written with the time it began: `(M:SS)` from the start of the session. **A paragraph ends at the pause, not at those 15 seconds:** a stretch that was closed only because it was long is continued by the next one of the same side, when that began before the pause had passed. People in a meeting rarely stop for a whole second, and before this (2026-12-07) three paragraphs in four of a real meeting ended inside a sentence. Somebody who speaks on and on gets a new paragraph where a sentence ends once the paragraph is 30 seconds long (inside a stretch's text if need be; the time of the new paragraph is then reckoned from how far into the text it begins), and at 90 seconds wherever a stretch ends. The words are the model's own: it begins every stretch with a capital letter, also where the sentence goes on. A stretch of one or two words ("Okay.", "Mm-hmm.") does not get a paragraph of its own when its neighbour is within four seconds: it is added to the paragraph before it, or the next stretch is added to it. The model's delay has no part in this: it only moves the moment each word appears. A steady noise (a fan, a hum) is taken for the room within a few seconds and is not sent as speech.
* **Who speaks.** The speakers and the microphone are two devices, so the app knows which of them was loud: a paragraph begins with `Me:` when only the microphone was (your voice), with `Them:` when the speakers were (everybody else in the call, not told apart) and with `Both:` when the two took turns too quickly to separate: `(0:12) Them: …`. A paragraph also ends where the other side takes over, without waiting for a pause, so an answer does not land in the question's paragraph; and a short answer is never added to the other side's paragraph. No model is used for this and it costs nothing. It needs the microphone: no labels with `--no-microphone` or `--from-file`. With loudspeakers instead of headphones the microphone hears the others as well, which is why the speakers decide first. The labels come from loudness alone; switch them off with **Mark who speaks** in the Settings box, `LIVE_WHO=false` or `--no-who`.
* It listens to the output device that was the default when it started: after plugging in or switching headphones, stop and start again.
* **It is a live draft.** For the record of a meeting, transcribe its recording afterwards as usual: that run has the checks for lost speech, the comparison with the offline engine and the saved parts.
* The model takes 58 language codes, Serbian, Macedonian, Croatian and Bosnian among them (`LIVE_LANGUAGES` in `config.py`). How well it hears each of them in a real meeting has not been measured here. In a try on synthetic speech Serbian came back in Latin script by itself; in a real session of one speaker it came back partly in Cyrillic and partly in Latin (**Write Serbian in Latin script** on the Settings tab rewrites the Cyrillic). In that try the words were right; the one error fell where the speaker went from English back to Serbian within one stretch.
* When the connection drops, the session goes on and keeps trying to open it again, for up to ten minutes; the tab says that the connection is away, and the place is marked in the transcript with one `⚠️` line. What is said meanwhile is not transcribed. A stretch of speech whose text never comes back leaves a `⚠️` line with its time as well, so no speech goes missing without a word. OpenAI closes a live session after an hour, so the app opens a new one between two stretches of speech before that.
* **Tell the people in the call.** A tool that listens to the speakers announces nothing to the other side, and in many places transcribing a conversation needs everyone's consent.

## Command line 💻

The same transcription without the page — for scripts and AI agents such as Claude Code. One command per recording; the answer is **one JSON object** on standard output, and progress goes to standard error.

```bash
scripts\v2t.bat transcribe "C:\Meetings\2026-11-05 14-03-25.mkv"
```

On Linux and macOS it is `scripts/v2t.sh`; both work from any folder and use the project's own Python (`.venv`) — not `uv run`, which would sync first and remove the offline engine.

| Command | What it does |
|---|---|
| `transcribe <recording>` | What **Start** does on the page — the same engines, saved parts, checks, cost record and History entry — then puts the text beside the recording as `transcript_<recording name>.txt` (and `.srt` with `--srt`). |
| `estimate <recording>` | The recording's length and what the run asked for would cost. Starts nothing, needs no key. |
| `latest <folder>` | The folder's newest recordings (`--count`, 10 by default), each with its length and its transcript, if it has one. |
| `pending <folder>` | The recordings that have no `transcript_….txt` beside them yet. |
| `history` | History entries, newest first: `row_id`, `recording` (the name History shows), `created_at`, `model`, `title`; no text. `--count` (0 for all), `--name TEXT` for names that contain it. Changes nothing. |
| `rename <old> <new>` | After a recording was renamed or moved (a description added to its name, say), gives its History entries the new name, so History shows what the folder shows. Each argument is a name or a path; a new path must exist. Every entry with the old name changes (a recording transcribed twice has two), unless `--id ROW` names some; `--dry-run` only says which. The transcript, title, cost and saved parts stay as they are, and no file is touched. A [live transcript](#live-transcript-) has no recording: its entry is named after its own `.txt` file and is renamed the same way, from that name to another `.txt` name (`rename "live 2026-12-06 09-00-00.txt" "C:\Meetings\live 2026-12-06 09-00-00 - budget.txt"`); given the file's new path, the Live tab's last session follows it there. |
| `live` | A [live transcript](#live-transcript-): listens to this computer's sound and writes out what is said until `live --stop` (from another terminal) or Ctrl+C. Each finished stretch of speech goes to the transcript file and to standard error as it is written (on standard error each with its own time, also where the file adds it to the paragraph before it). `live --status` says whether a session is running and where its text is. **`live --detach`** starts the session as a process of its own and returns as soon as it is up (`started`), so it outlives the terminal or the agent that started it; **`live --wait`** returns when the running session has ended, with its result (the same answer the session's own command gives), and `live --stop --wait` asks it to finish first; **`live --check`** listens for five seconds and says what the speakers and the microphone give (`checked`), sending nothing. While a session runs, **`live --pause`** makes it hear nothing until **`live --resume`** (`paused`, `resumed`; each returns once the session says so), **`live --mark [TEXT]`** puts a line into its transcript at this moment, with those words beside it if any are given (`marked`), and **`live --change-paragraph-pause SECONDS`** makes it end its paragraphs after that long a pause from then on (`changed`). Options: `--language CODE` and `--keyword TERM` (repeat for several; `--any-language` and `--no-keywords` leave out what is set; without `--keyword` the session takes the names kept in the page's Settings box, else `LIVE_KEYWORDS`), `--prompt TEXT`, `--delay minimal\|low\|medium\|high\|xhigh`, `--who` / `--no-who` (mark who speaks, or not), `--paragraph-pause SECONDS` (the pause in the speech that ends a paragraph, 0.5 to 5), `--stop-after-quiet MINUTES` (end the session once nothing has been said for that long; 0: never), `--window` / `--no-window` (the small window with Stop), `--title` / `--no-title` (ask for an [AI title](#ai-title-) when the session ends, or not; by default the setting chosen on the page), `--no-microphone`, `--out FILE`, `--max-minutes N` (0: no limit), `--no-history`, `--quiet` (the paragraphs are not repeated on standard error), and `--from-file RECORDING`, which plays a recording at real speed instead of listening (to try it on known audio). Without `--language`, `--delay`, `--who`, `--paragraph-pause`, `--stop-after-quiet` or `--window` the session takes what Settings on the page keep, then `.env`, then the app's own (any language, `low`, on, 1 second, 10 minutes, on). |

Options of `transcribe` (the first five also apply to `estimate`):

* `--engine openai|local` and `--model` — `gpt-4o-transcribe` by default (also `gpt-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1`); `--engine local` is free and needs no key (`base` by default).
* `--from`, `--to` — leave out the start or the end (`90`, `1:30` or `1:02:03`).
* `--screens`, `--screens-every SECONDS`, `--screens-model` — [on-screen context](#on-screen-context-video-) for a video.
* `--srt` — subtitles too (`whisper-1` or the local engine); `--verify [MODEL]` — [verify with local Whisper](#verify-with-local-whisper-); `--batched` — the faster local pass.
* `--title` / `--no-title` — the [AI title](#ai-title-), stored with the History entry; by default the setting chosen on the page. The file name stays `transcript_<recording name>`.
* `--out-dir FOLDER` — another folder for the transcript; `--overwrite` — replace a transcript that is already there (otherwise it is left alone).
* `--max-cost USD`, `--yes` — **a paid run estimated above $1 is not started** until it is repeated with `--yes` (or a higher `--max-cost`): the page waits for a click before anything is sent to OpenAI, and a command has no click. The estimate is on the high side (OpenAI's per-minute figure). A recording that does not say its length needs `--yes` too; a local run never asks.

| `status` | Exit code | Meaning |
|---|---|---|
| `done` | 0 | Transcribed; `transcript` (and `srt`) say where, with `row_id`, `cost_usd`, `elapsed_seconds`, `title` and any `notices` (a part that may still lack speech, what local Whisper filled in, what the verification did). |
| `failed` | 1 | Nothing was saved; `message` says why. |
| `partial` | 3 | An OpenAI run stopped part-way (no credit, no connection). Run the same command again: only the rest is sent. The partial text is at `partial_transcript`, not beside the recording. |
| `exists`, `needs_confirmation` | 4 | Not started: the recording already has a transcript, or the estimate is over the limit. |
| `listed`, `renamed`, `dry_run` | 0 | `latest`, `pending` and `history` answer `listed`; `rename` answers `renamed` (or `dry_run`) with `from`, `to` and the `entries` it changed. |
| `not_found` | 4 | `rename` found no History entry with the old name; nothing changed. |
| `stopped` | 0 | A `live` session ended because it was told to, heard no speech for its quiet minutes, or reached `--max-minutes` (`done` when its `--from-file` recording ended); `message` says which when it ended by itself. With `transcript` (null when nothing was said), `languages`, `delay`, `who`, `paragraph_pause` (the one it ended with), `seconds`, `seconds_sent`, `paragraphs`, `cost_usd` (an estimate), `row_id`, `title` (null unless the AI title was asked for and made) and `notices` (why there is no title, when one was asked for). A `live` session that `failed` (1) still names the `transcript` with its text up to there. `live --wait` gives the same answer; for a session that was ended from outside it is `failed`, with a `message` that says so. |
| `started` | 0 | `live --detach`: the session runs as a process of its own; `session` describes it. |
| `checked` | 0 | `live --check`: `speakers` and `microphone` (null when it was left out or none was found), each with its `device`, `heard` (it gave sound loud enough to count as speech), `loud_seconds`, `peak_rms` and `peak_dbfs`; `parts` says the same in words, device by device, what was heard first (each with its `side`, a `level` — `ok`, `note` or `problem` — and a `message`), and `message` is those sentences in one. Silent speakers are a `note`, not a `problem`: nothing arrives from them while nothing plays. While it listens the check also writes how it stands into `temp/live/check.json` (the seconds `left` and the `levels`), and its answer at the end: that is what the page's **Test the sound** shows. |
| `paused`, `resumed`, `marked`, `changed` | 0 | `live --pause`, `live --resume`, `live --mark` and `live --change-paragraph-pause` (which also names the new `paragraph_pause`); `session` describes the running session. For all but `marked`, `message` is null once the session has said so, and says that it has not yet when it took longer than three seconds. |
| `running`, `idle`, `stop_requested` | 0 | `live --status` and `live --stop`; `session` describes the running session, or the last one: its state (`starting` while it connects, then `running`), `connected` (false while a lost connection is being opened again), `paused` (true while it was asked to hear nothing), `paragraph_pause`, `levels` (how loud each device was at its loudest in the last second, in dBFS, under `speakers` and `microphone`, or `recording` for `--from-file`; a value of null is no sound at all, about -44 and above counts as speech; the whole of it is null while the session does not listen), its transcript file, the last paragraph and the words not final yet, `quiet_seconds` (how long nothing has been said) and `quiet_stop_minutes` (after how many such minutes it ends by itself; 0: never). `live --wait` that was interrupted answers `running` with exit code 3. |
| `already_running`, `not_running` | 4 | `live` while a session runs (one at a time on a computer); `live --stop`, `--pause`, `--resume`, `--mark` or `--change-paragraph-pause` with no session running; and `idle` from `live --wait` when no session has ever run. |

A command writes to the same History, log and saved parts as the page, so the page shows its runs, and while a command is transcribing or a live transcript runs, the page's **Clean temporary files** waits. Standard error carries the log's line per part (`Part 003 (10:02–15:04, 302.0 s, …) answered in …: … words, … words/min of speech; sound: … s speech, … s silence, mean … dBFS; sent model=…, response_format=…, language=-, prompt=-, chunking_strategy=-; request req_…`) and, for a part sent again, a warning that quotes the start and end of its first answer. The OpenAI key comes from `.env` (a key typed on the Settings tab lives only in that browser session).

### From Claude Code 🤖

The repository carries a Claude Code skill, `.claude/skills/video-to-text/SKILL.md`: how to find a recording, say what it will cost, run the command, check that no speech was lost and report what was said, and how to start, read and stop a live transcript. Open Claude Code in the clone and ask it to transcribe a recording. To have the skill in every folder, copy that folder to `~/.claude/skills/` and put the clone's path into the two calls at its top. It knows the app only; where your recordings appear and where they go belongs in a personal skill of your own, which can send Claude to this one for the commands.

## Configuration 🔑

* **OpenAI API Key (for the OpenAI engine, on-screen context, the AI title and the live transcript):** set it in the `.env` file as `OPENAI_API_KEY`, **or** type it on the **Settings** tab at runtime (kept only for the session, never written to disk). The local offline engine needs no key.
* **`.env` and the environment:** the file is the one in the app's own folder, wherever the app is started from. A variable set in the environment (with a value) is used instead of the file's line, so one run can be given its own `DATA_DIR`; an empty one counts as not set. Only the app's own settings are read from `.env`: what a library reads for itself (`OPENAI_BASE_URL`, `HF_TOKEN`, a proxy) goes into the environment.
* **Optional `.env` overrides:**
    * `LOCAL_DEVICE` (`cpu`/`cuda`) and `WHISPER_MODEL_DIR` (model cache location) for the local engine.
    * `FRAME_MAX_COUNT` — screenshot ceiling for on-screen context (default 200).
    * `SEGMENT_DURATION_MINUTES` — chunk length sent to OpenAI, 1–15 minutes, for every model. By default it is **5 minutes for `gpt-4o-transcribe`**, whose answers stop at about 2,000 tokens — dense speech reaches that in well under 10 minutes, and the rest of the chunk used to be silently lost — and 10 for `whisper-1`. If an answer still comes back at that limit, the chunk is split once and both halves are transcribed again; a half that hits the limit again is kept and marked `⚠️` in the transcript. The same happens to a chunk whose answer has fewer than three quarters of the words per minute of speech of the run's earlier chunks (their median; `THIN_CHUNK_SHARE` in `config.py`, 0.75 — it was a half until two chunks that had lost speech came back at 0.56 and 0.68): the API can answer with part of a chunk and no error. Speech can go missing above that bar too, which only a [whole-recording check](#verify-with-local-whisper-) finds. The price follows the audio length (per minute for `whisper-1`, audio tokens for `gpt-4o-transcribe`), so chunk length does not change it.
    * `THIN_RETRY_AUTO_CHUNKING` — off by default; an experiment. Set `true` and a thin chunk of `gpt-4o-transcribe` is first sent once more whole with OpenAI's `chunking_strategy="auto"` (the server's voice-activity chunking): if that answer is no longer thin it is kept, otherwise the chunk is split as usual. The log says how many words each answer had. One more paid request per thin chunk.
    * `LOCAL_FILL` and `LOCAL_FILL_MODEL` — on and `medium` by default: after an OpenAI run, the parts still incomplete are transcribed by local Whisper, those parts only, and what the answer lacked is added (see [Parts still incomplete](#parts-still-incomplete-filled-by-local-whisper-)). Needs the offline backend; `LOCAL_FILL=false` leaves them marked `⚠️`. `LOCAL_FILL_MODEL` takes a local model's name (`tiny` … `large-v3-turbo`); any other value stops the app with a message.
    * `LOG_DIR` — where the application log is written (`app.log`, rotated at 5 MB, five files kept); `data/logs` by default, so it lives with the history.
    * `SERBIAN_LATIN` — off by default, so transcripts keep the script the model returned (it may switch between Latin and Cyrillic from chunk to chunk). Set `true` to rewrite Serbian Cyrillic in Latin script; only text recognisable as Serbian (by letters such as ђ, ћ, џ, љ, њ, ј) is touched — but that includes Macedonian, which would come out in *Serbian* Latin, so leave it off if you transcribe Macedonian. The same switch is on the **Settings** tab (**Write Serbian in Latin script**), and what is chosen there is used instead of this line, for recordings and live transcripts made from then on. Saved transcripts can be converted once with `uv run python scripts/serbian_latin_backfill.py` (reports what it would change) and then `--apply` (backs up the database first).
    * `LIVE_LANGUAGES`, `LIVE_DELAY`, `LIVE_WHO`, `LIVE_KEYWORDS`, `LIVE_PROMPT` — for the [live transcript](#live-transcript-): the languages spoken (codes separated by commas, for example `sr,en,mk`; not set, or `any`, the model recognises them itself), how long the model waits before it writes a word (`minimal`, `low` — the default —, `medium`, `high`, `xhigh`: later text, fewer wrong words), `false` to leave out the `Me:` / `Them:` labels, names and terms the model should know (separated by commas), and a sentence about your meetings. `LIVE_PARAGRAPH_PAUSE` — the pause in the speech that ends a paragraph, in seconds (`1`; 0.5 to 5). `LIVE_QUIET_STOP_MINUTES` — a session ends by itself after that many minutes without speech (`10`; `0` for never); `LIVE_WINDOW=false` — no small window while it listens. All but the sentence are also on the page, in the **Live** tab's **Settings** box, and what is chosen there is used instead of these, by the page and by the command line alike. An emptied languages field on the page means any language, and an emptied names field no names, whatever is set here.
    * `ALLOW_LOCAL_FILES` — on by default: the page can list and read recordings from any folder of the computer it runs on. It is offered only while the app listens on this machine alone (`server.address` is `localhost`, as in `.streamlit/config.toml`); started with `--server.address=0.0.0.0` (and in Docker) only the uploader is offered. Set `false` to turn it off everywhere.

## Troubleshooting ⚠️

* **"ffmpeg … was not found"** (a red box at the top of the page), **or `Couldn't find ffmpeg` in the console:** This is the most common issue. Install ffmpeg as in **Installation**, step 2 — on Windows, `winget install --id Gyan.FFmpeg.Essentials -e` — then **close the app and start it again**: a running app keeps the `PATH` it was started with. If you installed it by hand, make sure the **`bin` folder** is on your `PATH`. Verify with `ffmpeg -version` and `ffprobe -version` in a new terminal.
* **"OpenAI rejected the API key":** check `OPENAI_API_KEY` in `.env` (in the app's own folder) or the key on the Settings tab. A key set as an environment variable of the computer is used before the one in `.env`.
* **"OpenAI credit exhausted":** the account has no prepaid balance left. Add credit at [platform.openai.com/settings/organization/billing](https://platform.openai.com/settings/organization/billing) — for the organization and project the key belongs to — or switch to the **Local (offline)** engine. A new balance can take a few minutes to reach the API.
* **"Stopped after part N of M":** see step 4 under Usage — press Start again and only the missing parts are sent.
* **A large upload fails** (the file turns red in the uploader; the terminal shows `MemoryError` and `Invalid multipart/form-data`): the computer ran short of memory while the browser sent the file — the app holds an upload in memory, briefly several times over (and several files at once all together). Choose **From a folder on this computer** instead, which reads the file from disk; or remove the previous file from the uploader (its ✕), close some browser tabs, and try again.
* **The Local (offline) engine is missing:** the backend is not installed (or a plain `uv sync` removed it) — run `make sync-local`.

## Development 🧑‍💻

Common tasks are available as Makefile targets (run `make` for the full list):

* `make run` — start the app
* `make sync` — install dependencies from `uv.lock`, keeping the offline engine if it is installed (`make sync-local` adds it)
* `make test` — run the pytest suite
* `make check` — lint + format check + tests (the same gate as CI)
* `make lint` / `make format` — ruff
* `make backup` — copy the history database beside itself and check the copy (details and how to go back to one: **Usage**)

To retake the [screenshots](#screenshots-) and the demo GIF after a change to the page, run `scripts\dev\readme-screenshots\run.ps1` (Windows): it makes up recordings, runs a copy of the app that never touches your own history or files, and replaces the images in `docs/screenshots` — see [its README](scripts/dev/readme-screenshots/README.md).

To look at the live transcript's small window without a meeting, run `uv run --no-sync python scripts/dev/live-window/try_window.py --out <folder>` (Windows): a made-up session in a folder of its own, the real window walked through its states (the row, the open transcript, the menu, a hint, pulled wider and back), a picture of each and how wide the window and its row were. With `--stay` it walks the window that stands with the app instead: the row with Start, the last sessions, a press on Start, the session's end and the row with Start again.

Continuous integration (`.github/workflows/ci.yml`) runs these checks on every push and pull request.

Project documentation — architecture, the reasoning behind each design decision, and a dated changelog — lives in [`docs/PROJECT.md`](docs/PROJECT.md).

## Author 👨‍💻

* Marko A

---
