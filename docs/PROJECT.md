# Video & Audio Transcription — project documentation

Living documentation: goal, architecture, **decisions with the reasons behind them**,
current state, next steps, and a dated journal.

## 1. Goal

A Streamlit app that turns **speech into text**. It accepts **video** (the audio track
is extracted with ffmpeg) and **audio** files, and transcribes them two ways:

- **OpenAI API** — `gpt-4o-transcribe` (more accurate) or `whisper-1` (returns timestamps)
- **Local (offline)** — a `faster-whisper` model on your own machine: **free, private,
  no internet and no API key**

Output: a readable **transcript with timestamps** (plus optional `.srt` subtitles), with
**persistent history** in SQLite.

Since 2026-12-04 it also writes a **live transcript**: the sound of a meeting that is
happening now (what the computer's speakers play, and its microphone) goes to OpenAI's
live model, and the text grows in a file and on the page while people speak, to be read,
copied whole, or asked about (§3 Live transcript).

**Real-world use:** work meetings, phone calls and interviews — `.mkv` screen recordings,
`.amr` phone recordings, long multi-speaker sessions.

### Document map
- **[PROJECT.md](PROJECT.md)** (this file) — living docs: goal, decisions, done, next, journal
- **[../README.md](../README.md)** — public docs: install, usage, offline mode, Docker, screenshots
- **[../CLAUDE.md](../CLAUDE.md)** — rules for working in this repo (conventions, commands, invariants)
- **[screenshots/](screenshots/)** — UI images used by the README
- **[live-assistant-research-2026-12-04.md](live-assistant-research-2026-12-04.md)** — research
  for a live transcript mode (a transcript during the meeting, "a Cluely of our own"): the
  market, the building blocks, measurements on the owner's laptop, a recommendation
- **[live-features-research-2026-12-05.md](live-features-research-2026-12-05.md)** — the
  second research, about functions: what Cluely, Claude, the open assistants and the
  notetakers do beyond the transcript, what their users say, and which of it is worth
  taking here (its §3 is the list of candidates the owner chooses from; A1 to A5 of it
  are built since the night of 2026-12-05)
- **[live-mode-spec.md](live-mode-spec.md)** — the plan, the specification and the **running
  state** of the live transcript mode being built since 2026-12-04 (its "Status" says what
  is done and what is next). Read it before any work on that mode

---

## 2. Technology and architecture

**Stack:** Python **3.12+** · Streamlit 1.56 · OpenAI SDK · `faster-whisper` (optional) ·
pydub + **ffmpeg** · Pydantic Settings · SQLite · **uv** (dependencies) · **ruff**
(lint + format) · pytest · GitHub Actions.

### Modules (thin UI, logic extracted)
| File | Role |
|---|---|
| `app.py` | **UI only** — render functions, tabs, sidebar, the two-step run (request → locked page → job), several uploads as a queue of such jobs, one after another. No ffmpeg/IO logic inline; the run itself is `runs.run`. |
| `runs.py` | **One run, from a prepared recording to a saved history row** — on-screen context, the engine, the AI title, the cost, the row, then the discard of the saved parts — shared by the page and the command line; its results are left in a sink, one at a time (§3 Command line). Also the pre-run cost estimate and where a transcript goes beside its recording. Streamlit-free |
| `cli.py` | **The command line** (`transcribe`, `estimate`, `latest`, `pending`, `history`, `rename`, `live`): arguments in, one JSON object out, progress on stderr; it checks what was asked and calls `runs.run` (or `live.run`). For `live` also: a session started apart (`--detach`), waited for (`--wait`), the test of the sound (`--check`), and the small window opened beside the session |
| `live.py` | **The live transcript**, Streamlit-free: the pause detector (turns of speech by loudness, and whose each turn is: the microphone's or the speakers'), what a session starts with (`chosen_settings`: the page's Settings, `.env`, the app's own), the capture of speakers and microphone (WASAPI loopback, the optional `live` extra) and a recording played at real speed, the session with OpenAI's live model over a WebSocket, the transcript writer (paragraphs in the order spoken), the lock, status and stop files another process sees a session through, `run()` (which also ends a session after its quiet minutes), starting a session as its own process (`start_detached`, for the page and for `live --detach`) and reading that process's answer, the test of the sound (`check_sound`, and `check_process` for the page), and its History row (§3 Live transcript) |
| `live_window.py` | **The small window of a running live session**: a process of its own that reads the session's status once a second and shows one short row (three dots, a dot, the time, how loud the sides are, Copy all, an arrow, pause, stop and ✕, all at the right; a menu at the dots or at a click with the right button), with the whole transcript under it once the arrow is clicked, as wide as the row (pulled wider it grows to the left for that session; the next time only its height comes back); on top of other windows, left out of screen capture, never taking the keyboard. `show(pid)` brings a session's window back from another process (the Live tab's button): a window that lives holds a lock and is asked through a file, a missing one is started; since 2026-12-29 one such window **stands with the app** (`--stay`, `stand()`, `with_the_app()`): the row with Start while nothing runs (`ready()`), every session shown in it, the last live sessions of History under its arrow; `view()` decides what is shown from a status and is what the tests look at (`brief` and `shows_line` say what of it the row carries); Tk from the standard library, Streamlit-free (§3 Live transcript) |
| `ask.py` | One chat request that answers a question from a transcript as it stands (the Live tab's question box); returns the text and a usage record. Streamlit-free |
| `config.py` | **Pydantic Settings + every constant** (single source of truth): formats, models, paths, limits |
| `audio.py` | ffmpeg helpers: `save_uploaded_file`, `to_wav` (mono 16 kHz), `to_preview` (small MP3 for the player) — UI-agnostic |
| `recordings.py` | Recordings picked from a folder on this computer instead of uploaded: reading a pasted folder or file path, listing media newest first, their lengths (ffprobe, cached per version), stable list labels, a file's identity — UI-agnostic |
| `frames.py` | One-pass video scan (scene changes + 5 s grid, dHash), selection from the scan, single-frame extraction |
| `vision.py` | Describes those frames with a vision model (cached per frame); cost estimates for the UI |
| `transcribe.py` | Pipeline: `transcribe_openai` (chunked, checkpointed, the output-cap and thin-answer guards, one log line and one record per answered chunk, the local fill of the parts still incomplete, the optional local cross-check) and `transcribe_local` (optionally batched, split back into sentences by word times); transcript rendering |
| `align.py` | The cross-check: aligns the API text with a local pass word by word (`difflib`), re-times paragraphs, finds the stretches the API answer lacks; pure functions |
| `openai_api.py` | The OpenAI client (retry/timeout policy) and SDK errors → short app errors |
| `checkpoints.py` | On-disk results of paid requests, keyed by content hash, so failed runs resume; the parts of a finished run kept in `data/runs/<row id>/`; also the age-based clean-ups of `temp/` and `uploads/` and the space they take; a locked marker file per run, so a run in another process (the command line) counts as one in progress |
| `serbian.py` | Serbian Cyrillic → Latin transliteration (pure functions; opt-in) |
| `titles.py` | AI title of a finished transcript: the chat request (with the transcript's script named, and one retry for a title in a foreign script), cleaning the answer into a safe file name, how a title is shown per mode |
| `usage.py` | Per-request token and cost records (transcription, vision, title, answer), totals, USD formatting; pure functions |
| `db.py` | SQLite history (`data/transcriptions.db`), the preferences stored with it, and a checked copy of both (`backup`) |
| `exceptions.py` | Domain exceptions (`AppError` → `AudioProcessingError`, `TranscriptionError` → `IncompleteTranscriptionError`, `VisualContextError`, `TitleError`, `AnswerError`, `LiveError`, `OpenAIAccountError`) |
| `logger.py` | `get_logger()` — stdlib logging (never `print()`); `enable_file_log()` — the rotating `data/logs/app.log`, keys blanked |
| `scripts/` | Launchers: `run.bat` (Windows), `run.sh` (Linux/macOS), `create-shortcut.ps1`, `v2t.bat` / `v2t.sh` (the command line, from any folder); `backup_history.py` (what `make backup` runs); one-off `serbian_latin_backfill.py` |
| `.claude/skills/video-to-text/` | The Claude Code skill for the command line: the flow and the rules an agent follows, the app's part only (§3 Command line, last bullet) |
| `tests/` | pytest — pure functions, SQLite, the pipeline with a fake client, headless UI (AppTest); no network, no ffmpeg |

### Data flow
```
upload (identified by file_id, saved to uploads/) — several at once form a queue: the
  first not yet transcribed is prepared and run, and the next one once it has finished
  OR a recording from a folder on this computer (path + size + mtime; read in place)
       → (video? ffmpeg to_wav mono-16k : use the file as-is)
       → audio player (MP3 preview for video, AMR/WMA/AIFF and files > 25 MB)
       → pick engine + model  [+ optional on-screen context, video only]
       → Start: request stored, page redrawn with every control locked, job runs
       → (on-screen context: one ffmpeg scan per video (temp/scan-<hash>) →
          select_from_scan for the slider → a frame whose JPEG is shared is taken
          from the video again at its own time → vision model, each description
          cached under temp/checkpoints/)
       → OpenAI (5-min chunks for gpt-4o, 10 for whisper-1, cut in pauses; each
          chunk checkpointed; an answer at the output cap, or with far fewer words
          per minute than the run's median, is split and redone once; one line per
          answered chunk in data/logs/app.log and one record in the history row)
          OR  local (whole file at once)
       → (parts still thin, looped or capped after that, with the offline backend and
          LOCAL_FILL on: those parts alone through local Whisper (medium), each
          aligned with its own answer → what it lacked added as 🧩 paragraphs, its
          ⚠️ line turned into a 🔍 line)
       → (Verify with local Whisper, if ticked, instead: the same audio through the local
          engine, the two texts aligned word by word → paragraphs re-timed, missing
          stretches added as 🧩 paragraphs)
       → rendering: (M:SS) or (~M:SS) + paragraphs, on-screen notes placed by time,
          Serbian Cyrillic → Latin only with SERBIAN_LATIN=true → .txt (+ .srt if requested)
       → (AI title, if on: a chat model names the finished transcript — after either
          engine; a title in a script the transcript never uses is sent back once;
          a failure only warns. History can title a saved row later.)
       → write to SQLite history (a partial run is shown, marked, and not saved); the
          run's chunk files are copied to data/runs/<row id>/ before they are discarded
```

From the command line (`cli.py transcribe <recording>`) the flow is the same from the engine on:
the recording is read where it lies, the run is the same `runs.run`, and the finished
transcript is copied beside the recording as `transcript_<its name>.txt`.

The live transcript is a second, separate flow (`cli.py live`, or Start on the Live tab,
which starts that same command as a process of its own):
```
speakers (WASAPI loopback) + microphone, mixed    OR   a recording through ffmpeg -re
       → mono 16-bit PCM at 24 kHz, in 200 ms pieces (the mix still says what each of
          the two devices gave)
       → pause detector: loud frames open a turn (with 400 ms from before it), quiet is
          held back; 1 s of quiet (0.3 s after 15 s; 30 s at most) ends the turn, and so
          does the other side alone for 0.3 s; each turn is the microphone's ("me"), the
          speakers' ("them") or both
       → one WebSocket to OpenAI (gpt-live-transcribe): input_audio_buffer.append …
          commit per turn; words come back as deltas, the turn's text after the commit
       → data/live/live <date> <time>.txt: one "(M:SS) Me: text" paragraph per turn
          (the label only when the side is known), in the order spoken, appended as it
          becomes final
       → temp/live/status.json once a second (minutes sent, cost, last paragraph, the
          unfinished words); session.lock held while it runs; a `stop` file ends it
       → at the end: a History row (model gpt-live-transcribe, cost as an estimate)
the Live tab only reads the status and the file; its question box sends the transcript
as it stands to a chat model (ask.py)
```

### How the two engines differ
| | OpenAI API | Local (offline) |
|---|---|---|
| API key | required (`.env` or sidebar) | **not needed** |
| Chunking | **yes** (5 min for gpt-4o — output cap; 10 for whisper-1) | **no** (whole file) |
| Timestamps | exact with `whisper-1` (`verbose_json`); approximate `(~M:SS)` with gpt-4o — exact after the optional local cross-check | **always** (native) |
| Resume after a failure | **yes** (chunk checkpoints) | no (one pass) |
| Cost | per token (gpt-4o-transcribe; per minute only as a `≈` estimate when no usage is reported) or per minute (whisper-1); recorded per run | free (costs CPU time) |

---

## 3. Key decisions (with reasons)

### Transcription
- **⚠ Every OpenAI model this app uses is retired on 2027-02-26** (notice of 2026-08-26,
  developers.openai.com/api/docs/deprecations): `whisper-1`, `gpt-4o-transcribe`,
  `gpt-4o-mini-transcribe` and `gpt-4o-transcribe-diarize`. The replacement,
  `gpt-transcribe` ($0.0045/min; accepts `languages`, `keywords`, `prompt`), returns **no
  timestamps** — `verbose_json`/`srt`/`timestamp_granularities` are whisper-1 only. After
  that date the API path has no segments, SRT or speaker labels, and the **local engine
  is the only source of timestamps**. The two model decisions below are therefore
  time-limited; the migration is in §5.
- **No LiteLLM; if a second provider comes, a thin adapter per vendor** *(2026-09-25,
  researched with sources and a skeptic pass)*. LiteLLM v1.102.1 does route
  transcription to Gemini, Deepgram, ElevenLabs, Soniox, Groq and others, but it loses
  what this app needs: its Gemini path cannot send custom vocabulary and turns on
  diarization with word timestamps (30-minute cap), its Deepgram path never sends the
  `language` parameter, its Azure path uses the short-audio API, speaker labels are
  dropped from the normalized output, it requires `openai>=2.20` (the app pins 1.75),
  and two releases were compromised on PyPI in March 2026 — a poor fit for an app
  holding API keys and confidential meetings. The app's own logic (25 MB chunks, the
  output cap, checkpoints) is tuned per provider anyway.
- **OpenAI is not the only option for Serbian/Macedonian.** Hosted services that
  officially list both sr and mk and return timestamps (which `gpt-transcribe` does not):
  ElevenLabs Scribe v2 ($0.22/h, 10 h per file, diarization, 1,000 keyterms; training on
  content unless opted out), Google Gemini 3.5 Transcribe (~$0.30/h; public preview; 1 h
  per request, 30 min with timestamps), Deepgram Nova-3 ($0.26/h; `mip_opt_out`), Soniox
  ($0.10/h; no training), Azure fast transcription ($0.36/h; Serbian returned in Cyrillic;
  no retention), Amazon Transcribe ($0.36/h). Ruled out for sr/mk: AssemblyAI (Serbian
  rated >50% WER), Mistral Voxtral and Speechmatics (no sr/mk), Google Chirp 3 (preview,
  no diarization). No neutral sr/mk benchmark exists; vendor tiers only. Whisper
  large-v3 (the local engine's best model) scores FLEURS WER sr 11.6 / mk 14.7; the
  local default `base` is far weaker for South Slavic. See §5 → P1.
- **`gpt-4o-transcribe` is the default** — measurably more accurate than `whisper-1` in a
  real side-by-side run on the same file ("Microsoft **Stack**" vs "Microsoft's **back**";
  "based in **Serbia**" vs "Croatia, Serbia"). **But it returns no timestamps** — the API
  does not support `verbose_json` for it. *Asked 2026-11-15, after it dropped the
  first 4:50 of a meeting: should the strongest Whisper replace it? No.* It is the
  more accurate of the two OpenAI models in the comparison above; the local
  `large-v3` has not been compared on the owner's recordings and is slow here (local
  `medium` took 11 minutes for a 15:26 recording that day, against 37 seconds through
  the API); Whisper has losses of its own (text invented in silence, repeated
  lines); and the loss that prompted the question is now caught for every chunk.
  The recommendation given: keep it, and for a meeting that matters add **Verify
  with local Whisper**, which fills what the answer lacks and gives exact times.
  Open (§5 P5): one real meeting through both, to have a number.
- **`whisper-1` is selected only when timestamps/SRT are wanted** — it is the only OpenAI
  model that returns segments. The trade-off is lower accuracy.
- **A looped answer is sent again in halves, like a thin one** *(2026-11-19)*. The
  model can repeat one stretch instead of transcribing what follows (a 19-minute call:
  one sentence ten times from 8:10 to 10:00; the local verify pass brought the lost
  part back). The thin-part guard cannot see it, because a loop has as many words as
  usual or more (219 words/min against 123–156 in the other parts). Measure: the share
  of eight-word windows that already appeared in the same answer (`LOOP_REPEAT_SHARE`
  0.12, from 50 words). Over 298 saved parts the median and the 90th percentile were 0,
  all seven parts at 0.15–0.36 were loops, and the highest real speech was 0.09. The
  same audio sent again the same morning came back without a loop, so a fresh request
  is the repair. Research of the same day (Reddit, OpenAI forum, GitHub;
  `docs/petlje-ponavljanja-istrazivanje-2026-11-19.md`): `whisper-1` and local
  Whisper loop too, so switching models is no fix; detect-and-resend is the most cited
  one. A speaker who really reads a long passage twice is flagged as well (seen live on
  a synthetic recording): one request more, and the halves come back right.
- **`gpt-transcribe` and `gpt-4o-mini-transcribe` are offered, not the default**
  *(2026-11-19, the owner asked for the mini model in the dropdown)*. `gpt-transcribe`
  is the successor OpenAI names for 2027-02-26, so it can be tried on real meetings
  before the migration (§5); the mini model is the cheap one. Both answered a synthetic
  recording correctly the same day; neither has been compared with the default on the
  owner's speech. Other models the account lists and the app does not offer:
  `gpt-4o-transcribe-diarize` (speaker labels, retired on the same date) and the
  real-time models (`gpt-live-transcribe`, `gpt-realtime-whisper`), which are for live
  audio, not files.
- **Segments are always requested when the model supports them** (not only when SRT is
  requested) — they drive the readable transcript. The SRT *file* is still written only on
  request.
- **Per-chunk timestamp offset** — OpenAI returns times relative to each chunk, so an
  `offset_seconds` is added to keep one continuous timeline. Verified across 4 chunks
  (boundaries at 1:00 / 2:00 / 3:00 are correct).
- **The transcript is rendered from segments**, not written as flat text: inline `(M:SS)`
  markers plus paragraph breaks (on a pause > 2 s, or once a paragraph exceeds 350
  characters). *Reason: the output used to be one unreadable wall of text.*
- **Without segments, paragraphs get approximate times `(~M:SS)`** *(2026-09-25)*. Where
  each chunk sits in the recording is known, so a paragraph is stamped by its share of
  its chunk's characters. It assumes an even speaking rate — hence the `~` — but it is
  what lets on-screen notes land next to the speech with the default model: before
  this, all 1,174 notes of 23 real runs sat in a block after the transcript. Exact
  placement stays with whisper-1 and the local engine; the stamps are not written to SRT.
- **Chunk length depends on the model: 5 minutes for gpt-4o, 10 for whisper-1**
  *(2026-09-25)*. The gpt-4o family stops writing at about 2,000 output tokens per
  request; dense Serbian speech reaches 2,450–2,920 tokens per 10 minutes, and one
  measured chunk lost its last 30–45 s with no warning. Five minutes peaks near 1,460.
  The price follows the audio length (per minute for whisper-1, audio tokens for
  gpt-4o-transcribe), so it costs nothing extra. `SEGMENT_DURATION_MINUTES`
  overrides it for every model (1–15; 15 keeps a chunk under 25 MB). Unknown models get
  5 until their cap is known.
- **An answer at the cap is split and redone — once** — `usage.output_tokens` ≥ 1,900
  means the end of the chunk is missing, so its two halves are transcribed instead (each
  half checkpointed on its own). A half that fills the cap again is a loop or noise, not
  speech (dense Serbian is ~730 tokens per 2.5 min), so it is kept with a visible
  "⚠️ … may be missing" line rather than split further — unlimited splitting cost up to
  4× on a looping chunk. With 5-minute chunks the guard should rarely fire. `usage` is read from the response (SDK 1.75 keeps unknown fields);
  confirmed live on 2026-09-25: gpt-4o-transcribe returns it (300 input / 79 output
  tokens for a 30 s clip). If an answer ever lacks it, the guard stays silent and the
  shorter chunks are the protection.
- **An answer with far too few words is split and redone the same way — the thin-chunk
  guard** *(2026-11-03)*. Two paid gpt-4o-transcribe runs over a 52:10 company
  presentation (11 five-minute chunks) each came back incomplete with no error: run 1
  got almost nothing for chunk 08 (39:38–44:33: 1 word/min against about 120 in every
  other chunk), and both runs lost 2:16 inside chunk 09 (44:33–49:43: 68 words/min
  against 124 in a local faster-whisper pass of the same audio). Neither reached the
  output cap, so the only guard there was never fired; a words-per-minute comparison per
  chunk found them. Now `_transcribe_span` counts each answer's words per minute and
  treats one under **75 % of the running median** of the chunks answered so far
  (`THIN_CHUNK_SHARE`; 50 % until 2026-11-24, see the next bullet) as
  incomplete, exactly like a capped one: split in two, both
  halves sent again, once; a half still thin is kept with a `⚠️ … far fewer words than
  expected (1 a minute against about 120 in the rest)` line. Pieces already flagged thin
  do not vote in the median, so one bad chunk cannot lower the bar for the next. The
  guard is silent while the median is under 40 words/min
  (`THIN_CHUNK_MIN_MEDIAN_WORDS_PER_MINUTE`): a recording that is mostly silence,
  music or a demo has no typical rate to compare with, and re-sending its quiet chunks
  would only cost money. A chunk with nothing before it to compare with — the first — is
  judged at the end of the run (next bullet); a chunk with nothing at all to compare
  with — the only one of a short recording — was never judged until 2026-12-16, and is
  held against slow speech since ("A part with nothing to compare with…", below). The
  result panel warns with the stretches, History repeats the warning for as long as the
  row lives (the records are in `usage_json`, see below). Cost of a false alarm: one
  chunk sent again (~$0.03 for five minutes) and a marker the reader can check against
  the audio. Rejected: an absolute floor (silence is legitimate) — for a run with other
  parts to compare with; a part with none has one since 2026-12-16, counted over its
  speech, so silence is still left out (below) — and comparing against
  a local pass by default (minutes of CPU per run; it is the opt-in cross-check below).
  A local pass over the parts still flagged after the split *is* the default since
  2026-11-20 ("Parts still incomplete are filled…", below): it costs the time of those
  parts, not of the recording.
- **The thin bar is three quarters of the typical rate, not a half** *(2026-11-24)*. Two
  parts that had lost speech passed under the half: 40:03–45:05 of a 48-minute meeting
  (row 241: 108 words/min against 159, 0.68; 197 words missing, found only by the
  whole-recording `--verify`; the run before it, row 240, had 596 words there against
  390) and 50:04–55:06 of a 61-minute meeting (row 254: 88 against 156, 0.56; 392 words,
  where a second pass of 50:00–55:10 through four models gave 650–680). The guard was
  replayed read-only (numbers only) over History: the 169 parts measured against their
  speech (runs since 2026-11-16) and, as a cross-check, `app.log`. At 75 %, six parts
  more than at 50 % fall under the bar — those two, and four that were complete (a
  second answer or a `--verify` pass held about as many words: 0.68, 0.61 and 0.65 for
  one half in two runs, 0.72 for a first part); at 80 % seven more, at 0.76–0.80, none
  known to have lost speech; four parts in five sit above 0.85. So 75 %: both losses
  with a margin, and a false alarm in four of those 25 runs. A false alarm costs one part sent
  again (~$0.03) and, because the halves of slow speech stay under too, local Whisper
  over that part and a `⚠️` that it heard nothing more. **What the bar cannot do:** the
  same History shows losses at every ratio — row 240's part 35:02 was 85 words short at
  0.86 (row 241 answered it in full), and on 2026-11-16, measured against whole length,
  parts 007 and 013 of an 84-minute meeting lost 138 and 75 words at 0.76 and 0.80 —
  while slow speech goes down to 0.61. Words per minute separate an answer that lost
  most of a part from one that lost a minute only when the minute is a large share; the
  whole-recording `--verify` stays the check for a meeting that matters.
- **The first chunk is judged once the others are back, and sent again only if it holds
  sound** *(2026-11-15)*. The guard above compares a chunk with the chunks *before* it,
  so the first one was taken as it came — and that is where the losses were. The first
  real meeting through the command line (a 15:26 stand-up) came back with 5 words for
  its first 4:50 and no warning, twice. The owner's history then showed it was no
  one-off (read-only, numbers only): of 30 OpenAI runs with two or more chunks, the
  first chunk was under half the median of the rest in 5 — four recordings, 1–50
  words/min against 88–141 — and in one of them the second chunk too (2 words/min: it
  had only the thin first chunk to be compared with, whose 23 words/min is under the
  40 the guard needs). None of those stretches was quiet: 37–67 % of their
  quarter-second windows were within 20 dB of the loud level of the chunks that answered
  normally, against 40–80 % in those chunks. So, after the last chunk,
  `_judge_unjudged` takes every chunk that was answered with no floor in force, holds it
  against the median of all the *other* chunks, and if it is under the same share (half
  then, three quarters since 2026-11-24) **and holds sound** (`_holds_sound`: at least `THIN_RECHECK_MIN_SOUND_SHARE`, a fifth, of its
  windows that loud), splits it and sends the halves like any other thin chunk. It
  writes the same split marker a thin answer leaves when caught at once, so the halves
  are sent, saved, counted and resumed by `_transcribe_span` as before; the first answer
  stays paid for and counted. **Why the sound check here and not in the guard above:** a
  recording left running before the meeting starts with silence (one of the four was
  trimmed by hand for exactly that — 14.5 minutes of digital silence), and without the
  check every such start would be paid for twice and marked `⚠️`. **A half that fails**
  (no connection, no credit) does not fail the run — every other chunk is already paid
  for: the first answer is kept, marked `⚠️`, and what was paid is counted. Not covered:
  a recording of one chunk (nothing to compare with — held against slow speech since
  2026-12-16, next bullet), and
  the transcripts already in History that lost their start — they stay as they are until
  the recording is run again. *Checked on the stand-up's first ten minutes (scratch
  folders, $0.034): chunk 000 answered with 6 words, was found thin against 101
  words/min, and its halves came back with 238 and 215 words — the local `medium` pass
  had heard 460 there — with no `⚠️`. So the same audio the model gave up on as one
  4:50 chunk it transcribed in full as two.*
- **A part with nothing to compare with is held against slow speech** *(2026-12-16)*. A
  2:17 phone call (`.amr`, one part 0:00–2:12; work laptop, History row 36) came back
  `done` with 17 words for 98.2 s of speech — 10 words/min — an empty `notices` and a
  transcript of one sentence; the same stretch through `gpt-4o-transcribe`,
  `gpt-transcribe`, `gpt-4o-mini-transcribe` and `whisper-1` gave 134–147 words. The
  guard compares a part with the run's others, and a recording of one part has none, so
  it was never judged (the first-chunk bullet above left it open). Now `_judge_unjudged`
  tells "nothing votes" (`_votes` empty: no other part, or none with 30 s of speech)
  from "the run is too slow to judge by" (the median under 40, left alone as before),
  and holds such a part against `THIN_ALONE_TYPICAL_WORDS_PER_MINUTE` (80) at the same
  share, three quarters: under 60 words a minute of speech, with its 30 s of speech, it
  is split and sent again like any thin part; halves still under are kept, marked and
  filled by local Whisper as usual. **Why 80:** the History of both laptops was read
  read-only, numbers only (87 one-part runs, most of them recordings sent through
  several models, so each answer could be held against the others): answers that held
  all or nearly all of their speech were at 82 words/min of speech or more (the
  slowest, the call above, at 82–90 through the other four models), the three that had
  lost it all at 0–11 (rows 283 and 358 on the personal laptop, row 36 here), and
  answers that had lost a quarter to a half at 64–108, among the whole ones. So 60 takes
  every total loss with a wide margin and no known whole answer; 70 would have taken
  two partial losses more (64 and 68) a sixth under the slowest whole answer; no bar
  separates the partial losses, as no share does among several parts. **Why no loudness
  check:** `_holds_sound` measures a part against the parts that answered normally, and
  there are none; the 30 s of measured speech (`sound_profile`, a line under the part's
  own loudest window) is what keeps a silent recording from being sent again. A false
  alarm costs one more request for under five minutes (~$0.03) and, if the halves stay
  under, a local pass and a `⚠️`. **The note:** because the bar is a fixed rate, a slow
  speaker can be sent again, so `notices` says it every time (`describe_alone`, an info
  notice from `runs.run_warnings`: "Part 0:00–2:12 had no other part to compare with and
  came back with 17 words (10 a minute of speech, where even slow speech has about 80),
  so it was sent again in two halves, which came back with N words."). To make that
  possible, the first piece of any part sent again now carries `sent_again` in its row
  record (`reason`, `words`, `words_per_min` of the answer it replaced; figures only,
  the text stays in `data/runs/`), and the records judged this way carry `alone`, which
  makes the `⚠️` line say "where even slow speech has about 80" instead of "in the
  rest". **Not covered:** a part with under 30 s of speech (a short voice message:
  rows 362–371 on the personal laptop, two stretches of 23 and 26 s of speech sent ten
  times through four models, came back with 1–29 words, where `whisper-1` gave 57 and
  42 — §5 P1), and a part that lost a quarter to a half of its speech. *Checked through the command line (scratch folders,
  a copy of the code with no `.env` above it, `scripts/dev/fake_openai.py` behind a
  router that answered the first request with one sentence) on a 2:03 synthetic call
  (Windows TTS, 73.5 s of speech): 14 words, 11 a minute, sent again in halves that
  came back with 218 words, one info notice; with every answer one sentence, both
  halves marked `⚠️` and named in the warning; with every answer whole, one request
  and no notice.*
- **Thin is judged over speech, and a split part keeps what OpenAI first returned**
  *(2026-11-16)*. A 78-minute meeting (row 230) showed two gaps in the guard. Its part
  0:00–5:01 came back with 166 words and was split; the half 0:00–2:30 returned 8 words
  and was marked "Speech may be missing", yet ffmpeg found 143 of its 150 s silent
  (mean −56.8 dB): a false alarm, because words per minute were counted over the whole
  part. And part 5:01–10:02, normal speech, came back with 11 words while its halves
  returned 216 and 206 — a real omission the split repaired, but its `part_001.json`
  marker kept only the numbers (tokens, request id), not the 11 words, so what OpenAI
  had answered could not be read. Now:
  - `sound_profile` measures every part before it is sent (pydub on the part's own
    audio, quarter-second windows, like ffmpeg `silencedetect`, so no ffmpeg in tests):
    a window is silent below a line 30 dB under the part's loudest window, kept between
    −60 and −40 dBFS (`SILENCE_*` in `config.py`), and only runs of a second or more
    count. The record gets `speech_seconds`, `silence_seconds` and `mean_dbfs`, and
    `words_per_min` is counted **over the speech seconds**; the median that sets the
    floor is too. A part with under 30 s of speech (`THIN_MIN_SPEECH_SECONDS`) is never
    thin and does not vote: a rate over a few seconds says nothing. **Why the line moves
    with the part's loudest window:** a fixed −40 dB would call a quietly recorded call
    all silence and never judge it; the −60 floor keeps room noise silent.
  - A split part's first answer is kept as `first_answer` (`reason`, `text`, `record`)
    in the split marker and on the first half's piece, so it reaches
    `data/runs/<row>/chunk_NNN.json`; the warning that announces the split quotes its
    first and last 120 characters. It stays out of the transcript and the row.
  - Every record carries `request` (model, response_format, language, prompt,
    chunking_strategy, all listed, `None` when not sent), and the log line prints it with
    the part's length, so a later change to the request is visible run by run.
  - `THIN_RETRY_AUTO_CHUNKING` (setting, **off**): before splitting a thin part of a
    model that takes it, send it once more whole with `chunking_strategy="auto"` (through
    `extra_body`: SDK 1.75 has no argument for it); kept if no longer thin, otherwise
    split as before, with both answers in `first_answer`. An experiment for one A/B on
    the same audio, not a default: one more paid request per thin part.
  Not done: a `language` hint (one half of row 230 came back in Cyrillic, which a hint
  might prevent, but it changes every request — §5 P1). *Checked live (2026-11-16, real
  API, scratch folders, a synthetic 3:00 TTS recording in one-minute parts, ~$0.03): a
  minute with 3.1 s of speech and 57 s of silence came back with 3 words and was not
  flagged (the old count would have split it); with the first answer of part 000 cut to
  6 words in the test script, `chunking_strategy="auto"` was accepted and its answer had
  134 words, kept; with the option off, the real halves had 69 + 66 words and
  `first_answer` held the cut text and its request id.*
- **Every answered chunk leaves a trace: a log file, a record in the row, and its raw
  answer kept beside the history** *(2026-11-03)*. The app's own traces could not find
  the loss above: logging was console-only, the chunk checkpoints were discarded as soon
  as the row was saved, and `usage_json` held only run totals. Now:
  - `logger.enable_file_log()` (called once in `main()`) adds a `RotatingFileHandler`
    on `data/logs/app.log` (5 MB × 5, `LOG_DIR` overrides the folder) next to the
    console handler; a formatter blanks anything shaped like an OpenAI key (`sk-…`) in
    both, as a second line of defence behind "never log the key". Importing a module
    does not enable it — a script or a test opts in — so tests never write into the
    real `data/`. **Plain text, not JSON** (the owner asked, with OpenTelemetry in
    mind): OpenTelemetry would not parse this file but attach its own handler to the
    same stdlib `logging` and send records from the source, so the file's format is
    no bridge to it; the structured figures already live in `usage_json` and
    `data/runs/`; a JSON line is harder to read in Notepad and needs a formatter the
    stdlib lacks. If telemetry ever comes: spans around each chunk request with the
    record as attributes, and the record passed as `extra` on the log line.
  - `_transcribe_span` logs one INFO line per answered part: name, bounds, MP3 size,
    request seconds, OpenAI's request id (`result._request_id`, which SDK 1.75 attaches
    to parsed answers from the `x-request-id` header), output tokens, characters, words,
    words per minute and the guard flags; the chunk plan (every boundary) is logged once
    per run, reused parts say so, and the local engine logs its pass (segments, words,
    words/min, seconds).
  - The same figures are the piece's `record` (checkpointed with it) and reach the
    history row as `usage_json["transcription"]["chunks"]` — `{index, part, start, end,
    mp3_bytes, seconds, output_tokens, chars, words, words_per_min, speech_seconds,
    silence_seconds, mean_dbfs, request, request_id, thin, capped,
    typical_words_per_min}` (the sound and request fields since 2026-11-16) — through the
    summary `transcribe_openai` returns.
    No new column, no migration: the column is JSON already, and rows saved before
    have no records (`chunk_records` synthesises one from a piece's text and usage for
    parts restored from older checkpoints, without a request id).
  - **The raw answers are copied to `data/runs/<row id>/`, not kept in the checkpoint
    folder.** The alternative — leaving the checkpoints until the 14-day prune — was
    rejected because the resume logic reads them: the next run of the same file and
    model would silently reuse every chunk (the "N already done, resuming" hint and
    `_reusable_chunks` cannot tell a finished run from a stopped one), and
    `_usage_records` would count their cost again in a second row — the double
    counting the review of 2026-09-27 removed. `checkpoints.keep_run` copies the
    folder (`copytree`, `.tmp` files left out) right after the row is written and
    before `discard`, with no Streamlit call in between (the Stop rule of 2026-09-30
    still holds); the folder goes with the row (`_delete_entry`), never by age — it is
    the evidence, and small (a 52-minute run is about 60 KB). A copy that fails is a
    warning. `data/logs/` and `data/runs/` are gitignored by name (not `*.db`).
- **Verify with local Whisper: an opt-in cross-check that gives gpt-4o-transcribe
  transcripts the recording's own times and the speech the API lacked**
  *(2026-11-03)*. The `(~M:SS)` stamps are estimated by character share within a chunk,
  so they bend by up to a minute around an omitted stretch — text before the hole is
  stamped too late, text after it too early — and the guards above cannot fix that;
  only a second transcription with real times can. The owner's hackathon script
  (`merge.py`, a one-off) did exactly that for the 52-minute presentation; `align.py`
  is its port, with tests. A checkbox under the model (OpenAI engine, gpt-4o-transcribe
  only — whisper-1 has exact segment times natively — and only when the offline backend
  is installed) picks a local model (`base` by default: `tiny` misses too many words to
  align on; `small` ran at 3.9× real time on the owner's CPU, 52 minutes in 13); the
  model is loaded before the paid run, so a model that cannot load costs nothing. After
  the API chunks, `transcribe_openai` runs `_local_entries` (the core of
  `transcribe_local`, now shared) over the same stretch and `_write_outputs` renders the
  result through `build_verified_transcript`:
  - *Alignment:* `difflib.SequenceMatcher(autojunk=False)` over normalised words
    (casefolded, `\w` and apostrophes only — the hackathon's `[a-z0-9']` dropped every
    Cyrillic letter). A paragraph takes the recording's own time when it has a matching
    run of at least 4 words (`VERIFY_MIN_ANCHOR_WORDS`; "and then the" matches
    anywhere): the local time of its first matched run that is not more than 2 s a word
    earlier than its longest one (an earlier chance match of a common phrase is
    ignored), less the paragraph's unmatched leading words at the local pass's own
    seconds per word; within a local segment a word's time is its share of the segment.
    Written plain `(M:SS)`. A paragraph without such a run keeps its estimate shifted by
    the drift of its nearest re-timed neighbour (the earlier on a tie), still `(~M:SS)`;
    times are then held non-decreasing in API order.
  - *Gaps:* differences between two long matches are one region each (a chance match of
    "of the" inside a missing stretch no longer cuts it in two, which broke the first
    version on a synthetic case); a region with at least 25 local words
    (`VERIFY_MIN_GAP_WORDS`) and at most a third as many API words is added as `🧩`
    paragraphs of the local text — original wording put back token by token — broken
    about every 40 s at a sentence end or at a segment that starts with a capital
    (faster-whisper `base` left every sentence end unpunctuated on the synthetic
    recording). Each goes after the last API paragraph whose time is not later. The
    API's few words of a `replace` stay in their paragraph (a few duplicated words,
    marked, beat a lost stretch). Stretches only the API has are counted, not removed.
  - *Not ported:* the script's name fixes and the trimming of "thank you / yes" filler
    at gap ends — specific to that recording and to English.
  - *Record:* the transcript's first line says what was done (`🔍 Checked against a
    local Whisper pass (base): 118 of 124 paragraphs carry the recording's own times;
    2 stretch(es) with 312 words … were added from it, marked 🧩`); the run's summary
    carries `verified` (model, seconds, paragraphs, anchored, shifted, clamped, gaps,
    added words, API-only words, matched share) into `usage_json`, shown under the
    result, in the cost caption ("checked with local Whisper (base, free)") and in
    History. A local pass that fails leaves the paid transcript with its estimates and
    a warning (`verified.error`); a partial run skips the check; the OpenAI text itself
    is never changed.
  - *Checked live* with the real `base` model on synthetic speech (nine TTS lines with
    pauses, 1:47; the "API" answer was the script minus one 39-word line): all 5
    paragraphs re-timed to the line starts (0:13, 0:37, 1:18, 1:29 where the estimates
    said 0:18, 0:44, 1:15, 1:28), the missing line added at 0:49 (spoken at 0:49.8),
    99 % of API words matched, 13 s for the pass. Not yet on a real meeting (§5).
- **Parts still incomplete are filled from local Whisper, those parts only, by
  default** *(2026-11-20; the owner asked why a local check has to be started by hand
  when the app already knows which parts are missing, and agreed to this)*. A
  48-minute meeting that day (History row 240) came back with two halves still thin
  after the split — 20:00–22:29 at 10 words/min and 25:05–27:34 at 4, against about
  155 — and the owner's skill reran the whole recording with `--verify medium` (row
  241), 35:39 of CPU for 48:25 of audio. Now, when an OpenAI run of a model without
  times ends with parts still thin, looped or capped, `transcribe_openai` runs
  `_fill_flagged` (given `fill` by `runs.fill_model`: `LOCAL_FILL` on, the offline
  backend installed, no `--verify`):
  - The local model is loaded only then, through `hooks.load_local_model` (the page's
    cached loader and its download spinner); most runs need no local pass, and a first
    use of `medium` downloads 1.5 GB. Each flagged part is cut from the audio the run
    has already loaded (pydub, no ffmpeg, no second decode of a video) and passed to
    `_local_entries`, which places it on the recording's timeline (`start_at`).
  - **Each part is aligned with its own answer alone** (`align.cross_check` over that
    part's paragraphs): an alignment of the whole transcript against a few local
    stretches would shift every other paragraph by its nearest anchored neighbour's
    drift. The part is rendered from it — its paragraphs with the recording's own times,
    what it lacked as `🧩` paragraphs — and the rest of the transcript stays as it came,
    `(~M:SS)`. The OpenAI text itself is never changed.
  - **`medium` by default** (`DEFAULT_LOCAL_FILL_MODEL`): what the owner runs by hand
    for exactly this, and better at Serbian than `base` or `small`; 0.74× the length
    on the owner's CPU (row 241), so a 2:30 half in under two minutes. `LOCAL_FILL_MODEL`
    changes it (a validator refuses a name that is not a local model), `LOCAL_FILL=false`
    turns it off. **A `.env` setting, not a box on the page or a command option**, so the
    page and the command line cannot behave differently; the page says it in a caption
    under the verify box.
  - **A filled part loses its `⚠️`** — the question the owner's session raised. The line
    says "speech here may be missing", which stops being true once the words are there;
    but the reader must still learn that the `🧩` text is the local model's wording and
    why it is there. So a part where local Whisper added words gets one line instead:
    `🔍 (25:05–27:34) This part came back with far fewer words than expected (4 a minute
    of speech against about 160 in the rest). Local Whisper (medium) heard N words here
    and added the M that the OpenAI answer lacked, marked 🧩.` A part where it added
    nothing keeps its `⚠️`, with "Local Whisper (medium) heard N words here and found
    nothing more." — a stretch with little speech can then be told from a loss. The same
    now holds for `--verify`: a flagged part that one of its added stretches starts in is
    marked filled. That is what left row 241's `⚠️` for 25:05–27:34 under the `🧩`
    paragraphs that filled it. Its `⚠️` for 20:00–22:29 had not disappeared: in that
    second run OpenAI answered the part whole, so it was never flagged (rows 240 and 241,
    read-only, flags and counts only).
  - *Record:* each checked part's record gets `local_check` (`model`, `local_words`,
    `added_words`, or `error`), so `describe_flagged` leaves filled parts out of "Speech
    may be missing…" and says "local Whisper (medium) heard N words there, nothing more"
    for the others, in the notice and in History alike; the summary gets `filled`
    (`model`, `seconds`, `parts`, `filled`, `added_words`, `failed`, `error`) for the note
    under the result, History's entry and the cost caption; the transcript's first line
    says it too (`🔍 Local Whisper (medium) checked the 2 part(s) that came back
    incomplete from OpenAI: 1 filled with 264 words, marked 🧩; 1 still marked ⚠️.`).
  - *Failure:* a model that cannot load, or a part it cannot transcribe, leaves that part
    with its `⚠️` and adds a warning; the run is saved as usual. A Stop during the pass
    (Streamlit's `StopException` is a `BaseException`, which the step does not catch)
    leaves the parts saved, so Start resumes free and fills again.
  - **Not covered: a loss the guard does not flag.** In row 241 the whole-recording check
    added 461 words: 264 in 25:05–27:34, and 197 at 40:50–42:30, inside the part
    40:03–45:05, which had come back with 108 words/min against about 155 — under two
    thirds of the others, above the half that flagged a part then. A check of the flagged
    parts alone would have added the 264 only. (Since 2026-11-24 the bar is three
    quarters, which takes that part: "The thin bar is three quarters…", above.)
  - **A looped part is searched without its repeats.** The alignment adds local text
    only where the answer has at most a third as many words, so a loop that stands
    where the speech was passes for another wording of it. Seen in the day's live check
    with real `medium` (journal 2026-11-20): a looped half, 195 words heard, none added. So for a
    looped part, what is missing is looked for in its answer with every word of a
    repeated eight-word window left out (`without_repeats`, the windows `repeat_share`
    counts: a sentence written ten times is kept once); the answer is still written as
    it came, re-timed by the full alignment. `--verify` still aligns a loop as it came
    (it did fill the loop of 2026-11-19, where the speech before the loop matched).
- **Chunks are cut in pauses, and tiny tails are merged** — each boundary moves to the
  quietest 250 ms window within ±10 s of the nominal cut, so shorter chunks do not
  mean more words cut in half; a final chunk under 10 s joins the previous one. The
  old size-based "too small" checks, which failed whole runs after paid chunks for
  tails under 0.4 s, are gone.
- **No retry loop of our own; the SDK retries, except where it cannot help**
  *(2026-09-25)*. The app used to retry every error 3× on top of the SDK's 2 retries —
  up to 9 requests per chunk for a bad key or an empty balance, then the raw JSON
  twice. Now: `max_retries=3`, 300 s read / 10 s connect timeout, and an httpx response
  hook marks a 429 whose code is `insufficient_quota` / `credit_balance_exhausted` with
  `x-should-retry: false`, which the SDK obeys (it retries every other 429). Measured
  against the live API with an empty balance: **one request**, one sentence. Errors are
  translated in one place (`openai_api.translate_error`); `OpenAIAccountError` (bad
  key, no credit, billing inactive) is deliberately not a subclass of the per-chunk or
  per-frame errors, so nothing that tolerates one failed frame can swallow it. A 403 is
  **not** an account error: it concerns one model (a restricted key may transcribe but
  not use the vision model) and must not cancel a transcription that would succeed.
  The hook never raises — an exception there reaches the SDK as a "connection error".
- **Paid work is checkpointed** *(2026-09-25)*. Each finished chunk is written to
  `temp/checkpoints/<sha256 of the audio>_transcribe_<model>_<N>min_v1/`, and each frame
  description to `…_frames_<model>_<detail>_v1/`, as soon as it arrives. A rerun of the
  same content (any file name) reuses them — chunk checkpoints only if their boundaries
  still match. The run stops at the first failed chunk (the next would most likely
  fail the same way) and writes a partial transcript ending in a `⚠️` line that says
  where and why; it is shown but **not saved to history**, and Start sends only the
  rest. A chunk that was split keeps each half separately, so a failure in one half
  never costs the other. Checkpoints are deleted when the run succeeds (frame
  descriptions too, after the history row is written), by "Clean temporary files",
  and automatically after 14 days without use — they hold transcript text. Each run
  works in its own `mkdtemp` folder, because two tabs sharing `temp/segments` and
  `temp/frames` could otherwise cache one video's screens under another's hash; a
  folder left by a killed process is deleted after 24 hours (never while a run is
  active, since a screenshot folder can sit unchanged for over an hour).
- **Transcripts keep the script the model returned; Serbian → Latin is opt-in**
  *(2026-09-25)*. Without a language hint the model picks the script per chunk, so a
  Serbian meeting can read LLL CCC LLL in chunk-sized blocks (7 saved records). A
  deterministic 1:1 transliteration exists (`SERBIAN_LATIN=true`): it runs when the text
  is recognisably Serbian — Serbian-only letters (ђ ћ џ љ њ ј) outnumbering letters
  Serbian never uses. It was on by default for a few hours and was turned off, and the
  10 converted records put back, at the owner's request: Macedonian colleagues use the
  app, Macedonian shares exactly those letters and would be rewritten in *Serbian*
  Latin (ќ→ć, ѓ→đ), and a transcript read by another AI does not need one script. No
  per-run switch in the UI either (the owner's call).

### On-screen context (video)
- **Coverage is guaranteed by time sampling, not by scene detection.** ffmpeg's
  `scene` score is tuned for natural footage: a measured full-screen slide change
  from navy to dark red scored only **0.077**, far below the 0.3 usually quoted.
  So scene detection runs at a permissive 0.1 as a *candidate generator*, and a
  frame is taken at least every 30 s regardless. Relying on the threshold alone
  silently drops slides.
- **One ffmpeg pass does both**, via `select='eq(n,0)+gt(scene,T)+gte(t-prev_selected_t,I)'`.
  `eq(n,0)` is required — the first frame's scene score is undefined, so it is
  otherwise never emitted — and `+` acts as OR because any non-zero value is true.
  One pass keeps every timestamp on the same timeline and avoids one ffmpeg
  invocation per sampled second.
- **`-fps_mode vfr` is mandatory.** Without it the image2 muxer pads back to a
  constant frame rate: one measurement turned 4 selected frames into 79 files,
  which misaligns images against timestamps *silently*. The flag is probed for at
  runtime because it replaced `-vsync` only in ffmpeg 5.1, and git builds report
  no parseable version number.
- **Timestamps come from `showinfo`, matched positionally to the written files.**
  The parser is anchored on `Parsed_showinfo` because ffmpeg logs other lines
  containing `pts_time`, and matching one shifts every frame. A count mismatch
  raises rather than mislabels the video.
- **The sampling interval is a UI slider** (5–300 s, default 30). It is an *upper*
  bound — scene changes are captured on top of it — so the label reads "at least
  every".
- **Before the run the caption gives a ceiling; the run scans the video and describes
  its distinct screens** *(2026-10-03, the owner's call)*. From 2026-09-25 ticking the
  box scanned the video so the caption could give the exact count — and the slider
  waited for it, about a minute and a half per hour of video. The owner did not want
  that wait, and noted that a maximum is always known. The caption now says, at once:
  at most one screenshot per look (length ÷ interval, + 1) — the count for slides,
  since ffmpeg's change detection rarely fires on them (a full-screen slide change
  scored 0.077, under the 0.1 threshold) — plus what faster changes can add, up to one
  per 2 s (`FRAME_MIN_INTERVAL_SECONDS`, the burst window) and never past the cap
  (`FRAME_MAX_COUNT`; 300 on the owner's machine: $0.18 on nano, $0.67 on mini), with
  "usually far fewer". It is priced for the video's own frame size (ffprobe; Full HD
  only when unknown): frames are described at full size, and a 4K screen costs about
  3.4 times the Full HD figure (pre-commit review). A prepared video whose file states
  no length gets the per-video cap and says so. Its prices are written `\$`: two `$`
  in one caption made Markdown show the text between as a formula, signs dropped
  (seen live). A stored
  scan (an earlier run of the video) still gives the exact count while a job runs; it
  is not looked up before Start, since naming it means hashing the whole video. The
  slider's help now says what it sets: how often the screen is *looked at*.
- **The screenshots described are the distinct screens a scan finds** *(2026-09-25)*.
  The count used to be the video's length over the interval, which is not what gets
  described: on four real recordings a static 115-minute meeting estimated at 231
  screenshots described 10, and a busy 16-minute screen share estimated at 4
  described 28 — the number described is the number of *distinct screens*. The run
  scans the video once (`frames.scan_video`): one ffmpeg pass keeps
  every scene change plus a frame every 5 s (the slider's finest step), with each
  frame's scene score and perceptual hash, and a run of near-identical frames keeps
  one JPEG (the static 115-minute meeting: 1,390 frames, 2 MB instead of 253 MB).
  `frames.select_from_scan` then gives the selection for any slider position in
  under a millisecond — every scene change, the first grid frame after each
  interval, one frame per burst, repeats dropped, the cap — and **the run describes
  exactly that selection**. The scan costs about the time the old extraction took
  (170 s for 115 min, 23 s for 16 min); it is stored as `temp/scan-<hash of the
  video>/` until clean-up or 24 h, with its threshold and grid, so a scan made with
  other settings is redone. Interval samples may come up to one grid step (5 s) later
  than the exact interval. A scan that fails leaves the run without on-screen notes,
  with a warning.
- **A frame whose JPEG is shared is taken from the video again before it is
  described** *(2026-09-27, review finding S1)*. The shared JPEG is only a disk
  saving: "near-identical" is the 8×8 hash's opinion, and two slides of one template
  hash within 1 bit. Describing the shared JPEG put an earlier screen under a later
  time (a synthetic deck: the 2:00 note described the previous slide; a typing
  editor: pictures up to 100 s old), and a slide that only ever shared a picture was
  never described. Each frame now records `shared`, and `frames.pictures` seeks to
  the frame's own time (`ffmpeg -ss`) when it is about to be described — only for
  frames not in the description cache. Measured with real ffmpeg: the extracted
  JPEG is byte-identical to what the scan wrote at that time (80 of 80 frames on two
  synthetic videos; the review then confirmed it for MP4, MKV, WebM with and without
  cues, AVI, WMV, VFR, edit lists, a start offset and a one-hour file), 0.2–0.3 s per
  frame, so 200 frames add about a minute at worst to a run that spends several
  seconds per description anyway. Keeping every JPEG instead would bring back the
  253 MB. **Not in containers without an index** (MPEG-TS/PS: .ts, .mts, .m2ts, .mpg,
  .mpeg, .vob): there the seek landed up to a keyframe interval late — the next slide
  under the label — or wrote nothing in the last GOP, so the scan keeps every frame's
  own JPEG for them (`FRAME_UNINDEXED_FORMATS`). As a last check, an extracted frame
  whose hash is more than 2 bits from the scan's falls back to the shared JPEG.
- **The cost estimate includes output tokens.** Counting only image tokens
  understated it by about half, because a caption's output tokens are priced
  several times higher than input ones.
- **Image tokens are measured, not assumed** *(2026-09-25)*. Real requests: a
  1920×1080 frame costs 2,519 input tokens and a 1280×720 one 1,175 on gpt-5.4-nano
  and -mini alike — roughly proportional to the pixel count — and `detail` low or high
  makes no difference. The estimate had assumed 630 (half or less). Downscaling frames
  before upload (R42) would now cut the cost roughly in proportion.
- **A burst keeps its last frame** *(2026-09-25, R09)*. Frames less than 2 s apart
  count as one burst; keeping the *first* threw away the scene-change frame whenever a
  slide changed within 2 s after an interval sample — on the test video slide 4 (cut at
  41.5 s) was stamped 46.5 s or 51.5 s, a whole interval late, and a slide shown
  briefly could be lost. Now every interval from 5 to 300 s catches it at 41.53 s, and
  every kept frame shows the slide that was on screen at its time (checked by
  perceptual hash against the slide images).
- **Short videos get tightened, but only just.** A clip shorter than the chosen
  interval would be represented by a single frame, so the interval drops to
  `duration / 2`. An earlier version aimed for ~8 samples, which silently
  overrode the slider on anything short; the guarantee is now the minimum that
  fixes the bug and otherwise leaves the chosen cadence alone.
- **Deduplication runs before anything is sent**, so discarded frames cost
  nothing. Measured on a meeting-shaped video (4 slides held 30 s each): ffmpeg
  produced 30 candidates, dedup kept 4 — the slide boundaries — and 86% of the
  frames never reached the API. The count shown before a run is taken from the
  scan after this dedup (and the cap), so it is the number described; only the rough
  guess shown while a job runs without a stored scan ignores scene changes and dedup.
  The model's own `NONE` reply is a second filter, but it costs a request and
  only keeps the transcript clean.
- **Deduplication uses a 64-bit dHash, threshold 2.** Bigger hashes measured
  *worse*: slides are mostly flat, so extra bits sample areas where adjacent
  pixels tie and become coin-flips. The threshold is deliberately tight because
  the costs are asymmetric — a false merge loses a slide forever, a false keep
  wastes a fraction of a cent. Each frame is compared to the **last kept** frame,
  not its predecessor, so a slow fade cannot ratchet past the threshold.
  **Known limit:** a slide differing only in a word or number is ~1 bit away —
  inside the noise floor — so it is treated as a duplicate and dropped.
- **The job reads its settings from the page it draws, and owns its run from the
  first line** *(2026-09-27, review findings C4 and C6)*. Start used to capture the
  settings in its click; clicked while the page was still busy (ticking on-screen
  context started a scan of a minute or more, until 2026-10-03), it carried the
  previous run's settings
  and transcribed without screenshots. Now the click only records that a job was
  requested; the job run takes the settings from the widgets it draws (locked, so
  unchanged). The run is also the job's owner from `main()`'s first line, and while a
  job runs the settings panel only *loads* a stored scan, never starts one: a Stop
  during such a scan used to leave a job with no owner — every control locked, and
  the next rerun ran the stopped job.
- **One scan per video at a time** *(2026-09-27, review findings C1/C5/C7)*. Every
  rerun during a long scan started another full decode of the same video; a lock per
  scan folder makes a second caller wait and load the result. While ticking the box
  scanned (until 2026-10-03), a failed scan was also remembered in the session, as it
  ran again on every slider step; the scan now runs only in the run, where a failure
  is a warning.
  The warning shows the last lines of ffmpeg's log, not its 2,000-character banner, and
  a file with no picture stream says so instead of promising screenshots.
- **Costs of work paid in an earlier, unsaved attempt land in a row** *(2026-09-27,
  review findings C9–C14)*. Only the descriptions a saved row used are marked as
  counted; when a complete run discards the description cache, entries no row has
  counted are added to that row. Split markers and halves saved before cost recording
  count as per-minute estimates, not as free; a partial run reports the length its
  transcript covers; a first chunk that fails after a paid split says what it spent;
  an answer without choices still counts its tokens.
- **The dHash rule stays, although it merges same-template slides** *(2026-09-27,
  review finding S3)*. Two slides of one template are 0–1 bits apart, and so are
  frames a few code lines apart, so the second one is never described. A study
  replaced the dHash with three thumbnail-based rules (motion masks for webcams,
  pointer tolerance), each measured on 7 synthetic videos with exact ground truth and
  then cross-checked on 21 more adversarial ones: the two finalists caught every
  reachable change (58/58 states against 45 at slider 5) with 0–1 extra frames. **On
  the owner's real recordings they made things worse.** Counts on five recordings (at
  30 s): 4 → 15 and 33 → 64 described; with the owner's OK, 13 of the disputed frame
  pairs were looked at, and 12 differed only in the Teams UI — the active-speaker
  border moving between tiles, the participant tiles rearranging, a hover preview, a
  page still loading. The participants were avatars, so the motion masks had nothing
  to learn from, and a thin border reads like a new line of text. One finalist also
  described 13 fewer of 45 frames on a busy screen share, because its mask covered 60%
  of the screen. Shipping either would have cost ~500 lines, 10–15 tuned constants
  and a second ffmpeg stream in the scan, for more noise on the recordings that
  matter. What would change this: a rule that ignores the call UI (speaker border,
  tile layout) — see §5 P3.
- **The frame cap is a backstop, not the control.** It was originally 40, which
  was low enough to bind at *every* slider position on an 83-minute meeting —
  the estimate sat at "about 40… never more than 40" and dragging the slider
  changed nothing. Raised to 200: the real constraint is wall-clock (one request
  per frame), not money — 200 Full HD frames are about 12 cents on the default
  gpt-5.4-nano (about 45 on mini; the old "5 cents" assumed 630 tokens per frame).
- **When the cap binds, the screenshots are spread evenly** rather than truncated,
  and the UI says so with both numbers ("One every 5 s would give 204 screenshots,
  over the 200-screenshot limit, so 200 will be described, spread evenly…") instead
  of silently ignoring the chosen interval. Taking the first N frames would cover
  only the opening stretch; spreading keeps coverage from start to finish. The
  scan-based selection no longer *widens the interval* to fit the cap *(2026-09-27,
  review finding S2)*: grid frames are 5 s apart, so a widened 5.1 s snapped to the
  next grid frame 10 s later and a 17-minute video at slider 5 got 122 screenshots
  where the cap allowed 200, under a caption that still said "every 5 s". Widening
  up front only made sense when frames were extracted per run; with the scan they
  exist already. The rough no-scan estimate still widens.
- **`FRAME_MAX_COUNT` is a Settings field, not a bare constant**, so it can be
  set per machine in `.env`. The module constant is only the default; call sites
  resolve it at call time, because a default argument would freeze the value at
  import and quietly ignore the `.env`. `tests/conftest.py` pins it so a
  developer's own `.env` cannot change what the tests assert.
- **Chat Completions, not the Responses API** — the repo pins `openai==1.75.0`,
  whose `Responses` type does not accept the newer reasoning/detail values. In
  Chat Completions, `detail` goes *inside* `image_url`.
- **One request per frame.** Batching saves only the shared prompt (image tokens
  dominate and are billed per image regardless) while risking the model
  conflating frames and losing everything on a single failure.
- **Uninformative frames are dropped by the model itself** — it replies `NONE` for
  a face or a blank desktop, so a talking-head recording adds nothing.
- **Failure is not fatal — except when the account is refused**: if extraction or
  description fails, the run warns and continues, because a transcript without
  on-screen notes is still worth having. A bad key or an empty balance
  (`OpenAIAccountError`) stops at the first frame instead of trying every one; it then
  stops an OpenAI run (its transcription would be refused the same way) and only
  warns a Local one. Three frames failing in a row also end the step, and frames that
  fail one by one are counted in a warning instead of vanishing. Descriptions made
  before a stop are kept and used — they were paid for — and the description cache is
  discarded only when every screenshot was described, so a rerun pays only for the
  missing ones. A cached frame counts as a success, so old bad frames cannot trip the
  "3 in a row" stop on a resume. *(2026-09-25)*

### AI title
- **A title is stored beside the file name, never over it; the mode is applied when
  shown** *(2026-09-29)*. The owner asked for a setting, chosen once, that names each
  transcript from its content and either replaces the file name or is added after it
  (Teams names recordings `Meeting in General-<date>-Meeting Recording.mp4`). The
  title goes into its own nullable `title` column; History labels and download names
  are built from file name + title + the current mode (`titles.display_name`). So
  switching the mode renames earlier titled rows too, Off brings back the old names,
  and a title is never paid for twice. Download names without a title keep the old
  `transcript_<name>` form. The entry's caption keeps the original file name visible
  when the label shows the title.
- **The preferences live in the history database** (`preferences` table), not in
  `.env` and not in the session: the page must be able to change them, and they
  belong with the history they rename (backed up with it, no new file to gitignore).
  Read once per session; a stored model no longer offered falls back to the default.
  The same table keeps the file source and the recordings folder (`source`,
  `recordings_folder`; `app._PREFERENCES`).
- **Titles after Local runs too — the owner's call** (2026-09-29, "neko ko lokalno
  pravi transcript slobodno može isto da generiše naslov"). The Local engine keeps the
  audio on the machine, but with titles on, its transcript is sent to OpenAI; the
  README says so. Same key as transcription (`.env` or sidebar); without a key the run
  is saved untitled with a note.
- **A title never fails a run.** It is requested after the transcript is written and
  before the row is saved; any error (no credit, network, an empty answer) becomes a
  warning and the row is saved without a title. Its tokens go into the run's cost
  (`title` part of `usage_json`), including an empty answer, which is paid too.
- **Models and cost:** `gpt-5.4-nano` by default, `gpt-5.4-mini` offered — the same
  price table as screenshots (`CHAT_PRICE_PER_MTOK`, renamed from
  `VISION_PRICE_PER_MTOK`). About 17k tokens per hour of speech (measured on dense
  Serbian, 2026-09-25): ≈ $0.004 per hour on nano, ≈ $0.014 on mini. Up to 200,000
  characters are sent (about four hours); a longer transcript is sent as its beginning
  and end.
- **The answer is cleaned into a safe file name** — first line only, a `Title:` /
  `Naslov:` label and quotes removed, `:` → ` -`, characters Windows forbids replaced,
  at most 80 characters cut at a word, reserved names (`CON`, `COM1`…) extended.
- **The title must be in a script the transcript uses; one retry, then no title**
  *(2026-09-29)*. nano titled the owner's English Teams meeting
  `部署自动化与TIS订阅环境选型讨论` — right content, wrong language; the transcript had
  30,375 letters, all Latin (counted by script, read-only). The prompt already said "in
  the language and script the speakers use". Now the transcript's letters are counted by
  script (`titles.letter_scripts`); the user message ends, after the transcript, with a
  reminder naming the main script (a small model follows what it read last); and a
  title that does not fit goes back once, as the assistant's answer plus a correction.
  A second misfit → no title with a warning ("wrote it in CJK script twice"), since a
  third try would mostly pay for the same mistake. The retry re-sends the transcript,
  so it doubles that title's cost (≈ $0.002 for the owner's 53-minute meeting); every
  paid request is counted, also when the title fails (`TitleError.usage_records`).
  - *What fits:* the title's **main** script must hold at least **10 %** of the
    transcript's letters, and its other letters must occur in the transcript at all.
    The first version only asked for presence; the review showed one line of the
    Chinese subtitle credits Whisper hallucinates into silence would then let a Chinese
    title through. The share lets either script of a Serbian meeting that alternates by
    chunk pass (while it is a tenth of the text), and presence keeps "Azure" in a
    Cyrillic title.
  - *Counting:* NFKC first and modifier letters (Lm) skipped — the first version, which
    took the first word of each letter's Unicode name, called `º`, `ª`, `µ`, `ＡＩ` and
    `ʼ` scripts of their own (MASCULINE, FEMININE, FULLWIDTH…) and would have sent good
    titles back; hiragana and katakana count as CJK, so Japanese is one script. No
    `regex` dependency for the Script property: NFKC + the name covers the owner's
    languages.
  - *Timeout:* a title request waits at most 60 s (`TITLE_TIMEOUT_SECONDS`), not the
    5 minutes a transcription chunk may take.
  - Rejected: detecting the *language* (English vs Serbian share the Latin script) —
    it needs a language model or a dictionary, and the observed failure was the script.
    Not caught: a Latin title in the wrong Latin language.
- **Titles for saved rows come from a History button, and cost is added to the row**
  *(2026-09-29)*. "Make a title" / "New title" in an open entry, only while the
  mode is on (Off shows no titles), disabled without a key. The request's usage joins
  the row's `title` part of `usage_json` and `cost_usd` (`usage.add_to_cost`) — also
  when no title came back, since it was paid. Rows saved before costs were recorded
  keep no cost: the title's alone would read as the price of the whole transcript. The
  owner can fix the Chinese title of their row this way (their click, ≈ $0.002). How it
  runs, each point a finding of the review:
  - The click only marks the entry; the request is made while the list is drawn, under
    a spinner in the entry's place. Done in the callback, it blocked the page with no
    sign of life.
  - **Streamlit 1.56 identifies an expander by its label too** (`key_as_main_identity`
    is False for `st.expander`), so a new title made a new, closed entry and its message
    was never seen. The entry is drawn with `expanded=True` for `(id, new label)`
    (`hist_reopen`). The AppTest that opened entries through
    `session_state["hist_<id>"]` passed anyway — that value survives the identity
    change; the tests now send the expander's state the way a browser does
    (`_run_as_browser`, AppTest internals).
  - A second click within 2 s of the last title of that entry is ignored
    (`TITLE_REPEAT_GUARD_SECONDS`): the second half of a double click would pay again.
    A token drawn into the button's arguments would not help: Streamlit 1.56 keeps one
    set of callback arguments per widget, from the latest run that drew it
    (`SessionState._set_widget_metadata`, read in the code). Checked live against a
    fake OpenAI server: a JS double click sent one pair of requests. The outcome
    message stays while the entry is open, so the ignored click's rerun does not wipe it.
  - A new title for the row just transcribed also renames the Result's downloads
    (`run_row_id`).

### Offline engine
- **`faster-whisper`** (not `openai-whisper`, not `whisper.cpp`) — the best fit for Python
  and CPU in 2026 (CTranslate2, int8), easy to install, native timestamps.
- **Optional extra** (`uv sync --extra local`) — ctranslate2/onnxruntime are heavy
  (hundreds of MB) and should not burden API-only users. The UI hides the Local option
  when the package is absent.
- **`device="cpu"` is the default (NOT `auto`)** — `auto` detected a GPU and then failed at
  inference with `RuntimeError: cublas64_12.dll not found` on an incomplete CUDA install.
  GPU is opt-in via `LOCAL_DEVICE=cuda`.
- **The model downloads on demand** (first use) and is cached in `models/` (gitignored).
- **Batched decoding is a box, off unless ticked** *(2026-11-04; the owner: "a third
  option, not selected by default")*. faster-whisper's `BatchedInferencePipeline` cuts
  the recording at pauses into pieces of up to 30 s and writes `LOCAL_BATCH_SIZE` (8)
  at once: 1.70× on a 14-minute clip, every word kept. Each piece is written without
  the text before it and without a second try (no temperature fallback), so a name can
  be spelled differently from piece to piece and a garbled piece stays garbled — the
  box's help says so. **Word times, not the pieces' own timestamps:** with
  `without_timestamps=False` faster-whisper 1.2.1 left out a piece's last sentence (73
  of 1,624 words on the 14-minute clip), and with no timestamps at all a segment is the
  whole piece (up to 39 s: one subtitle per half minute, paragraph breaks only between
  pieces). So `word_timestamps=True`, and `transcribe._split_by_words` cuts each piece
  after a sentence end, before a word that follows a pause of 1 s, and before a line
  passes 10 s. Offered wherever a local pass runs — the Local engine and the
  cross-check — and recorded as `local_batched` in the row's usage.

### Configuration and API key
- **Pydantic Settings** (`config.py`) — one source of truth. Constants used to be duplicated
  between `app.py` and `transcribe.py` and drifted apart easily.
- **Hybrid API key:** the key is **optional** — read from `.env` if present, otherwise typed
  into a sidebar password field (**session only, never written to disk**). *Reason: anyone
  cloning the repo must be able to run it immediately, and the offline engine needs no key
  at all.*
- **The environment wins over `.env`, and `.env` is the app folder's own** *(2027-01-02,
  R34)*. `config.py` called `load_dotenv(override=True)` at import, left from the first
  refactor, with no reason written down. It copied the whole file over the environment,
  so a scratch `DATA_DIR` given to one run gave way to the real one of `.env` (the very
  thing the invariant on confidential data relies on), an empty `OPENAI_API_KEY=` line
  blanked a key set outside, the key went to every child process, and the file was
  looked for from `config.py`'s folder upwards (a worktree found the main clone's) with
  a second look, by Pydantic, in the current folder (the command line run from another
  project read that project's `.env` for whatever ours left out). Now only
  `env_file=BASE_DIR / ".env"`. What holds, each held by `tests/test_config.py` in a real
  process: a variable with a value, then the file, then the default; **an emptied or
  deleted variable still comes back from the file**, so hiding the key that way does not
  work (CLAUDE.md, Invariants); nothing is copied into the environment. *What this
  costs:* a variable some library reads by itself (`OPENAI_BASE_URL`, `HF_TOKEN`, a
  proxy) no longer works from `.env`, only from the environment; README says so. A key
  typed into the page still reaches a live session as `LIVE_API_KEY`: it stands in only
  for a missing one. `python-dotenv` stays in `pyproject.toml`: Pydantic reads the file
  with it.

### Command line and the shared run *(2026-11-15)*
- **A command line, not an HTTP API or an MCP server — for now.** The owner wants to tell
  Claude Code "transcribe the newest recording, put the text beside it and tell me the
  next steps". Claude Code runs a command, can leave it in the background, is told when
  it ends and reads JSON. An HTTP API would need a server that is always up, a port and
  a login, for one user on the same computer. An MCP server needs a start/status pair of
  tools, because a tool call cannot wait the minutes a transcription takes. Both become
  worth building only when the caller cannot run a command on this computer (Claude
  chat, a phone without Remote Control, a hosted copy) — then as a thin wrapper over
  `runs.run`, which is why the next bullet came first.
- **The run moved out of the page into `runs.py`, in the same order.**
  `app.run_transcription` was the only place that knew the order of a run — on-screen
  context, the engine, the title, the cost, the History row, and only then the discard
  of the saved parts — and it read and wrote `st.session_state` at every step. A command
  line would have had to copy 180 lines of rules that each exist because of a real loss
  (§3 Transcription, UI / flow). Now the page and `cli.py` both call
  `runs.run(request, results, hooks)`; `app.run_transcription` only builds the request
  from the session. The 428 tests that existed pass unchanged.
- **Results go into a sink, one attribute at a time — that is what keeps Stop working.**
  A Streamlit Stop takes effect at the run's next Streamlit call, session state included
  (§3 UI / flow, 2026-09-30), and two rules depend on where those calls are: a Stop
  during the title must leave the saved parts for a free resume, and there must be no
  call between writing the History row and discarding the parts. Returning one result
  object at the end would have removed every stop point after the engine: a Stop pressed
  during the title request would then save the row, discard the parts, and only then
  stop — with the page saying "stopped before it finished" over a saved transcript.
  So `runs.run` sets `transcript_path`, `srt_path`, `title`, `elapsed_seconds`,
  `partial`, `cost` and, after the discard, `row_id` on the object it is given. The
  page's sink (`app._SessionResults`) writes each to the session state, exactly where
  the old code did; the command line's is a plain object.
  `test_nothing_is_set_between_the_history_row_and_the_discard` pins the order in
  `runs.py` itself, and the two page tests of 2026-09-30 (a Stop right after the row, a
  Stop during the title) pass unchanged.
- **Hooks carry what differs between the two callers** (`runs.RunHooks`): progress, the
  "stage" around a long step (the page's spinner; a line on stderr), loading a local
  model (cached by Streamlit; plain), the file digest (cached by Streamlit; plain, and
  remembered for the length of a run so a large video is hashed once, not three times),
  the wording of the saved-parts hint ("press Start" means nothing in a terminal), and
  the AI title setting. The title setting is *asked for* only once a transcript is
  written, not passed in: the page keeps it in the history database, and reading it at
  the start made a failed run on a fresh database crash instead of reporting its error —
  a page test caught that in the first version of this change.
- **The command line is normal use: it writes the real History.** Same `data/`, same
  row, same `data/runs/<id>/` and log as a run from the page, so cost and history stay
  in one place. Trying it out is not normal use: tests and trial runs set
  `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR` to a scratch folder (CLAUDE.md invariant).
- **Nothing paid starts above a ceiling without `--yes`.** On the page nothing is sent
  before the Start click (§3 UI / flow, "Auto-prepare + ONE click"); a command has no
  click. `transcribe` estimates the run first — minutes × OpenAI's own per-minute figure
  ($0.006 for `gpt-4o-transcribe`, on the high side: the owner's recorded runs came out
  near $0.004), plus one Full HD screenshot per look for `--screens` — and refuses, with
  `status: needs_confirmation` and exit code 4, a run estimated above
  `CLI_MAX_COST_USD` ($1, about 2 h 45 min; `--max-cost` changes it for one call) or a
  recording that does not say its length. An agent can then ask the owner and repeat the
  command with `--yes`. A local run never asks. The limit is a default chosen here, not
  measured: change the constant if it gets in the way.
- **The transcript goes beside the recording as `transcript_<recording name>.txt`, and
  an existing one is never replaced** without `--overwrite` (`status: exists`, exit 4).
  That is the owner's naming for meeting folders; a transcript corrected by hand must
  survive a second call; and it is what makes `pending` a one-line question (a recording
  without that file). The AI title goes into the History row only, never into the file
  name — the owner's meeting files keep the recording's name. A partial transcript stays
  in `temp/` (`partial_transcript`, exit 3): beside the recording it would pass for a
  finished one.
- **Each command-line run works in its own `temp/cli-*` folder**, removed when the run
  ends; a partial run keeps it, without the extracted WAV, and it goes after a day with
  the other scratch folders (`checkpoints._SCRATCH_PATTERNS`). Not the page's
  `temp/<name>.wav` and `temp/transcript_<name>.txt`: the page and a command can be on
  two recordings of the same name at once. Saved parts are keyed by the audio's content,
  so a resumed command finds them from a freshly extracted WAV, as the page does after
  its working copy was cleared.
- **A run in another process is seen through a locked marker file**
  (`temp/active-runs/<pid>-<id>.run`). `checkpoints.active_run()` counted runs in a
  module variable, which another process cannot see: "Clean temporary files" on the page
  would have deleted the saved parts of a command-line run in progress, which would then
  pay for them again — the two-tabs bug of 2026-09-25, between processes. Each run now
  also holds an exclusive lock on a marker (`msvcrt.locking` on Windows, `fcntl.flock`
  elsewhere — not `lockf`, whose lock is dropped when the process closes *any* handle to
  the file, including the one a check opens), and `any_active_run()` counts a marker it
  cannot lock. The lock is the signal, not the file or a process id: the operating
  system drops it when the process ends however it ends, so a killed run leaves a marker
  that reads as free and is removed by the next check; and on Windows the only stdlib
  liveness test for a pid, `os.kill(pid, 0)`, terminates that process. Checked between
  two real processes in `tests/test_checkpoints.py`, including a process that dies
  without clean-up (`os._exit`; `Popen.kill()` proved nothing there — in a Windows venv
  it ends only the launcher, and the Python it started kept the lock).
- **The launchers call the project's own Python** (`scripts/v2t.bat`, `v2t.sh`), not
  `uv run`: a plain `uv run` syncs first and uninstalls the offline engine (CLAUDE.md,
  Syncing). They work from any folder: `config.BASE_DIR` and `.env` are found from the
  module's own path.
- **One JSON object on stdout, in UTF-8; progress on stderr.** The streams are
  reconfigured to UTF-8 at the start: a pipe on Windows gets the ANSI code page, which
  cannot write the "š" of a file name. Whatever goes wrong, the answer is still JSON
  (`status: failed`, `message`), never a traceback; the traceback goes to the log.
- *Checked live (2026-11-15, scratch folders, local `base`, synthetic speech, no OpenAI
  request):* an 8.7 s WAV → `transcript_<name>.txt` beside it in 9.5 s, row 1 in the
  scratch history; an MKV with `--srt --from 0 --to 0:08` → transcript and `.srt` beside
  it, row 2; the same command again → `exists`, exit 4; `pending` then lists nothing;
  `temp/` left with only the empty marker folder.
- *Checked live against the real OpenAI API (2026-11-15, with the owner's OK; scratch
  folders, synthetic English speech, $0.023 in all, 7 rows in the scratch history):*
  - a 9 s call, default model → `done`, $0.0005, the text right; `--max-cost 0.0001` →
    `needs_confirmation`, exit 4, no request made;
  - a 2:09 call in three one-minute parts (`SEGMENT_DURATION_MINUTES=1`), **the process
    killed once part 1 was back** (`taskkill /T`): no answer, nothing beside the
    recording, the marker left behind; a second process then saw no run and removed the
    marker; **the same command again** said "1 already done, resuming", sent two
    requests, not three, and saved one row whose cost counts all three parts;
  - `--verify`: "about 0:05 left, then the check with local Whisper", then "8 of 8
    paragraphs re-timed" in the notices and in the transcript's first line;
  - `--model whisper-1 --srt` → `.txt` and `.srt` beside each other;
  - a 23 s video of three slides with `--screens --screens-every 5 --title` → three
    `🖥️` notes placed at 0:00, 0:08 and 0:18, each quoting its slide's text, and a
    title in the row ("Q3 revenue and new platform roadmap actions"); $0.002 against an
    estimate of $0.005;
  - while a command ran, `any_active_run()` in another process said True.
  A killed command leaves its `temp/cli-*` and `segments-*` folders, as a killed page run
  does; they go after a day.
- *The page, seen in a browser after the move (same day, an isolated copy on port 8598
  with the scratch folders):* the rows the command line saved are in History; a run from
  the folder source showed "2:08 of audio in 3 part(s)", then "Transcribing part 1 of
  3… about 0:05 left" for each part, and the result with its cost; a Local `medium` run
  stopped with the toolbar's Stop came back as "The last run was stopped before it
  finished. Press Start to run it again." with Start enabled. The page's own Stop button
  was not pressed then (the click landed on the toolbar's, the same mechanism); it was
  in the countdown check the same day (UI / flow, second bullet).
- **The skill is in two parts: what is about the app is in this repo, the owner's folders
  stay outside it** *(2026-11-16, the owner asked whether a public skill would be of use)*.
  `.claude/skills/video-to-text/SKILL.md` holds the calls, what to do for each `status`,
  the estimate before a run, the check for lost speech and the rules (nothing starts
  unasked, recordings are confidential, trials use scratch folders). Reasons: the
  instructions sit beside the command they describe and change in the same commit
  (on 2026-11-15 the thin-first-part fix here needed three more commits in the other
  repo), and whoever clones the app has them. The owner's skill keeps only what this
  repo cannot know and sends Claude here for the commands; a personal skill of the same
  name takes the place of the project one in the owner's own sessions. No plugin or
  marketplace file: a project skill needs none, and nobody has asked to install it
  from elsewhere.
- **Claude drives the command through a skill; nothing runs on its own**
  *(2026-11-15, the owner; the skill was then wholly outside this repo)*. The owner's skill is
  `C:\Work\claude\skills\video-to-text\` (repo `work-workspace`, linked into
  `~/.claude/skills`): it knows what the app cannot — where recordings appear (OBS in
  `Videos`, Viber voice messages in `Documents\ViberDownloads\PTT`), which project's
  `Meeting` folder each belongs in, and that the pair is moved and renamed only after
  the owner's yes, the description going at the end of both names. It keeps its own
  tables of folders and adds to them as the owner says more. **No nightly or scheduled
  run over `pending`** — "noćni prolaz nećemo da radimo to zaboravi": a transcription
  starts when the owner asks for one. (`Videos` held 46 recordings without a transcript
  that day, many of them marked unimportant; a scheduled run would have transcribed
  them all.)
- **History follows a recording's new name, through a command, not the page**
  *(2026-11-17, the owner: "ostane ovako go zapamćen i onda nemam dobru sliku kada gledam
  istoriju")*. A recording is transcribed under the name its program gave it
  (`2026-11-16 13-54-36.mkv`); only afterwards, once the content is known, does the
  owner's skill add a description to the recording's and the transcript's names. History
  kept the bare name. `rename <old> <new>` changes `filename` (and `audio_path`, which
  for an audio file is the recording itself) on every row of that name, nothing else:
  the transcript, title, cost and `data/runs/<row>/` are keyed by row id or content, so
  they need no change. It matches by name because that is all a row stores of a video
  (its `audio_path` is the extracted WAV); a name made by OBS, Viber or a phone is
  unique enough, and `--id` narrows it when it is not. It refuses a new name that is not
  a recording (the transcript passed by mistake) and a new path that does not exist.
  `history` lists rows, so a caller can find the bare ones without opening the database.
  No rename box on the page: nobody asked, and the name on the page is already the AI
  title when the owner wants one.

### Live transcript *(2026-12-04)*

Asked for by the owner that day ("a transcript while the meeting runs, that I can select
whole and paste into a chat; only the sound matters; OpenAI's live model is fine even if it
costs more"), researched first (`docs/live-assistant-research-2026-12-04.md`: what Cluely
and its alternatives do, which engines take Serbian, what was measured on this laptop),
then built the same night to a written plan (`docs/live-mode-spec.md`, which also holds the
log of that night). What follows is why it is the way it is.

- **It is a draft, beside the recorded path, not instead of it.** A live model writes each
  word within a second and cannot go back; the recorded path has the guards for lost
  speech, the local cross-check and the saved parts. So the record of a meeting is still
  the transcription of its recording, and nothing of the live code touches `runs.run` or
  `transcribe.py`.
- **OpenAI's `gpt-live-transcribe`, over a plain WebSocket.** The owner's choice of
  engine: the key he already has, and one vendor for a client's audio. Checked against
  the API itself before any code (2026-12-04, about $0.004): it accepts `languages`
  `["sr"]`, `["mk"]`, `["hr"]`, `["bs"]` (58 codes, listed by the API's own error for an
  invalid one and kept in `LIVE_LANGUAGES`), `delay`, `prompt` and `keywords`; words come
  back 0.4 to 0.8 s after they are spoken, the whole turn 0.6 s after the commit. Soniox
  is one eighth of the price and lists Serbian too; it would be a second engine behind the
  same capture and file, not built. **`websockets` is a dependency** because the pinned
  `openai==1.75.0` has no client for transcription sessions (its Realtime client is the
  beta one, whose protocol OpenAI shut down in May 2026), and moving the SDK past 3.0
  changes its HTTP client under the rest of the app. A socket needs none of that.
- **The app decides where a turn ends, by loudness** (`live.PauseDetector`). The live
  model has no turn detection of its own: a fresh session even has server-side detection
  switched on, which this model refuses, so the first message switches it off. A frame of
  100 ms is speech when its RMS is at least 200 (of 32,767) and at least twice the
  room's own level, which is the quiet end (the third quietest frame) of the last ten
  seconds, speech included: people pause to breathe, and those frames are the room. A
  turn opens with the 400 ms before its first loud
  frame (or the first syllable is cut), is committed after 1 s of quiet (0.7 s until
  2026-12-05, see the next point), after 0.3 s
  once it is 15 s long, and at 30 s wherever it stands; a turn with under 300 ms of speech
  (a click, a cough) is cleared instead of committed. Loudness rather than a voice model,
  because the only one at hand (Silero, inside faster-whisper) comes with the optional
  offline extra, and a call's sound is clean: what the speakers play is exactly 0 between
  sentences, and this laptop's microphone reads 1 to 3 in a silent room. *Changed by the
  review of 2026-12-05:* the room's level used to be learned only from quiet frames
  outside a turn, and the bar was three times it. A steady hum above 200 was then never
  learned and was sent for ever in 30-second turns at the full price, and quiet speech
  under the bar was learned as the room and raised the bar further. Now a hum stops
  counting within seconds, and the factor is 2, low on purpose: sending some noise
  costs cents, missing quiet speech loses the meeting. *What would change this:* a real
  call. None of these numbers has seen one; they are constants in `config.py`.
- **A paragraph ends after one second of quiet, and a turn of one or two words does not
  stand alone** (2026-12-05, after the owner's first real session; he asked whether a
  later answer would give fuller sentences). That session, read as counts only: 9 of its
  29 paragraphs were one or two words. By the times of the paragraphs, most of them stood
  just before the next long paragraph or just after the one before, and one was followed
  by the next within a second. Two changes. **The pause is 1 s, up from 0.7 s**
  (`LIVE_PAUSE_MS`): a breath inside a sentence ends fewer turns, and the model gets the
  sentence whole. The cost is that a paragraph becomes final 0.3 s later; the words of an
  open turn are shown under the box meanwhile, as before. **A turn of at most two words
  shares a paragraph with its neighbour** when the quiet between them is at most four
  seconds (`LIVE_JOIN_WORDS`, `LIVE_JOIN_GAP_SECONDS`; `LiveTranscript._say`): said after
  a paragraph, it is added to it ("… the budget. Okay."); and what follows a paragraph
  that is so far only such words is added to it ("Okay. Let us look …"). Two turns of
  more words each are never joined, nothing is joined across a `⚠️` line or onto a text
  that came out of order, and a joined turn loses its own time in the file (the
  paragraph keeps the time it began; standard error still gets every turn with its own).
  The quiet is measured from where the earlier turn's speech **ended**, which the pause
  detector now says with each commit; measured from its start, a word after a long turn
  would never be close. **The blank line between two paragraphs is therefore written
  ahead of the second one, not after the first**: a paragraph must be able to grow, and
  the file is still only ever appended to (the page reads it every second, and a crash
  loses nothing); the session's end writes the last line end. *Not chosen:* holding a
  short turn back until the next one comes (text would appear late, in a live
  transcript), and a longer pause alone (by the same times it would have merged one or
  two of the nine). *What is not known:* both numbers. They come from where the short
  paragraphs stood in one English call of four and a half minutes, with the ends of
  speech estimated from word counts; by that estimate the 29 paragraphs would have been
  about 20, with no word or two left alone. No session has run with the new rule on real
  sound yet. The model's `delay` is a different thing (the bullet about the Live tab,
  below): it moves the moment a word appears, not where a paragraph ends.
- **Silence is never sent.** It is not paid for ($0.017 a minute counts sound sent), a
  session left running in an empty room costs nothing, and a model given silence is the
  usual source of invented text. `--max-minutes` (240) still bounds a session.
- **Speakers through WASAPI loopback, mixed with the microphone: one stream.** What the
  default output plays is recorded through PyAudioWPatch (a PyAudio build that exposes
  Windows' loopback devices), so a call in any app is heard with no virtual cable and no
  bot. It is the optional extra `live` (Windows wheels only), kept by `make sync` once
  installed, like `local`. The alternatives were looked at and left: reading the OBS
  recording while it is written works (measured, ffmpeg stays 1 to 2.6 s behind) but
  needs OBS running; a web page can ask for system audio only through the browser's
  picker, on every start; ffmpeg has no loopback input. Both inputs are converted to mono
  24 kHz and added **by what each has delivered** (`live._Aligner`): the two devices
  deliver in their own rhythm, and adding the pieces as they came padded the shorter one
  with silence in the middle of a sentence and stretched time (review of 2026-12-05;
  1,200 ms of sound became 1,400). A device that gave nothing for 300 ms counts as
  silent and is not waited for (a loopback device gives nothing while nothing plays);
  while both are silent, silence passes for the time on the clock; what was delivered
  while the session was busy comes in one piece, with no silence made up for it (that
  silence used to push every later paragraph's time ahead for good). Only the front pair
  of a surround output is used. The mix still carries what each device gave to it
  (`live.Sound`), which is all "who speaks" needs (next point): two sessions, one per
  device, would have been twice the price.
- **Who speaks is told from which device was loud, with no model** (2026-12-05 late
  evening; the owner: the microphone and the speakers are separate devices, so "me" and
  "them" could be had without another model). `live.PauseDetector` gets, with each frame
  of the mix, the speakers' and the microphone's own share of it. **A frame is the
  others' when the speakers are loud, and the owner's when only the microphone is**: the
  speakers decide first, because without a headset the microphone hears the call too. A
  turn is labelled with a side when at least three quarters of its voiced frames are
  that side's (`LIVE_WHO_SHARE`), else `Both`; its paragraph begins `(0:12) Me: …`,
  `Them: …` or `Both: …` (`LIVE_WHO_LABELS`), and a turn with no side known has no
  label. **A turn also ends where the other side takes over**, pause or no pause: after
  0.3 s of the other side alone (`LIVE_WHO_SWITCH_MS`) the open turn is committed where
  its own speech ended and the answer begins the next one. Those frames are held back
  for that long, so the first word of an answer is not sent as the end of the question;
  a shorter sound from the other side (a cough, a key) goes on in the turn as it was.
  Without this cut the labels would be of little use: a question and an answer that
  follows within a second were one turn. **A short turn is joined only to a paragraph of
  its own side**: by the rule of the point above, a "Yes." after a question had been put
  into the mouth of whoever asked. The question box's model is told what the labels
  mean and that they can be wrong (`ask.py`). It costs nothing: the same sound goes to
  the same one session. *What it cannot do:* tell the others apart from each other
  ("Them" is everybody in the call), or name anybody with the microphone off or from a
  recording. *Not chosen:* two sessions (one per device, twice the price, and the same
  speech twice when the microphone hears the speakers); an engine with speaker labels
  (Soniox, §5 P5), which would also tell the others apart. *Off switch:* **Mark who
  speaks** in Settings, `LIVE_WHO=false`, `--no-who`; then nothing of this runs and a
  turn ends only at a pause, as before. *What is not known:* everything about real
  sound. The rule has run on made-up tones in tests only. With loudspeakers, how far
  the microphone's echo lags the loopback is not measured: an echo that outlasts the
  speakers' own sound by 0.3 s would be taken for the owner answering and would leave a
  stray `Me:` paragraph that repeats the others' last word. That is the first thing to
  look at in a real call (§5), and the number to raise if it happens.
- **A session is a process of its own, seen through three files** in `temp/live/`:
  `session.lock`, held and locked while it runs (the operating system drops the lock
  however the process ends: the same reasoning as the run markers, whose `try_lock` in
  `checkpoints.py` became public for it); `status.json`, replaced in one step once a
  second; and `stop`, which any process may write. (Beside them, for a session the page
  started: `process.json` and `process.log`, its answer and its messages.) The status is
  the session's own from the first instant: `starting` while it connects, `failed` with
  the reason when the start fails, and its last write is tried again when a reader holds
  the file. Before the review of 2026-12-05 a new session showed the previous one's
  status for its first seconds, and an unexpected error left `running` behind for ever;
  such an error now ends the session as `failed`, with its text. One session at a time
  on a computer.
  Not a thread of the page: Streamlit reruns and reloads its script, and a meeting has to
  outlive a closed tab. The page starts `cli.py live` with no console window and in its
  own process group (Ctrl+C in the page's terminal must not end the meeting), so **it outlives the
  app too**: stopping the server does not stop it; Stop, `live --stop` or its longest
  time do (README says so). *Two limits of this, noted 2026-12-05 and lifted the same
  night (the last four entries of this section):* nothing else ended a session, so one
  that was forgotten listened for four hours; and a session started from the command
  line was the caller's own child, not a process of its own (the skill ran it as a
  background command of Claude's app). A key typed into the sidebar reaches it through the
  environment, never the command line, and as `LIVE_API_KEY`, not `OPENAI_API_KEY`: until
  2027-01-02 the session's own `.env` replaced that one, an empty line included, and now
  it would win over the file, while a typed key only stands in for a missing one. The
  page passes `--quiet`, so the meeting's text is not copied
  into `process.log`, and always says what its fields mean (`--any-language`,
  `--no-keywords` for an emptied one) instead of leaving that to `.env`.
- **Paragraphs are written in the order the turns were spoken**, whatever order their
  texts arrive in (OpenAI does not promise one): each commit's `item_id` is paired with
  the time its turn began, and a text waits at most 30 s for an earlier one. One
  `(M:SS) text` paragraph per turn, appended when final, so the file can be read by
  anything at any moment (an editor, a Claude Code session answering from it with the
  project's context). `SERBIAN_LATIN` applies as elsewhere. A session in which nothing
  was said leaves no file. **No committed turn disappears without a word** (review of
  2026-12-05): one whose text never comes leaves a `⚠️` line with its time (and its text
  is still written if it comes late); at the end of a session what has its text is
  written even behind a turn that has none; a line the file would not take is kept and
  tried again. A `⚠️` line is not counted as a paragraph of speech.
- **A lost connection is opened again while the session goes on.** The loop keeps
  running: time passes for the paragraphs to come, Stop is obeyed, the status says
  `connected: false` and the tab shows it. The first try comes after a second, each
  next wait is twice as long up to 15 s, for ten minutes; then the session ends with
  what it has. The place is marked with one `⚠️` paragraph per outage (a session that
  opens and dies within ten seconds is the same outage) and the turns that were on
  their way are given up; what is said meanwhile is neither transcribed nor counted as
  sent. *Before the review of 2026-12-05* reconnecting blocked the loop for five tries,
  about 15 seconds in all, and then ended the session: a Wi-Fi away for half a minute
  ended the meeting's transcript. OpenAI closes a Realtime session after 60 minutes, so
  a new one is opened between two turns once a session is 50 minutes old: **the new one
  first, then the old one closed**, so a renewal that fails keeps the session it has
  and is tried again 30 s later (it used to close first, and one failed connection
  ended everything). Closing waits one second for OpenAI's goodbye; the library's ten
  took about four in practice, at Stop, at the renewal and before every new try. A
  refused key or an empty balance ends the session instead (waiting would not help);
  the text so far stays.
- **The Live tab shows the text in `st.code`, in a box of fixed height that follows the
  newest text.** Measured before it was built: with a fragment redrawn every two seconds,
  a selection survives in `st.code` and `st.text` and grows with the text, and is lost in
  `st.text_area`; `st.chat_input` keeps a half-typed question. Checked again on the real
  tab with a real session: 181 selected characters became 342 while seven paragraphs
  arrived, in the same DOM node. **"Copy all" stands over the box, not in it**
  (2026-12-05, the owner's first real session): `st.code`'s own copy button sits at the
  top of the text and scrolls away with it, and the box follows the newest text, so in a
  meeting it was in reach only after scrolling all the way up. The button is an inline
  component (`st.components.v2`, no iframe), because a Streamlit button cannot reach the
  clipboard; it gets the text from Python at each redraw (not from the page), so it
  copies exactly the finished paragraphs as they stand, without the unfinished words
  under the box. It is registered at each draw, not once at import: the registry belongs
  to the running server, which a test that imports `app` found out ("not registered"),
  and the same definition given again is neither an error nor a warning. Not
  `st.code(height=…)`, which keeps its own button in place (seen 2027-01-02, on the
  finished transcript) but has no "follow the newest text". The fragment runs only while
  a session does. **The tab is offered only where the folder source is**
  (`_local_files_allowed`): a hosted copy would listen to its server's sound card with the
  owner's key, which an existing test of that rule caught. While a recording is transcribed on the same page, the tab's controls
  are locked and its view waits (fragments wait for the script thread); the session
  itself goes on, and a second browser tab shows it. The tab's fields and the chosen
  answer model keep their values through Start and Stop: their keys are assigned to
  themselves at the top of the tab, because a widget that is not drawn in a run loses
  its state and the tab draws either the form or the session (their first values come
  through the session state for the same reason, not through `value=`).
- **What is the same from meeting to meeting is in Settings, in the sidebar: the
  languages, the model's delay, and whether who speaks is marked** (2026-12-05 late
  evening, the owner's word: the default is Serbian, English and Macedonian for every
  meeting, and it must be a setting, so that he can change it and somebody else can put
  in their own). It replaces what was built two hours earlier, "the tab remembers the
  languages and the delay of the session it started last": with that, one call in
  another language changed what the next one started with. The three are kept in the
  `preferences` table, as the AI title's choices are, and stored when the field
  changes; the tab shows them in one line and says where they are changed, and keeps
  only what belongs to one meeting (names and terms, the microphone). **The default
  languages were `sr, en, mk`** (`DEFAULT_LIVE_LANGUAGES`) from that evening until
  2026-12-06, when the app's own default became "any language" and the three went into
  the owner's own Settings (the entry "The app itself names no language" below; the
  reasoning for a list, which follows here, still holds for his). The first real session ran
  with no language named, and five of its paragraphs came out partly in Cyrillic and
  Devanagari, in a call held in English. Whether naming three languages hears Serbian
  worse than naming one is not known (Macedonian is written in Cyrillic; nobody has
  compared). What the list is for is accuracy, not money, and the evidence for it is
  that one session: OpenAI's documentation (read 2026-12-05; spec §2) promises better
  accuracy and latency only for one named language, says nothing for a list or for none,
  and the live model does not report which language it took a stretch for; other
  vendors call a named language a bias, not a filter. A real call with the list has not
  been seen yet. So: keep the list, and no longer than the meetings are. An emptied field is kept as empty and means any language; a code the model
  does not take is not stored, and the sidebar says so. **The order is Settings, then
  `.env`, then the app's own** (`live.chosen_settings`), **and the command line follows
  it too**: a session the Claude skill starts must expect the same languages as one
  started from the page. (The earlier point "the command line does not read them" held
  while they were "what the page used last"; a setting is not that.) `.env` says "any
  language" with `LIVE_LANGUAGES=any`, because an empty line there means "not set" and
  would then have given the three (since 2026-12-06 a line left out or left empty gives
  any language too; `any` still says it in so many words). Names and terms are not kept: they belong to one meeting,
  and the other client's names should not be sent along with the next call. **The
  model's delay** has its five levels by OpenAI's names, `low` as before: the owner
  wants to try a higher one on a real call; its help says what it does and does not do,
  and that only `low` has been run here. The status file and the command's answer say
  which `delay` and `who` a session had. *Not built, the owner asked:* recognising the
  language in the first minute and sending only that one from then on. It would save
  nothing (the price is per minute of sound sent, whatever languages are named, and a
  live session reports no tokens), and his meetings move between the three within one
  call, which a language fixed at the start would get wrong.
- **Questions go to a chat model with the whole transcript, each time** (`ask.py`,
  `gpt-5.4-mini` by default): the transcript grows between questions, and an hour of
  speech is about 15,000 tokens, about a cent. Nothing is sent until a question is asked,
  nor over an empty transcript. One question waits at most 45 s and is retried once (the
  page draws nothing meanwhile), and its answer and cost are put into the session state
  before anything is drawn, so a click during the wait cannot lose a paid answer; a
  status that cannot be read for a moment does not start the questions anew.
  The answers' cost is shown on the tab and lives in the browser session only; it is not
  added to the History row.
- **A session that wrote text gets a History row** when it ends, named after its file
  (`live <date> <time>.txt`), with the cost in the shape a run's cost is saved in, so
  History shows it and a title can be made for it like for any row. `live --no-history`
  skips it.
- **Every cost of this mode is an estimate**: a live session reports no usage, so it is
  the sound sent times the price, marked `≈`.
- *Checked live (2026-12-04, scratch `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR`, real API, about
  $0.03 in all, synthetic English speech):* `live --from-file` on a 10 s clip (three
  paragraphs, right words, $0.0028); the capture on this laptop's own devices (speakers
  and microphone opened, 4.00 s of sound in 4.16 s) and a real session on the silent
  speakers (0 s sent, $0); a one-minute session read with `live --status` from another
  process, a second `live` refused, `live --stop` (the open turn finished, the lock
  freed); the tab in a browser (Start and Stop from the page, the growing box, the
  selection, Download, a question in Serbian about the English text answered in Serbian
  and correctly, $0.0003). *Serbian, on synthetic speech* (no Serbian voice is installed
  here, so a 24 s clip came from OpenAI's speech synthesis; two runs, about $0.02 with
  the clip): the text came back **in Latin script with its diacritics, every Serbian
  word right**, the English sentence in the middle right, and one error where the
  speaker went from English back to Serbian inside one stretch ("Ima li neko pitanje"
  became "Email ineko pitanje"); naming the languages (`sr`, `en`) or leaving them to the
  model gave the same text. ***Not checked***, because the house was asleep and the
  owner away: **sound really played through the speakers, a voice at the microphone, a
  real call, real Serbian speech** (accents, several speakers, a noisy room). Those are
  the owner's first try (§5).
- *After the review's fixes (2026-12-05, the same scratch folders, real API, about
  $0.03):* the one-minute English clip through `live --from-file`, read with `live
  --status` from another process (`running`, `connected`), a second start refused,
  `live --stop` (8 paragraphs, the open sentence finished); the Serbian clip again (the
  same text and the same one error at the switch of language; `--quiet` kept the
  paragraphs off standard error); the capture source on this laptop's devices with a
  two-second stall put into the reading (6.8 s of sound in 7.2 s with the devices'
  set-up, the two seconds delivered as one piece, no silence made up); the tab in a
  browser: a session started from the command line shown growing, a question answered
  by the nano model, Stop (the chosen model and the questions stayed), then Start from
  the page with `SR; en` typed and the microphone off (running in four seconds,
  `languages` `sr`, `en` in its status), Stop, the fields still as typed. **Still not
  checked: both devices delivering at once** (a call playing while somebody speaks),
  which is what the new mixing is for, and everything in the paragraph above.
- **A session ends by itself once nothing has been said for ten minutes** *(2026-12-05,
  the owner: "if nobody says anything for three minutes it should stop by itself, or
  two, or whatever you think"; candidate A1 of that day's research)*. Ten, not two or
  three: silence is not sent, so waiting is free, while a stop in the middle of a
  meeting (somebody shares a screen and everybody reads; a break; waiting for the others
  to join) loses the rest of it, and nothing documented for a desktop tool is shorter
  than five minutes (Pluely 5, Jamie 10, Granola 15). The number is his to change:
  **Stop after this many quiet minutes** in Settings (kept in the preferences, 0 for
  never), `LIVE_QUIET_STOP_MINUTES`, `--stop-after-quiet`, in that order of precedence,
  like the other live settings; `live.chosen_settings()` now returns a small dataclass,
  because a fourth and a fifth value in a tuple would have broken every caller again.
  *What counts as speech:* a turn that became text, and also one whose text never came
  (failed, lost with the connection, given up): only a turn OpenAI answered **with no
  words at all** is not speech. Counted from the last loud frame, as the detector does
  for a pause, a door or a keyboard would hold a session for ever; counted only from
  written text, a meeting whose texts stopped coming back would be ended while people
  talk. The clock is the session's own (the sound that has passed), not the wall's.
  While a turn is open or waits for its text it is not quiet; the minutes a lost
  connection was away are not counted, then or afterwards (nobody was listening; an
  outage has its own end after ten minutes). Only for the capture source: a recording
  ends by itself. The end is `stopped` with a `message`, and a session that never heard
  one word says that it may have listened to the wrong device and names `live --check`.
  The status carries `quiet_seconds` and `quiet_stop_minutes`, so the tab, the window
  and Claude can say "quiet for seven minutes, stops at ten". **What it cannot catch:**
  a video, a podcast or a song with words after the call; the four-hour limit and the
  window are for that (research §3, A6 would be the real answer). *Tried 2026-12-05
  22:36 on this laptop's devices with a pretend connection (no request):* started with
  `--stop-after-quiet 0.5`, ended by itself after 31.3 s with the wrong-device message.
  **Not seen: a real call.**
- **`live --detach` and `live --wait`: a session that outlives whoever started it, and
  a command that returns when it is over** *(2026-12-05, A2)*. Until now only the page
  started a session apart; from the command line it was the caller's own child, so it
  ended with the terminal, and with Claude's background command. `--detach` uses the
  page's own start (`live.start_detached`, the `Popen` part lifted out of
  `start_process`) and answers `started`. **The child's options are built again from
  what was understood, not passed on as typed:** argparse accepts `--det` for
  `--detach`, and a filter on the typed word would have let it through to a child that
  detaches a child, without end; paths are made whole because the child runs in the
  app's folder; what this terminal can refuse (a wrong language, an existing `--out`,
  no key) is refused before anything starts. `--wait` returns when no session runs any
  more, with **the session's own answer**: a session started apart writes it to
  `process.json`, which is emptied at each such start and is taken only when its
  `started_at` is the latest status's (a session frees its lock before it has made its
  History row, so the answer is waited for, up to 20 s; since 2026-12-06 up to three
  minutes, and only while the session's process is there: the entry on the title at the
  end of a session, below); for a session run in a
  terminal the answer is made from its last status, with the History row found by the
  transcript's name; and a status that still says `running` while nothing runs is
  reported as `failed`, "ended without saying how", instead of waited on. `live --stop
  --wait` does both in one command. The skill starts a meeting with `--detach` and
  leaves `--wait` in the background: its return is what wakes Claude, with why the
  session ended. *Tried the same night:* the session was still running, and was seen by
  `live --status`, after the command that started it and its whole tool call had ended;
  `live --wait` from another process returned its result. **Not tried: Claude's desktop
  app closed while a session runs** (the owner's check, §5).
- **A small window says that this computer is listening, and has Stop** *(2026-12-05,
  the owner: "let it signal to me somehow that it is running, so that I can switch it
  off at the end of the meeting"; A3)*. `live_window.py`, **a process of its own** that
  the session's process starts (so it is there whoever started the session: the page,
  a command, Claude) and that is tied to the session only through the state folder: it
  reads the status once a second and asks for a stop as any other process does. A
  fault in a window can therefore not end a meeting's transcript, and `live.py` stays
  free of windows as it is of Streamlit. Tk, from the standard library: no dependency.
  It knows **its** session by the process id the status now carries (`pid`), so the
  status of the session before, read in the instant a new one takes the lock, is not
  shown as this one's, and a second window leaves when another session starts (a venv's
  `python.exe` on Windows is a launcher: the id in the status is the interpreter's own,
  which is the one that matters). What it shows is decided by `view()`, a function of
  the status alone, and that is what the tests look at (CI has no screen). The newest
  words are in it on purpose: the commonest failure in every tool looked at is a
  session that hears nothing, and a window that only said "listening" would hide it.
  *Measured on this laptop, 22:34 to 22:40:* **left out of screen capture**
  (`SetWindowDisplayAffinity`, Windows 10 2004 and later): its colour was in 84 to 89 %
  of the pixels of 19 grabs of its own rectangle, and in 0 % of 19 after the call (a
  GDI grab; Teams' own sharing not tried). **It took the keyboard when it appeared**
  (the window in front changed to it), which in a call would swallow what is typed into
  the chat: it now gives the keyboard back to the window that had it and carries
  `WS_EX_NOACTIVATE`, and the same check then showed the window in front unchanged.
  Sharp text on a scaled screen needs the process declared DPI-aware before the first
  window. Two lines of fixed height while it listens, so it does not change size with
  every word. **After Stop it goes by itself; after an end nobody asked for (by itself,
  a failure, a process closed from outside) it stays until it is closed, and says why:**
  that is the notification. *No Windows toast:* Focus assist hides toasts in a call
  and while a screen is shared, without a dependency it would arrive under PowerShell's
  name, and Claude is woken by `--wait` anyway. It turns amber two minutes before the
  quiet stop and when the connection is away; any word resets the count, so there is no
  "keep listening" button. ✕ closes the window and leaves the session. Where it was
  dragged to is kept (the `live_window_at` preference) and used while that place is
  still on a screen. Off with **Show a small window while it listens**,
  `LIVE_WINDOW=false`, `--no-window`. **Not tried: a click with a real mouse on Stop
  (the button was pressed from the program), a second monitor, Teams' sharing.**
- **`live --check` and "Test the sound": what does each device give** *(2026-12-05,
  A4)*. Five seconds of the same capture a session uses, each device's loudest frame
  and how long it was loud, against the level that counts as speech (and at least
  `LIVE_MIN_SPEECH_MS` of it: a click is not a microphone that works). The answer names
  the devices, which is what a user can act on. **Silent speakers are not called a
  fault:** a loopback device delivers nothing at all while nothing plays, so the words
  are "play something and check again", and only then "it plays through another output
  device". Nothing is sent and no key is needed. The page runs it as a command of its
  own (`live.start_check` since noon of 2026-12-06, which does not wait for it; until
  then `live.check_process`, which did): the capture library is native code, and a
  fault in it inside the page's process would take the page down. It can run while a session does
  (tried: Windows lets several listen at once). *On this laptop, a quiet room at night:*
  both "not heard", the speakers at no signal and the microphone at −56 dBFS, with the
  two devices named.
- **The sidebar's Live section shows the languages; the rest is under "More live
  settings"** *(2026-12-05, the owner: "Settings is getting crowded; can only the
  important things stay there")*. Two settings came with this pass (the quiet minutes,
  the window) and would have made five controls of three. What is set once and left
  alone (the delay, the labels, the quiet minutes, the window) is in a collapsed
  expander; the Live tab still says in one line what is set. The rest of the sidebar
  was not touched that night; it was shortened on 2026-12-06 (the entry after the next
  two). The
  page tests that counted every expander on the page now count the main area's.
- **The app itself names no language; the owner's three are in his own Settings**
  *(2026-12-06; the owner, 2026-12-05 22:10: "they should stay with me locally, and
  whoever takes the repo sets what they want", and 2026-12-06: "do all the
  proposals")*. `DEFAULT_LIVE_LANGUAGES` is empty: three languages as the default of a
  public repository made anybody else's meeting come out as Serbian, English or
  Macedonian until they found the field. His `sr, en, mk` are a row of the
  `preferences` table of his own database, which Settings read first, so nothing
  changes for him. *What was found when it was written there (08:58):* `live_languages`
  was stored, **empty**: he had emptied the field that morning to see whether a running
  session takes the change (it does not; a session keeps what it started with). The
  three were written over the empty value on his word of the same message, after a
  copy of the database (`Connection.backup()`, integrity ok, 308 rows before and
  after; `data/transcriptions.db-backup-2026-12-06-085903-before-live-languages`). A
  page that was open at that moment keeps the emptied field until it is loaded again.
  `LIVE_LANGUAGES` not set, set empty or set to `any` all mean any language now.
- **A live transcript gets its AI title when its session ends, by the setting that
  names recordings** *(2026-12-06; the owner asked on 2026-12-05 for "a checkbox that
  names the meeting with a small model when I press Stop")*. No new checkbox: the
  sidebar's **AI title** says "name each transcript from its content", and a live
  transcript is one. The session's own command asks for the title right after it made
  its History row (`cli._live_title`), so it happens the same way whoever started the
  session and however it ended: the page, the small window, a command, Claude, the
  quiet stop. `live --title` and `--no-title` decide it for one session, as they do for
  `transcribe`; `--title` with `--no-history` is refused (there is no row to name).
  **One function for a saved transcript's title** (`titles.title_saved`): the request,
  the cost added to the row (also when no title came back, since it was paid), a failed
  request leaving the title the row had. The button in History uses it too, where the
  same lines stood in `app._retitle`; a third copy would have drifted. A title that
  cannot be made leaves the session as it ended (`stopped`, exit 0) with a line in
  `notices`, the field `transcribe` already has; the answer also carries `title`.
  **`live --wait` and the title:** the title is asked for after the session's lock is
  free, so the session's answer comes that much later, and a title request may take a
  minute and is retried. The wait for the answer is therefore three minutes at most
  (`LIVE_ANSWER_WAIT_SECONDS`, was 20 s) **and lasts only while the session's process
  is there** (`live.process_alive` on the `pid` of its status): a session that was
  killed leaves an empty answer file for ever, and waiting three minutes for that would
  be worse than the 20 s it used to be. *Tried 2026-12-06 09:09* with a pretend
  connection and a made-up title that takes 5 s: `--wait` returned 20 s after the
  start with `done`, the row and the title; after a session whose process was killed
  it returned in 2 s with "ended without saying how". The page and the small window do
  not wait for the title: they show the session as ended at once, and History has the
  title a few seconds later. **With the AI title off, nothing is asked** (the owner's
  is off, so for him nothing changes until he switches it on or a session is started
  with `--title`); and while it is off the page shows no titles at all, so a title
  made with `--title` is in the answer and in the row but not in History's list.
- **The sidebar says the key in one line and shows the title model only when titles
  are on** *(2026-12-06, the rest of "Settings is getting crowded"; later that
  morning the sidebar itself became the Settings tab, where both still hold)*. The green box
  "OpenAI API key loaded from environment" was the largest thing in the sidebar and
  said the usual state; it is a caption with a key icon now. **Title model** was drawn
  disabled while titles are off; it is not drawn then (its key is kept alive in the
  session meanwhile, because the button in History uses the chosen model also while
  titles are off, and a widget that is not drawn loses its state).
- **The tabs are Transcribe, Live, History** *(2026-12-06; the owner asked on
  2026-12-05 whether History should be last)*. The two tabs that make a transcript
  stand together, and History, where both end up, is last. Where Live is not offered
  (the page can be opened from elsewhere) the tabs are Transcribe and History. *Since
  later that morning a fourth tab, Settings, stands last (the next entry).* The
  README's three screenshots and `demo.gif` still show the old order and the
  sidebar; the Settings tab is decided and built now, so they can be retaken once
  (§5, "Rough edges of what was built later on 2026-12-06").
- **Settings is a tab of its own, the last one; there is no sidebar** *(2026-12-06,
  the owner: "a new Settings tab, with all the settings in it"; recommended the same
  morning, built on his word)*. The sidebar held only what is set once (the key, the
  AI title, the live settings, the working files), had grown crowded enough that half
  of the live settings were folded under "More live settings", and took a fifth of
  the page from every other tab. On the tab everything stands in the open, in two
  columns of boxes: the key, the AI title and the Serbian script on the left; the
  live transcript's settings and the working files on the right. Tabs: Transcribe,
  Live, History, Settings; without Live (a page that can be opened from elsewhere),
  no live settings either. **Wherever an older entry of this document says "the
  sidebar" or "More live settings", the Settings tab is meant since this day.**
  Three things that are not obvious: **(1) the tab is filled first and shown last.**
  `main()` writes into `tab_settings` before the other tabs, as the sidebar was drawn
  before them. A widget that is not drawn in a run loses what was typed into it, and
  Start on the Live tab starts the script anew from its middle: drawn last, the
  settings' widgets would be skipped by that run, and a key typed for the session,
  which is kept nowhere else, would be gone. **(2) The working files are still drawn
  at the end of the run**, so that their size includes what the run prepared:
  `render_settings_tab` returns an empty box of the tab, and `main()` fills it last.
  **(3) The messages that pointed at the sidebar point at the tab** ("add it on the
  Settings tab"), in `app.py`, `runs.py`, `live.py` and `openai_api.py`, since the
  command line prints some of them too.
- **The pause that ends a paragraph is a setting, and it is the pause detector's own
  pause, not a joining of finished paragraphs** *(2026-12-06, the owner after
  dictating to it: 1:41 of his speech came out as 13 paragraphs, "everything is a
  new paragraph, and it is not one")*. One second of quiet ended a turn; he stops for
  longer than that in the middle of a sentence, to think. **"A paragraph ends after
  a pause of (seconds)"** (on the Settings tab that morning, on the Live tab since
  noon: "What is set for one session" below), 0.5 to 5 in steps of a half
  (`LIVE_PARAGRAPH_PAUSE_*` in `config.py`), `LIVE_PARAGRAPH_PAUSE` in `.env`,
  `live --paragraph-pause`; the default stays one second (which value suits him is
  his to try: 1.5 and 2 are the candidates). **Why at the detector** (`PauseDetector(
  pause_ms=…)`) **and not by writing several turns into one paragraph:** a turn is
  what OpenAI is asked to transcribe as one piece. Joined afterwards, a sentence cut
  at a one-second pause stays two pieces transcribed apart, each with its own capital
  letter, full stop and, as his text showed, its own script; with the longer pause
  the model gets the sentence whole. The words still appear as they are said (the
  deltas come while the sound is sent, the tail), so a longer pause delays only the
  moment a paragraph is final. **What it does not change:** once a turn is 15 s long
  it ends at 0.3 s of quiet, and at 30 s wherever it stands (a monologue must go on
  giving final text), and a turn ends where the other side takes over; the help says
  so. **Since 2026-12-07 a turn that ended by those 15 or 30 s is no longer the end
  of its paragraph** ("A paragraph ends at the pause…" below): the first whole
  meeting showed that fluent speech reaches them before any pause, and there the
  joining of turns that was rejected here for sentences cut at a pause is the lesser
  evil, because the turn has to end for its text to come at all. The quiet at the
  end of each turn is sent, so a longer pause sends a little
  more quiet per paragraph and makes fewer paragraphs. A session's status and answer
  carry `paragraph_pause`.
- **A session can be paused, and a moment of it marked; both are asked through a
  file, as Stop is** *(2026-12-06, recommended and built the same morning)*.
  **Pause** (`live.request_pause`: a `pause` file in the state folder, removed by
  `request_resume`): the session goes on running and keeping time, hears nothing and
  sends nothing; the sound only moves the clock (`PauseDetector.skip`, as while the
  connection is away), so the paragraphs after the pause carry the right time. **The
  turn that was open when the pause came ends there** and still gets its text:
  without that it would have gone on after the pause as one paragraph across it. The
  transcript says where it was paused and where it went on (`⏸️ (12:10) Paused: …`,
  `▶️ (15:42) Listening again.`), so a reader knows that what is missing between
  them is missing on purpose. **A pause counts as quiet:** the quiet minutes go on
  running, so a session forgotten while paused ends by itself like any other (its
  message says it was paused); the cost of that choice is a break longer than the
  quiet minutes, which ends the session. The status says `paused`; the page and the
  small window read the file itself (`live.pause_asked`), so a press shows at once
  and not at the status's next second. `live --pause` / `--resume` wait up to three
  seconds for the status to agree (`live.set_paused`) and answer `paused` /
  `resumed`. **Mark** (`live.request_mark`: a line added to a `mark` file, which the
  session takes by renaming it first, so a mark made while it reads starts a new
  file): a line of its own in the transcript, `📌 (12:34) Marked.`, with a few words
  beside it from the command line (`live --mark "the price"`, cut to 200 characters);
  the button in the window marks without words (the page had one too until noon of
  that day: "Mark is not on the Live tab" below). **Where a line that
  is not speech goes:** after every turn that began before it, so a mark made while
  somebody speaks follows what they said even though that text arrives later, and
  before a turn that began after it even when that turn's text is there first
  (`LiveTranscript._write_notes`; the end of a session keeps the same order). Such
  lines are not counted as paragraphs. Leftovers of a session that was killed (a
  pause, a mark) are removed when the next one starts. *Tried 2026-12-06 10:11 to
  10:19 with a pretend connection, a synthetic recording and the real loop:* by
  commands, by the page's buttons and by the small window's own.
- **A sound check answers device by device, what was heard first** *(2026-12-06: the
  owner spoke during the test, nothing was playing, and one yellow box that began
  with "Nothing was heard from the speakers" read as "this does not work"; the
  microphone's "hears you" was its last sentence)*. `check_sound` returns `parts`:
  one entry a device with a `level` — `ok` (it gave sound), `note` (the speakers
  played nothing, which is no fault: a loopback device gives nothing at all while
  nothing plays) or `problem` (the microphone gave nothing, or none was found) — and
  its `message`; `message` is those in one. The page draws a line a device, green,
  blue or yellow. Speakers that gave a signal too quiet to count are told apart from
  speakers that gave none.
- **Serbian in Latin script is a switch in Settings; what is chosen there comes
  before `SERBIAN_LATIN`** *(2026-12-06: the first real Serbian speech the live
  transcript heard came out partly in Cyrillic and partly in Latin within one
  sentence, and the switch was in `.env` only)*. `db.preference_on(
  PREFERENCE_SERBIAN_LATIN, settings.serbian_latin)`, read by the pipeline of a
  recording (`transcribe.py`) and by a live session when it starts. Off by default
  as before, and not switched on for the owner: his meetings are also in Macedonian,
  which shares the letters Serbian is recognised by and would come out in Serbian
  Latin; the checkbox's help says so.
- **A live transcript's History entry can be renamed, and Claude names a session
  that way when the AI title is off** *(2026-12-06, the owner: "even with the title
  setting off, when I run it through Claude let it give it a title; write that in the
  skill")*. With the AI title off the page shows no titles at all, so a title made
  with `--title` would be stored and not seen; a description at the end of the file's
  name is seen everywhere, costs nothing, and is what his private skill already does
  for recordings. `rename` took recordings' names only; a live transcript's entry is
  named after its own `.txt` file, so `rename` now takes a `.txt` name on both sides
  (and refuses a mix: a recording's entry never gets a `.txt` name, a live one keeps
  it). Given the file's new path, the last session's status follows it
  (`live.transcript_moved`), so the Live tab still finds the text instead of saying
  that it is no longer there. Both skills say when and how.
- **The small window has Pause, Mark and Copy all under its text; the copy goes
  through Windows' clipboard, not Tk's** *(2026-12-06, the owner asked for more
  controls on it, "as in Cluely")*. (Where they stand changed on 2026-12-07 at 22:23:
  Pause is a sign in the short row, Mark and Copy all are over the opened
  transcript; "Short, grey, round…" below. And at 23:50: Mark and Copy all are
  in the row as well; "Everything at the right…" below.) The three that are reached for in the middle of a
  call without going to the page; all of them are always drawn, so the window keeps its
  size, and one that has nothing to do just now cannot be pressed (since that evening
  Mark is there only once it is switched on in the Live tab's Settings box: "Mark is
  not on the Live tab" below; since 2026-12-07 there is a fourth, which opens the transcript
  (**Transcript ▼**, first called Show all): "The small window has a frame…" below). A button says
  what it did for two seconds ("Marked", "Copied"). **Copy all through
  `SetClipboardData`** (`live_window.to_clipboard`): *tried 10:15*, with Tk's own
  clipboard the button said "Copied" and the clipboard was empty once the window had
  closed, eight seconds after Stop; what Tk puts there goes with its process. Not
  built: the unfolded second size of the window with the last lines and preset
  questions (candidate B1), which is what Cluely's panel is; and no settings in the
  window, they are set once.
- **The session that ended last is one closed line on the Live tab unless this page
  saw it run** *(2026-12-06, the owner: "I close the app and start it again, and the
  previous recording is still on Live; is that meant?")*. It was meant (the text must
  survive a closed tab) and too much (a meeting of an earlier day is not what the tab
  is for). Open, with its text, download and questions, when this browser session saw
  the session running or started it (`live_watched` in the session state, set by the
  running view and by Start); otherwise an expander's closed line with when it
  started, how it ended, its length and cost. Its transcript is in History either
  way.
- **A running session says on the tab what it started with** *(2026-12-06: the owner
  emptied the languages and changed the delay in the middle of a session to see
  whether it takes the change; it does not)*. The line under its buttons names its
  languages, pause, delay and labels, and says that a change on the Settings tab
  holds from the next Start. Changing a running session's languages or delay was not
  built: it would need a second `session.update`, and whether the live model takes
  one has not been tried. (The pause that ends a paragraph can be changed since noon
  of that day; it needs nothing of OpenAI.)
- **Stop and Pause are drawn inside the part of the tab that redraws itself**
  *(2026-12-06)*. Stop used to be drawn above it. A pause can be made in the small
  window or by a command, and a button drawn outside would go on saying "Pause" over
  a paused session until the next full run of the page. (Mark stood in that row
  until noon.)
- **One sign for the app** *(2026-12-06, the owner showed the two)*: the browser's
  tab carries `assets/icon.png`, the picture of the Desktop shortcut, instead of an
  emoji (`APP_ICON_PATH`; a copy without the picture keeps the emoji).
- **What is set for one session stands on the Live tab, and each setting has one
  place** *(2026-12-06 noon, the owner after dictating through it for the first time:
  "can the settings that matter be on the Live tab itself, so that I can click and
  set them right there", and whether the sidebar should come back beside the Settings
  tab so that everything is in two places; recommended against two places, built on
  his "da, kreni")*. A setting drawn twice is two widgets that have to be kept in
  step by hand (a widget that is not drawn in a run loses its value, which the
  morning's pass had tripped on), and the sidebar takes the width he had asked back
  that morning. Of all the live settings only one is touched from session to
  session: **the pause that ends a paragraph** (dictating wants 2 to 3 s, a meeting
  about 1). It moved from Settings to the Live tab, beside the names and above the
  microphone's box. The languages, the model's delay, the labels, the quiet minutes
  and the small window stay on Settings: set once. The tab's line of what is set no
  longer names the pause, whose field is right there. *(That evening the set-once
  settings moved into the Live tab's own Settings box: the next entry.)*
- **The live settings are one box on the Live tab, closed until opened** *(2026-12-06
  17:37, the owner: "a folding box called Settings on the Live tab, where I set
  everything and close it, and such boxes on every tab with that tab's own
  settings?"; recommended at 17:53 for the Live tab only, built on his "da, kreni" at
  18:02)*. Still one place a setting: the block left the Settings tab, which keeps
  what holds for the whole app (the key, the AI title, Latin script, the working
  files; Latin script moved to the right column, so that the two columns are even).
  **First on the tab, under its heading, in the same place idle and running**, and so
  drawn before anything on the tab that starts the page anew (Start, Stop, the sound
  test): its widgets are drawn in every run. `st.expander(..., key="live_settings")`
  with the default `on_change="ignore"`: the widgets of a closed box still run (their
  values are kept), and the browser keeps it open or closed through the reruns, seen
  on a copy through a change, a session that started and ran, and Stop. The loop that
  keeps `_LIVE_WIDGET_KEYS` alive runs before the box: Streamlit refuses a key that is
  assigned after its widget is drawn. **Outside the box** only what is touched from one
  session to the next: the pause that ends a paragraph (a running session takes it)
  and the microphone. **The names' field went into the box, and its switch went**: in
  a closed box nothing is in sight, so there is nothing left to hide (next entry).
  **Not on the other tabs:** Transcribe has its choices in its own steps already, and
  History has none. **Since 18:39 of that day everything is in the box** *(the owner
  at 18:28, of the pause and the microphone: "move this up into the settings"; and of
  the three sentences over Start: "too much, maybe one or two short sentences")*: the
  pause and the microphone's box went in too, so the form over Start is one short
  line ("Writes down a call as it happens, from the speakers and the microphone."),
  the line of what is set (which names the pause again, as its field is no longer
  beside it), the cost, and Start with Test the sound. The pause is changed in the box
  while a session runs as well: the box stands over the running session and its
  callback asks the session as before; the running view no longer draws the pause
  beside its lines (one place). The microphone stays a choice of this page only (on
  until switched off, until the page is opened anew; `--no-microphone` for the
  command line): it was not kept before either, and the help says so.
- **The names for the model are kept, and their field can be hidden** *(2026-12-06
  noon, the owner: "what is this for? it looks of little use, I do not know what it
  is for"; and while it was being built: "make it an option that can be switched off
  so that it is not seen")*. The field's words went to the model as `keywords` and
  were kept only while the page was open, so they were to be typed before every
  meeting, and neither its label nor anything beside it said what they do. Now it is
  called **Names and terms to write correctly**, its help says what the model does
  with them, and what is typed is kept like a setting (the `live_keywords`
  preference, stored on change). `live.chosen_settings().keywords`: what was typed on
  the page (an emptied field is a choice too), else `LIVE_KEYWORDS`; the command line
  takes the same when no `--keyword` is given. **Offer names and terms on the Live
  tab** on Settings (`live_keywords_shown`): switched off, the field is not drawn and
  **no names are given to the model**, by the page and by the command line alike
  (`--keyword` still wins): a field out of sight that went on sending what was once
  typed into it would be a surprise. **Not measured:** how much the names help on his
  speech. **Hidden until asked for** *(2026-12-06 17:37, the owner: "make it off by
  default"; he had already switched it off himself)*: a `live_keywords_shown` that
  was never stored means hidden, unless `LIVE_KEYWORDS` names some (whoever put names
  into `.env` wants them, and a hidden field would drop them without a word). His
  stored choice was `off` already, so nothing changed for him. **The switch is gone
  since 18:18 of that day** (previous entry): the field is in the Live tab's Settings
  box, closed until opened, and what is typed there is always given (`--no-keywords`
  still gives none for one session). A stored `live_keywords_shown` is no longer
  read; his was `off`, with no names kept and none in `.env`, so still none are given.
  **The field is gone from the page since 18:39 of that day** *(the owner at 18:28,
  with a picture of it: "hide it completely, I do not need it")*: names come from
  `LIVE_KEYWORDS` or `--keyword` only, and a stored `live_keywords` is no longer read
  either, by the page or the command line (names out of sight must not go on being
  sent; his was not stored). `--keyword`'s help says `default: LIVE_KEYWORDS`. Brought
  back, it would be a field in the Live tab's Settings box. **Filled since 2026-12-07
  evening** *(the owner, after his first whole meeting: "maybe the words are useful
  after all… fill them in yourself from the mistakes of this recording")*: his `.env`
  now carries seventeen in `LIVE_KEYWORDS` (thirteen first names, four systems),
  written by a script that shows nothing else of the file. Which names: the words the
  meeting's transcript writes with a capital letter, grouped by like spelling; how
  they are spelled: as his project documents spell them (counted there, not guessed
  from the sound). No names are written in this repo (it is public; `.env` is not in
  it). The code did not change: the function was never taken out, only its field. A
  page that is already running keeps the settings it read when it started, so the
  names reach sessions started from the page **after the app is started anew**; the
  command line reads them at once. Still **not measured** how much they help.
  **The field is back since 2026-12-08 02:35** *(the owner at 23:50 the evening
  before: "can we bring that back"; at 01:56: "what do you think, should we bring
  this back from env to settings"; at 02:19: "put the names field back in
  Settings")*. Why: with the names in `.env` alone, seventeen were given to every
  session and nothing on the page showed it, and changing them before a meeting
  meant opening a file and starting the app anew. Now **Names and terms to
  recognise** is a text area in the Live tab's Settings box (closed until opened,
  so still out of the way), as tall as its names, and it shows exactly what a
  session is given: until it is changed, what `LIVE_KEYWORDS` names; once changed,
  what was typed, kept as the `live_keywords` preference again
  (`live.PREFERENCE_KEYWORDS`), stored on change. An emptied field is a choice
  (no names, whatever `.env` gives), as with the languages. What is typed is read
  by `live.typed_keywords`: commas, semicolons or new lines between the names,
  each given once (capitals aside), and the field then shows them as kept. The
  line over Start says how many are given ("17 names and terms"), so it is seen
  without opening the box. `chosen_settings().keywords` is the box's, else
  `.env`'s, for the page and the command line alike (`--keyword` still replaces
  the list for one session, `--no-keywords` gives none); a change holds from the
  next Start, with no restart, because the preference is read from the database
  each time. **Why the old stored name again:** a `live_keywords` kept before
  2026-12-06 comes back into the field, in sight and editable, which is what its
  owner typed; the reason it was no longer read (names out of sight must not go
  on being sent) is gone with the field in sight. His was not stored, so his
  field shows the seventeen of `.env` and nothing is stored until he changes it.
  The switch that once hid the field (`live_keywords_shown`) stays unread. A
  running session's line does not say its names (the status does not carry
  them). No names are in this repo: the tests use made-up ones.
- **The pause that ends a paragraph can be changed while a session runs; nothing
  else can** *(2026-12-06 noon, the owner asked whether settings could be changed
  during a session)*. It is the one setting whose effect is seen only while the
  session listens (every sentence a paragraph of its own), and the one that needs
  nothing of OpenAI. Asked like Pause and Mark, through a file:
  `live.request_paragraph_pause` writes the seconds into `paragraph` in the state
  folder, in one step; the session takes it at its next look
  (`_Runner.take_changes`: renamed first, read, removed, as marks are; a value the
  app does not take is passed over), sets the detector's pause
  (`PauseDetector.set_pause`; the turn that is open is judged by it too) and says
  its status at once. `paragraph_pause` in the status is the one in force, and a
  session's answer names the one it ended with (`LiveResult.paragraph_pause`). On
  the page the same field (`live_pause_box`) stands in the start form and beside the
  session that runs; a change is stored as the preference and asked of the session.
  `live --change-paragraph-pause SECONDS` answers `changed` once the status agrees
  (up to three seconds, like `--pause`). **A separate option, not `--paragraph-pause`
  given again:** that one starts a session, and whether a command starts one or
  changes one must not depend on whether one happens to run. **Not built:** names,
  languages or delay changed mid-session (a second `session.update`, not tried on
  the live model; a reconnect would do it at the cost of a second's gap), and the
  microphone switched on or off (a device opened mid-session; Pause covers most of
  that need).
- **How loud each side is: in the status, on the tab, in the small window**
  *(2026-12-06 noon, the owner asked whether the sound test is needed at all, and
  for "something that moves with the loudness")*. A session that listened to the
  wrong device showed only as a transcript that stayed empty, which is why the test
  existed. A session's status now carries `levels`: each device's loudest tenth of a
  second since the status before, in dBFS, under `speakers` and `microphone`
  (`recording` for `--from-file`); null for a device is no sound at all (a loopback
  device while nothing plays), and the whole is null while the session does not
  listen: connecting, paused, over. `live.level_share` puts a level on a bar
  (−60 dBFS empty, −10 full: `LIVE_LEVEL_FLOOR_DBFS`, `LIVE_LEVEL_FULL_DBFS`) and
  `live.level_loud` says whether it counts as speech (the detector's fixed level,
  −44 dBFS; the room's own level, which the detector also weighs, is left out of
  it). The tab draws two bars under "Listening since …" (grey under the level of
  speech, green from it on); the small window draws "Them" and "Me" above its small
  buttons, which makes it 22 px higher (400×157 where it was 400×135). **Once a
  second, with the status:** enough to see that a side arrives, and no extra work
  through a meeting of hours. **The bars are a component of the page's own**
  (`_level_meter`, as "Copy all" is): its script keeps the bars and only moves
  them, so they glide (a CSS transition) instead of being drawn anew at every look.
  *Measured in the browser, 12:07 and 12:08:* the same bar nodes across 30 looks of
  a test and 16 of a session. *On this laptop, a quiet room:* the speakers at no
  signal, the microphone between −90 and −57 dBFS.
- **"Test the sound" is not waited for: its bars move and its seconds count down**
  *(2026-12-06 noon, the owner: "while it lasts the button itself could tick 5, 4, 3,
  2, 1 … and something should be seen to move")*. One answer after five silent
  seconds had read as "the test does not work" that morning. The page now starts the
  check (`live.start_check`: `cli.py live --check` as a process of its own, as
  before, but not waited for) and a part of the tab redraws itself every quarter of
  a second while one runs (`_live_check_view`, a fragment given `run_every` only
  then) with what the check writes into `temp/live/check.json`: the seconds left and
  each device's level in that piece of sound (`check_sound(on_progress=…)`, a piece
  being a fifth of a second), and at its end its answer, which takes the bars'
  place. For about two seconds the check is still opening the devices: the line says
  so, and asks for speech only once it listens. Start and Test are locked meanwhile.
  A check that ends without an answer, or outlasts its time, is said to have failed
  and is ended (`live.check_answer`). **The seconds are counted beside the button,
  not on it:** a Streamlit button cannot change its label while its own click is
  being handled, and a button whose label changes is another widget. **The test
  stays, as a button:** it is what works before a call and without a key; with the
  bars in a running session it is no longer the only way to see that both sides
  arrive.
- **Mark is not on the Live tab** *(2026-12-06 noon, the owner: "do you really think
  Mark is useful, or should I throw it out?")*. The least proven part of the
  morning's pass: whoever reads the transcript afterwards finds what mattered without
  marks. It stays where it is in reach during a call, the small window, and as
  `live --mark` (the only one that carries words). **If he has not pressed it after
  a few real calls, it goes from the window as well.** *(2026-12-06 17:37, the owner,
  with a picture of the small window: "give me an option in Settings to switch this
  off too"; read as Mark, the one thing in the window the noon reply had left open.)*
  **Mark button in the small window** on Settings (since 18:18 in the Live tab's
  Settings box; `live_window_mark`). **Off unless it is switched on** *(18:58, the
  owner, with a picture of that switch: "this should be unticked by default"; from
  17:47 to then it was on until switched off)*: Mark is there only once `on` is
  stored, so nothing stored, anything else stored, or a choice that cannot be read
  all mean no Mark. The window reads it when it opens (`live_window.has_mark`) and
  without it draws Pause, Copy all and (since 2026-12-07) **Transcript ▼**; it keeps its
  size, as the line of text sets its width. A running session's window keeps what it
  opened with. `live
  --mark` marks either way. A switch instead of taking Mark out: whether he presses
  it is still not known, and off by default he meets it only by asking for it.
- **A paragraph ends at the pause, not where a turn was cut for its length**
  *(2026-12-07, after the first whole meeting; the owner's "da, kreni" of 12:03 to
  the recommendation of 11:17)*. *What was seen:* in 42:51 of a team call, 139 of 185
  paragraphs ended inside a sentence and the next began with a capital letter; 87 of
  them were 15 to 19 s long. People in a meeting do not stop for a second, so a turn
  reached `LIVE_SOFT_TURN_SECONDS` and ended at the first 300 ms of quiet; the pause
  that is set (he raised it from 1.5 to 2 s in the middle of that call) decided
  almost nothing. *What stays:* the turns. A turn is still closed at 15 s on a short
  quiet and at 30 s wherever it stands, because its final text is asked for only
  then, and nobody should wait a minute for it. *What changed:* the cutter says why a
  turn ended (`Step.cut`: by its length, with less quiet than the pause that is set),
  and the writer (`LiveTranscript._say`, `_go_on`) lets the next turn of the same
  side continue the paragraph when the turn before was cut and the new one began
  before that pause had passed. So a paragraph ends at the pause, or where the other
  side takes over. **Somebody who never stops** would get one paragraph for ten
  minutes: once a paragraph is `LIVE_PARAGRAPH_SOFT_SECONDS` (30) long it ends where
  a sentence does, which is before the next turn when the text so far ends one, else
  at the first `.`, `?` or `!` followed by a capital letter inside that turn's text
  (`sentence_break`; the rest of the text begins the next paragraph, at a time
  reckoned from how far into the text it stands, since the model gives no time per
  word); at `LIVE_PARAGRAPH_MAX_SECONDS` (90) it ends wherever a turn does (speech
  that comes without full stops). `Dr.`, `U.S.` and a single letter with a full stop
  are not ends (`LIVE_SENTENCE_ABBREVIATIONS`). The writer has to know the pause that
  is set: `LiveTranscript.pause`, given at the start and whenever a running session
  takes a new one. *Left as the model writes it:* every turn begins with a capital
  letter, also where its sentence goes on ("…may have Inventory on both sides"); the
  model also leaves the full stop out at the end of many turns, so "does not end in a
  full stop" is no proof that a sentence goes on, and lowering the capital would be
  wrong as often as right. *Rejected:* a longer turn (the final text would come
  later, and a turn would still end inside a sentence); cutting at a longer quiet
  once a turn is long (it only moves the place). *Estimated on that meeting* (its
  paragraphs fed through the new writer, each taken for cut when the same side's
  next paragraph began 15 s or more after it, which over-counts a little): 113
  paragraphs instead of 185, 61 % ending where a sentence does instead of 25 %, the
  longest a minute. **Not seen yet: a real call cut this way.**
- **The small window has a frame, opens to the whole transcript, and is hidden and
  shown with a shortcut; its absence from screen captures is a switch**
  *(2026-12-07, the owner after that meeting: "this small thing at the side is
  excellent, I need not be on the browser"; "da, kreni" at 12:03)*.
  **The frame:** one pixel of a lighter grey (`highlightthickness`), because on a
  dark background the window's own dark grey drowned.
  **Show all** (candidate B1 of 2026-12-06, without its preset questions): a part
  under the window's lines with the whole transcript, read from the session's file,
  the times faint and `Me:` / `Them:` / `Both:` in three colours (`styled`), the
  words of an open turn last and fainter. Only what the file has gained is added
  (`grown`), so a selection and the place scrolled to stay, and the end is followed
  for as long as the text stands at it. Whether it is open is kept
  (`live_window_open`); opened at the bottom of the screen the window moves up and
  comes back down when it is shut. **Three things Tk does not do for a window that
  never has the keyboard**, each found by trying: a selection is not drawn without
  `inactiveselectbackground`; Ctrl+C never reaches it, so **Copy all says Copy part**
  while something is selected and copies that (through Windows' clipboard, as
  before); and the mouse wheel is dropped (Tk 8.6 hands the wheel to the widget that
  has the keyboard: a wheel message sent to the text changed nothing), so the text's
  window procedure is wrapped (`watch_the_wheel`), the turns are only counted there
  and acted on at the next look, 50 ms later, because Tk must not be called from
  inside Windows' delivery of a message. Windows' own scrollbar is white; the one
  drawn is ttk's in the window's colours.
  **Four things changed the same evening, after he had used it** *(2026-12-07
  20:19, with a picture: "I cannot select the text, the whole window starts to
  move; the borders are not clear, where the text is, where a button is, all of it
  greyish; let Show less be a simple drop-down button; the text can be much wider
  than this small window")*. **A drag over the text moved the window:** the drag
  was bound to the window itself (so that its margins are a grip), and in Tk what
  is bound to a window hears of every press inside it, the text's included. Now a
  press counts as a hold only when it fell on a grip (`_gripped`: the upper part,
  not the text, its scrollbar or a button), and only a hold moves the window or
  keeps its place. Not caught that noon because the selection was tried by putting
  the `sel` mark on the text, not by dragging; the try now drags
  (`event_generate` of the press, the moves and the release on the text), and a
  test holds it without a screen. **Borders:** the buttons are lighter than the
  window, each with a line around it (a frame one pixel larger) and lighter still
  under the mouse; the text is darker than the window, with a line around it, its
  letters lighter and a size larger, and over it the pointer is a text's.
  **One button with an arrow:** **Transcript ▼** opens, **Transcript ▲** shuts, at
  the right of the row, apart from the others (the small ▾ and ▴ were tried first
  and were hard to see at that size). **Wider when open:** the text is
  `LIVE_WINDOW_TEXT_CHARACTERS` (84) wide and `LIVE_WINDOW_TEXT_LINES` (16) high,
  and the window grows with it, from about 400 to about 820 pixels on his screen;
  at the right edge of the screen it moves left by what would not fit and comes
  back when shut, as it already did upwards (`_stay_on_screen`, now both ways). A
  second window for the text was not built: one window is one thing to hide,
  move and leave out of captures.
  **Short, grey, round, a little see-through, and pulled larger or smaller with
  the mouse** *(2026-12-07 22:23, with a picture of his window and three of
  another program's, Cluely: "I want it to look like this example… the main menu
  very short, and on the Transcript button the transcript opens… this greyish
  colour, this contrast suits me… the roundness that Claude Code has, this one is
  too round… slightly transparent… the box that is always seen permanently
  smaller… I want to spread it and shrink it with the mouse")*. **One short row
  is what is always there:** the dot, for how long (the title's words are left
  out while a session runs: `brief`), two thin bars for how loud the sides are,
  ❚❚ / ▶, **Transcript ▼**, a red ■ and ✕; about 410 by 47 pixels on his screen,
  where the window was about 400 by 130. Signs instead of the words Pause and Stop
  are what makes the row short; ▶ is written larger, because at the buttons' size
  every triangle of the font is a speck (tried: nine candidates in one picture).
  **The newest words left the closed window:** he asked for the transcript under
  its button only. The line under the row is there only while it says what is the
  matter (`shows_line`: connecting, paused, the connection away, the end near, the
  last words being finished, how it ended), so nothing a session has to tell is
  lost, and a row that grows by a line is itself the sign. **The bars need no
  words:** each is in the colour its side's name has in the opened transcript
  (blue Them, green Me), grey while too quiet to count as speech. **Mark and Copy
  all stand over the opened text**, where what they act on is. **Round:** Windows
  11 rounds the window and draws the thin line around it (`round_corners`: DWM's
  corner preference and border colour; where it cannot, the window is square with
  the frame of before). Tk has no round button and draws curves unsmoothed, so a
  button is a picture made pixel by pixel with its corners mixed by how much of
  each pixel lies inside (`rounded`), its words over it; the radius is 0.28 of
  the height, about what the buttons of Claude's app have. Such a button is never
  switched off the way Tk does it (Tk draws a grid over the picture of a disabled
  button): one that cannot be pressed is drawn fainter and does nothing (`_live`,
  `_usable`). **See-through:** `-alpha` 0.93 (`LIVE_WINDOW_OPACITY`), measured
  0.94 in a picture; more than that and the text over a busy screen is harder to
  read. Windows still leaves the window out of captures (tried: with the switch
  on, a capture of its place showed only what was under it). **Pulled with the
  mouse:** open, the window has a size of its own, changed by its lower edge, its
  right edge or the corner between them (`_pull_begun`, `_pulled`; the upper left
  corner stays), never under the row's width and `LIVE_WINDOW_TEXT_LEAST_LINES`
  (4) lines nor off the screen (`fitted`), kept as `live_window_size` and used the
  next time it opens (`sized`); shut, it is as large as its row again. **Not
  taken from that program:** the row and the panel as two separate boxes (one
  window is one thing to hide, move and leave out of captures; the look of two
  would need a second window or a colour made transparent, which cannot be
  smoothed); moving and scrolling by keyboard (Ctrl with the arrows belongs to
  editors); its question box (§5, still not built).
  **The row's buttons at the left, every edge and corner pulls, and five smaller
  things** *(2026-12-07 23:17, after he had tried that row in a session, with six
  pictures: "all the buttons on one side, so that when I click Transcript I can
  click the same place again… not that I chase it"; "from any corner, as in every
  Windows application"; "Transcript in the place of Pause, so that Pause and Stop
  are side by side, they are alike"; "the pause button nicer, it is too wide
  between the two"; "this arrow empty, it then shows more clearly what it belongs
  to"; "the scrollbar as in Claude, not as you made it"; "the red of Stop a little
  gentler, pastel")*. **Why the button moved:** the row's buttons were packed at
  the right, and the row is as wide as the window, so they went to the right by
  nearly 400 pixels whenever the transcript opened. Now everything stands at the
  left in one order (the dot, the time, the bars, **Transcript ∨**, ⏸, ■) and only
  ✕ is in the corner, as on any window; the time has a least width
  (`_TITLE_CHARACTERS`), so the buttons do not creep as the minutes grow. Tried:
  the button is on the same pixel of the screen before and after opening. It
  still moves in one case: a row that stands at the right or the lower edge of the
  screen is moved inwards with the window when the transcript opens there
  (`_stay_on_screen`), and back when it shuts. **Every edge and corner:** thin
  strips stand around all the window shows (`_edge`: three points thick, each in
  the colour of what it stands beside, a corner nine points long), each pulling the
  sides it names; the sides not pulled stay, so a pull from the left or from above
  moves the window's corner, and that place is kept as well (`live_window_at`,
  taken from the pull itself: Tk says where a window is only once it has drawn it
  there, which a first try showed). Windows' own resizing (`WM_NCHITTEST`) was not
  used: in Tk every widget is a window of its own, and each would have to be
  wrapped. The ◢ in the corner is gone: no window has one. **The scrollbar is
  drawn here** (`_Scroll`: a canvas; the thumb's round ends are pictures made as
  the buttons' are): ttk's cannot be round or thin. Its thumb is dragged, a click
  above or under it turns a page, the wheel works as before; it has no arrows at
  its ends (Claude's has small ones; not taken). **Signs:** the arrow is ∨ / ∧
  (the names in the code and in every text: **Transcript ∨**; before, ▼), the
  pause sign is ⏸ written a size larger (❚❚ had its bars far apart; seven
  candidates were looked at in one picture), Stop is `#d9797b` where it was
  `#d1373a`. Pause may leave the row later (his word: "we will see"). (The side
  changed again at 23:50: the next decision.)
  **Everything at the right and the window grows to the left; Copy all in the row;
  the signs drawn; a menu at a right click** *(2026-12-07 23:50, after he had used
  the row of 23:17, with pictures of it and of the Settings box: "put Copy all in
  the row, between Transcript and the loudness"; "can you centre this pause button
  nicely, I do not know why it came out low"; "stick all of it to the right, so
  that when I expand and shrink the transcript not even this X at the far right
  jumps"; "a settings on a right click, or some settings there, so that I can poke
  at some options from the settings directly from the menu… what I would surely
  put there is keep the small window out of screenshots… and beside it the
  shortcut… and when you hover over the X, that it can be switched on again with
  Ctrl+Shift+Space")*. **The corner that stays is the upper right one.** With
  everything at the left (23:17) the buttons stood still, but ✕, alone in the far
  corner, went away by as much as the window grew. Now everything is packed at the
  right (the dot, the time, the bars, Mark when it is on, Copy all, Transcript ∨,
  pause, stop, ✕) and the window keeps its upper right corner whatever changes its
  width: opening and shutting (`opened_at`), Mark coming into the row, a title
  longer than a time (`_refit`). What is kept from one session to the next is that
  corner (`live_window_corner`; `live_window_at`, the upper left one, is read only
  where no corner is kept yet): where the upper left corner of a row is depends on
  how wide the row happens to be, where the right one is does not. The window goes
  to its new size and place in one step (the size its parts ask for is known
  before the transcript is put in), so it is not drawn at the old place first. With
  no room to the left or under it the opened window is moved, and moved back when
  it is shut; opened at the bottom of the screen the row therefore still goes up
  with it. Where the window is, is tracked in the code (`_at`): Tk says where a
  window is only once it has drawn it there.
  **Copy all in the row**, between the bars and Transcript ∨, so it works shut as
  well; Mark, when on, left of it. Nothing stands over the opened text any more
  (the strip of tools is gone, and the opened window is 36 pixels lower for it).
  The row is 527 pixels wide here where it was 422: the price of one more button
  with words on it.
  **The signs are drawn into the buttons' pictures** (`sign`, `signed`: two bars,
  a triangle, a square, a share of the button's height, placed to the pixel).
  Written as letters they sat where the font puts them: ⏸ in Segoe UI Symbol stood
  low, and no padding moves a letter by one pixel. ⏸, ▶ and ■ stay in the code as
  the names of the buttons' faces.
  **The menu is a window of the app's own, not Tk's menu.** Windows closes a menu
  when its owner loses the keyboard, and this window never has it (it must not
  take it from the call's chat), so a system menu would either not close or take
  the keyboard to be able to. `_Menu` is a small frameless window like the main
  one (never the keyboard, out of captures when the main one is, round): it opens
  under the mouse and closes at a choice, at a press on the row, or once the mouse
  has been off it for `LIVE_WINDOW_MENU_AWAY_SECONDS`. Tried: neither it nor the
  hint took the keyboard when shown. In it: **Keep out of screenshots and screen
  sharing** and **Mark button** (the two switches of the Settings box, kept in the
  same place: the window follows them at once, and the open page at its next draw,
  for which the page now writes them into its boxes at every draw and not only at
  the first), **Hide the window** with the shortcut beside it (**Close the
  window** where nothing would bring it back), **Reset size and place**. A switch
  leaves the menu open, to show that it took. Not in it, on purpose: what a
  session cannot change while it runs (the languages, the delay, who speaks, the
  microphone), and the shortcut itself (it is registered when the window starts).
  Thought of and left for his word: the pause that ends a paragraph (a running
  session does follow it), the size of the text, how see-through the window is.
  **The hint** (`_Hint`): the mouse resting on ✕ for `LIVE_WINDOW_HINT_MS` shows
  "Hide · Ctrl+Shift+Space shows it again" (or that it closes, where it does); on
  the pause and stop signs their names, since they have no words.
  **Three dots for the menu, the arrow drawn, the bars of pause further apart, the
  opened transcript as wide as the row** *(2026-12-08 01:54, with two cut-outs of
  his window: "place this little line by Transcript a little better, and these two
  lines for the sound a little further from each other, a little; add three
  upright dots as settings, a click on which gives what a right click anywhere on
  this row gives; and when it first comes up, let the width of the palette be the
  width of the row")*. **The dots** (`BUTTON_MENU`, between Stop and ✕ until 2026-12-28 and at the
  row's left end since, see below; flat as ✕ is and lighter under the mouse): a right click is found only by whoever thinks
  of it. From them the menu drops under the button with its right side in line
  with the button's (`popup_under`), as a menu does anywhere, not under the mouse
  as at a right click; the mouse resting on the dots has not left the menu
  (`_menu_by`), and a second click on them closes it. **The arrow** after
  "Transcript" was a letter (∨), small and at the foot of the other letters: it is
  now drawn into the button's picture like the other signs (`sign` with a place,
  `beside`: spaces after the word move it left by what the arrow takes, so the
  two together stand in the middle; a little under the button's middle, where
  the middle of the letters is). `BUTTON_OPEN` and `BUTTON_SHUT` still end with ∨
  and ∧: `_enable` takes the arrow off the words and draws it. **The bars of
  pause**: `_PAUSE_GAP` 0.5 of the sign's height where it was 0.34 (six pixels
  between bars of three here, four before; the count of pixels must leave the
  sign in the middle, so it moves by two). **The width**: opened for the first
  time (nothing kept in `live_window_size`, or after Reset) the window is as wide
  as its row and grows only down; `LIVE_WINDOW_TEXT_CHARACTERS` (84 characters,
  about 800 pixels) is gone. Pulled wider it came back that wide and grew to
  the left as before (until 2026-12-28: only the height comes back now, see
  below). The row is 549 pixels here with the dots (527 before).
  **As wide as its row every time; one large arrow in place of "Transcript ∨";
  the dots at the row's left end** *(2026-12-28 18:10, the work laptop, with a
  picture of a window about 180 pixels wider than its row: "it still opens wider
  than we said it should; the window is to be as wide as these tools take, I want
  no empty room over that"; "this Transcript button is somehow too large, I would
  put only one large arrow that shows whether something is folded or spread"; and
  of the dots, "somehow between stop and x")*. **The width.** What was found: a
  size is kept on that laptop (`live_window_size` = 427,290; 427 is exactly the
  width the row had, so it was once pulled to its narrowest), and a kept size
  counted as "pulled by hand", for which the fix of 2026-12-15 (follow the row
  in and out) did not apply. Tried on made-up data with the code as it was: the
  transcript opens while the row still says "Live transcript" (507 wide), the
  kept 427 is lifted to that, and the window stays 507 when the row shrinks to a
  time (427): 80 empty pixels. His picture shows about 160 (a window of about
  590 over the same row), which a kept 427 does not give: the kept width was
  probably larger when the picture was taken, and then the window came back that
  wide as it was built to ("pulled wider it comes back that wide"). Only the
  value of now is kept, so which of the two it was cannot be told; the change
  closes both. The fix of 2026-12-15 was
  tried only with nothing kept. Now a kept width is never taken back (`sized`
  takes the kept height and the row's width): every session, and every opening,
  starts as wide as the row. Pulled wider with the mouse it stays that wide for
  the session (`_wide_by_hand`, in memory only; shut and opened again it is that
  wide again), pulled back to the row's width it follows the row again, and
  `_refit` sets the width to the larger of the row and the pulled width whichever
  way the row went, so a row that was wide for a moment leaves nothing behind.
  The kept value keeps its form ("width,height"), so an old row still reads; its
  width is written and not read. Not chosen: keeping the pulled width for later
  sessions and only mending the lift. It is what he asked against twice ("always,
  when I first open it, like on the right", 2026-12-15), and the kept 427 would
  still have left 45 empty pixels beside today's row of 382. **The arrow.**
  `BUTTON_OPEN` and `BUTTON_SHUT` are now names ("Open the transcript", "Shut the
  transcript": the hint over the button), and their faces are ∨ and ∧ alone. An
  arrow alone in its button is drawn large and in the middle
  (`_ARROW_ALONE_WIDE` 1.4 of a sign's height, 14 by 7 pixels here, where the
  arrow after the word was 6 by 3); the button is as wide as Pause (4
  characters, 12 before). The small arrow beside words (`beside`) is still in the
  code and nothing uses it: kept until he has seen the large one in a call and
  says it stays (§5). **The dots** went from between Stop and ✕ to the row's left
  end, before the dot: a click meant for them that slips landed on the button
  that ends the session or on the one that takes the window away; beside the
  time a slip only takes hold of the window. The menu drops from them with the
  left sides in line (`popup_under`; right sides before). His sentence about the
  dots was dictated and can be read two ways; this is the reading taken, said to
  him as such. The row reads ⋮ ● 1:05 ▬ Copy all · ∨ · ⏸ · ■ · ✕ and is 382 by 38
  pixels on the work laptop (427 with "Transcript ∨": the word took 45).
  **✕, asked the same day ("I practically lose that window"):** nothing
  changed. On that laptop Windows takes `Ctrl+Shift+Space`
  (checked: `Shortcut.start()` returns True, no other shortcut is kept), so ✕
  hides the window and the shortcut shows it again; the hint that says so comes
  only when the mouse rests on ✕, and he had not met it. What to do about that
  was his choice: the next day he took the button on the Live tab (below).
  **A larger button for the arrow; the window asked back from the Live tab**
  *(2026-12-29 04:00, the work laptop: "enlarge the button that folds the
  transcript"; "add the Show the small window button on the Live tab")*.
  **The arrow's button** is twice as wide as Pause (`small_buttons`: 8
  characters, 4 for a day), and its arrow larger with it (`_ARROW_ALONE_*`:
  1.7 of a sign's height wide, 0.8 high; 17 by 8 pixels here): it is the one
  reached for most in a call. The row is 406 by 38 pixels here (382 the day
  before, 427 with the word). **Show the small window**, the third button of
  the running session's row on the Live tab (`live_show_window`), calls
  `live_window.show(pid)` with the process id the session's status names.
  *A window that lives is asked; where none lives, one is started.* Each
  window holds `window-<pid>.lock` in the session's state folder for as long
  as its process lives, shown or hidden (`live.hold_window`,
  `live.window_is_up`), the way a session holds `session.lock`. The page
  writes `window-<pid>.show` (`live.request_window`); the window takes it at
  its next look, within a second, and shows itself if it was hidden
  (`_asked_back`, `live.window_asked`). No window (closed with ✕ where no
  shortcut is set, switched off in Settings, its process gone): `start(pid)`
  opens one for that session. *Why the lock, and not a request with a wait
  for an answer:* the page then knows at once which of the two to do, and a
  window that is busy for a moment is not taken for a missing one. *Why the
  process id in the names:* a window that still stands over a session that
  ended by itself must neither answer for the next session's window nor take
  what was asked of it. *One window however often the button is pressed:* a
  new window is on the screen 3.4 s after it was started here (it holds its
  file after 2.0 s), and a second press in that time started a second one.
  `main` therefore takes the lock before it builds anything, and a process
  that finds it held asks the first to show and leaves. A session's start
  removes what earlier windows left in the folder, but not its own window's
  files (the window may be up before the session clears). The hint over ✕
  now says "Hide · Ctrl+Shift+Space or the Live tab shows it again". ✕
  itself does what it did. Not built: a way to tell on the page whether the
  window is hidden (the button is always there and does nothing to a window
  that is in sight), and the same from the command line.
  **A live session's process loads only what a live session needs**
  *(2026-12-29 08:09, the work laptop; the owner: "speed up the session's
  start … better only when you need it").* Whoever presses Start, in the
  window or on the page, waits for a new process (`cli.py live`), and that
  process loaded everything a recording's run needs: `runs` and `titles`, and
  through them OpenAI's library (578 modules), `transcribe`, `vision` and
  `pydub`. A live session uses none of it before its end (the title). In
  `cli.py` those two modules are now loaded at the first use of one of their
  names (`_on_first_use`, the standard library's `LazyLoader`); every call
  site reads as before. Measured in a process of its own, from its start to
  the moment it would connect, four runs each, twice: 5.4 to 6.8 s before,
  2.0 to 2.7 s after. *Why this way and not `import` inside each function:*
  `runs` is used in eight functions of `cli.py`, and one forgotten place
  would bring the whole wait back unnoticed. *What keeps it:* nothing at the
  top level of `cli.py` may use `runs` or `titles` (an annotation there is
  written as a string), and a test starts a process, imports `cli` and fails
  if `openai`, `transcribe`, `vision` or `pydub` came with it
  (`test_a_live_session_does_not_load_what_only_a_recording_needs`). *What
  it does not touch:* the page (it loads everything anyway), `live
  --from-file` (it asks `runs` what kind of file it was given, so a trial on
  a recording waits as before), and the rest of the wait, which is the
  connection to OpenAI, 1.0 to 1.3 s (journal 2026-12-29).
  **The window stands with the app: Start in Stop's place, back to that row
  after the end, the last sessions under the arrow** *(2026-12-29 04:33, the
  work laptop. His question of 2026-12-28: "once I start this program, this
  tool appears at once, only it does not start the live transcript, it lets me
  start it", "perhaps I could briefly see some earlier sessions", "in the end
  I would not have to go into the browser"; the recommended first step of §5
  was put to him, and he: "do this")*.
  **What it is.** One more process of the same window, `live_window.py
  --stay`. The page opens it once for each start of the app
  (`app._live_window_with_the_app`, kept by `st.cache_resource`, calls
  `live_window.with_the_app()`), on Windows only (a session's sound capture is
  Windows' own), unless **Open the small window when the app starts** in the
  Live tab's Settings box is switched off (`live_window_stay`, on unless
  "off" is stored; switched on there, the window comes up at once).
  **The same row, not another one.** While nothing runs the row says "Ready"
  where the time is (five letters, as "12:34" has, so the row is 406 pixels
  wide here either way) and has a soft green **Start** where the red square
  is; Pause and Copy all are drawn faint, the arrow can be pressed.
  *Why not a shorter row with Start alone:* nothing in the row is to move
  when its state changes (his rule of 2026-12-07, "not that I chase it"), and
  this way the arrow, Start and ✕ are where the arrow, Stop and ✕ will be. He
  was asked and keeps it so (05:25: "keep the whole row").
  **Start** does what Start on the Live tab does (`live_window.start_session`
  → `live.start_process` with `live.chosen_settings()`: languages, names,
  delay, who speaks, quiet minutes, the pause; the microphone is listened to,
  since the page's box for it holds for the page only). The start waits until
  the session is up, so it runs in a thread that touches nothing of Tk and
  leaves its answer in a queue; the row says "Starting…" under itself
  meanwhile, and, when nothing started, why, with Start to press again. The
  key is `.env`'s: one typed only into the page's Settings tab lives in that
  browser tab and is not known to the window, which then says that a key is
  needed.
  **It shows every session, whoever started it** (itself, the page, a
  command, an agent): at each look it turns to a session that holds the lock
  (`_look_standing`, `_attach`), and the transcript opens under the row where
  it was left open (`live_window_open`).
  **Open stays open, shut stays shut** *(05:25, after his first try: "when
  the transcript is open and I stop the session it folds by itself. If it
  is open, let it always be open; if it is shut, let it stay shut")*. One
  kept choice for every state: the window comes up as it was left, with
  the app too (the last sessions are then under the row), and opening or
  shutting while nothing runs is kept as well. For an hour it came up as
  the row alone and shut itself at a session's end.
  **At the end Start is there at once** (`_go_idle`; 05:25: after Stop "it
  takes long before a new session can be started"). The row says "Ready"
  with Start in the same look that sees the end, and how the session ended
  is said in the line under the row (`ended_line`: "Ended · 1:07 · 4
  paragraphs · ≈ $0.01") for `LIVE_WINDOW_END_SECONDS` (8 s), for longer
  while the mouse is on the window; an end that is news (it ended by
  itself, it failed; in red when it failed) stays until Start, ✕ or the
  shortcut. Open, the window keeps the transcript of the session that was
  just over under the row (`ended_session`: read from its file, since
  History gets its row a moment later; shown from its end, with
  "‹ Last sessions" above it), and Copy all copies it. *What it was for
  an hour:* the end stood in the row for 8 s with "Close" in Start's
  place, and Start came only after that.
  **The row keeps its width from the press on Start to the end:** while a
  session connects it says "0:00" in the time's place (`TITLE_CONNECTING`;
  "Live transcript" until then, which made the window 486 pixels wide for
  those seconds and 406 after: "for a moment the panel is somehow wider, I
  do not know what for"), and at the end "Ready" ("Ended · 1:07" made it
  462). That it connects, and how it ended, is in the line under the row.
  **Looks every quarter of a second while something is waited for**
  (`_look_after`, `LIVE_WINDOW_QUICK_REFRESH_MS`: a start on its way, a
  session that connects, the last words after Stop), once a second
  otherwise: his "why does it take so long to start a session". What the
  start itself takes is in the journal of 2026-12-29 (about 3 s before the
  session's process has even started to connect, 1.9 s of it imports).
  **One window, not two.** The standing window holds `window-app.lock`
  (`config.LIVE_WINDOW_STANDING`; the same four functions of `live.py`, with
  `None` for a session). While it lives, `live_window.start()`, which a
  session calls for its own window, asks it back on the screen and opens
  nothing; `show(pid)` from the Live tab does the same; a session's own
  window that is already up when the standing one comes leaves at its next
  look; a second `--stay` leaves and asks the first. A session's start does
  not clear the standing window's files.
  **It is not tied to the app's process** (as a session is not): it stays
  when the app is stopped, Start in it works without the page, and the next
  start of the app asks it back on the screen. ✕ hides it whenever the
  shortcut can show it again (also while nothing runs); its menu has both
  **Hide the window** and **Close the window**; **Show the small window** is
  now on the Live tab's start form too (`live_show_window_idle`), and opens
  a closed one again.
  **The last sessions under the arrow**, while nothing runs:
  `live.past_sessions(8)`, the History rows whose model is the live one,
  newest first, a line each ("29 Dec 04:12 · 23 min · the title",
  `past_line`). A click on a line opens that session's text under the row
  (`live.past_text`), with "‹ Last sessions" above it as the way back, and
  Copy all then copies it. History is only read.
  **Not built in this step:** the settings themselves in the window (they
  stay on the Live tab), the sound test, the questions about a transcript,
  a shortcut on the Desktop that opens the window without the app (one
  line, `pythonw live_window.py --stay`), an icon in the tray, and the page
  without the browser (§5: not in a window of Edge, which this app cannot
  keep out of screen captures; in a window of its own, to be tried).
  **The shortcut** (`hotkey.py`: read and written as text, no Windows in it;
  `live_window.Shortcut`: `RegisterHotKey` in a thread of its own, which only counts
  the presses): `Ctrl+Shift+Space` unless Settings names another or none. Not
  Cluely's `Ctrl+\` (editors split their view with it) and not Ctrl+Alt with a
  letter (that is AltGr, which types `\`, `@`, `[` on a Serbian keyboard); a letter
  without Ctrl, Alt or Win is refused, as it would be taken from every program.
  With a shortcut that Windows took, ✕ hides the window instead of ending its
  process, so that it can come back; a session that ends by itself or fails shows a
  hidden window again, because that end is news. A new shortcut holds from the next
  session on (it is registered when the window opens).
  **The capture switch** (`live_window_private`, on unless switched off): the window
  was always left out of screenshots and screen sharing (`WDA_EXCLUDEFROMCAPTURE`),
  which he met as "a screenshot does not catch it". It stays the default, since the
  words of the meeting are in it; the switch is for taking a picture of it, and the
  window asks at every look, so it holds within a second for one that is already
  there. A choice that cannot be read means left out.
  **Not built, on purpose** (§5, the questions of 2026-12-07): a question box in the
  window (Claude Code reading the growing file answers better and at no API cost,
  as he found during that meeting); his Claude session's token in the app
  (Anthropic's terms keep a subscription's login to Claude Code and its own
  applications; what is documented is running `claude -p`); LiteLLM (two small
  requests do not need it, and its PyPI package carried a credential stealer twice
  in 2026); editing the key on the page.

### UI / flow
- **Delete stands in the row with an entry's downloads, last** *(2026-12-06, the
  owner: "side by side, not one under the other")*. It used to stand under the row,
  so that a click meant for a download could not land on it (2026-10). It asks once
  before it deletes, so such a click costs a Cancel; and once asked, Delete leaves
  the row and the question stands under it, Cancel first, so the second click of a
  double click on Delete finds nothing where Delete was.
- **An OpenAI run says about how much time is left, worked out from its own parts**
  *(2026-11-15, the owner asked for it)*. "Transcribing part 3 of 11… about 1:30 left":
  the time the parts of this run took so far (MP3 and any second attempt included)
  against the audio they covered, times the audio still to be sent; parts saved by an
  earlier attempt are not counted, as they are not sent. Before the first part is back,
  the typical speed stands in (`OPENAI_SECONDS_PER_AUDIO_MINUTE`, 2.3). That figure was
  read from the owner's history, as aggregates: 159 parts of 19 runs took 2.3 s per
  minute of audio at the median (1.8–3.4 for four in five, 8.5 for the slowest), so a
  five-minute part answers in about 11 s (7–16 s for four in five, 43 s at most); within
  one run the parts differ by a factor of 1.3–1.7, in three runs by 2.5–6. So the time
  is not constant, but steady enough for an estimate — written "about", rounded to 5 s,
  never under 5 s while a part is out. With the local check ticked the message adds
  ", then the check with local Whisper": the estimate covers the OpenAI parts only. It
  is in the message itself, so the page and the command line show it without a change;
  the payload also carries `remaining_seconds`. **Not built: a bar that fills during one
  part.** The script is blocked in the request, so the bar would have to be animated in
  the browser by the expected time and held short of full until the answer came — for
  a wait of about 11 s. And **Stop stays neutral, not red** (asked the same day): red
  here means "deletes for good" (Delete, Clean temporary files), and Stop loses
  nothing — the part in progress is finished and kept.
- **On the page the time left counts down in the browser, and the text Streamlit drew
  is never touched** *(2026-11-15, the owner: "da uživo odbrojava… i da se spusti ili
  podigne nakon nove procene")*. The server speaks only when a part comes back, so a
  small script (`_COUNTDOWN_SCRIPT` in `app.py`, put on the page once with
  `st.html(..., unsafe_allow_javascript=True)`; it runs in the page's own window) looks
  four times a second for a progress message that matches `REMAINING_PATTERN`, counts
  the figure down by the clock and starts again from whatever a new message says — up or
  down. It stops at `REMAINING_ROUND_SECONDS` (0:05) while the part is still out, the
  same floor the estimate has. The pattern and the floor come from `config.py`, and a
  test holds the pattern against `format_remaining`, so a reworded message cannot
  quietly stop the count. **Why an overlay and not a changed text:** Streamlit's
  markdown splits the message into three text nodes ("…about 0", ":25", " left"), and
  React rewrites a node only when its own copy of the text changed. A figure written
  into the middle node would stay there when the next estimate happens to have the same
  seconds, and the script could not tell the old figure from a new one. So the counted
  text goes into an attribute (`data-time-left`) shown through `::after`, with the
  original set to `font-size: 0`; the message stays exactly what the server sent, and
  that is what the script reads. Without the script the estimate is shown as written.
  The command line prints one line per part and has nothing to count. *Checked in the
  browser (isolated copy, a stand-in API on localhost that answers after 20 s —
  `scripts/dev/fake_openai.py`, no credit spent): 0:05 → 0:25 when the first part's
  speed is known, then one step a second down to 0:05, the same in the light theme;
  nothing left over after the run ends or after the page's own Stop.*
- **Auto-prepare + ONE click:** a video's audio is extracted automatically on upload (the
  old "Extract Audio" button is gone), but transcription stays an **explicit click**.
  *Reason: that is where the model and timestamp options are chosen, and it prevents every
  dropped file from immediately spending API credits.*
- **A finished transcript is shown in `st.code`, not in a text box** *(2027-01-02, R20)*.
  The Result panel and an open History entry used `st.text_area`: it took edits and
  dropped them without a word (the downloads read the file and the database, never the
  box), and an edit was a widget change, which stops a running job. Now
  `app._transcript_box` draws `st.code(text, language=None, wrap_lines=True, height=…)`:
  read-only, wrapped, scrolled in a box of the height it had (420 px, 200 in History).
  Checked in a browser on made-up text, light and dark: the copy button (it shows when
  the mouse is over the box) **stays in the corner while the text scrolls** and hands
  over the whole transcript; an entry of 239,000 characters opens as fast as before
  (1.3 s with the waits of the script, both ways). The cost: the letters are the
  monospaced font of `st.code`, so a text is 10 to 15 % longer than in the old box.
  Editing and saving a transcript in the app was not built: nobody asked for it.
- **Download buttons are rendered OUTSIDE the click handler** — otherwise clicking one
  download makes the other disappear (a Streamlit rerun trap).
- **A spinner instead of a download progress bar** — a polling progress bar did not track
  Hugging Face's **Xet** transfer backend (it sat at ~0). A message with the model size is
  honest and reliable.
- **Start records a job; the run it triggers draws every control locked and does the
  work** *(2026-09-25)*. Streamlit stops a running script whenever a widget changes,
  so any click during a run — even a History download — silently threw it away. Start
  now only records the job, in its `on_click` callback (an `st.rerun()` from the middle
  of the script instead dropped the state of every widget drawn after it, closing open
  History entries). That run draws every control `disabled` (not part of a widget's
  identity, so values survive) and runs the job at the very end of the script, into a
  container under Start, so the whole page is drawn first. (The result box was locked
  too, since editing it is a widget change; since 2027-01-02 it is no widget.)
  History is an `st.fragment`: its reruns wait for the job instead of cancelling it (Streamlit never preempts a running script
  for a fragment rerun); Delete is an `on_click` callback and downloads use
  `on_click="ignore"`. Verified live: opening a History entry 5 s into a 33 s run did
  not stop it.
- **A job remembers its thread, because Stop does not stop a request.** The toolbar's
  Stop only takes effect at the thread's next Streamlit call — after a blocking OpenAI
  request or ffmpeg call returns, possibly a minute later. The first watchdog assumed
  the stopped run was gone and unlocked Start at once, so a second pipeline sent the
  same, already paid chunk in parallel; and a thread stopped during the last chunk
  still wrote the transcript and deleted the checkpoints, so the "resume" re-sent
  everything (found by the adversarial review, reproduced in a browser). Now the job
  stores the thread running it; a started job counts as abandoned only when that
  thread has ended. While a job has a live worker, a hidden fragment with
  `run_every=2s` is drawn: its body runs inline when drawn (worker alive → nothing),
  and afterwards only when the owning run was stopped (fragment reruns wait for a live
  run). Once the thread has ended it reruns; the new run says "stopped before it
  finished" and unlocks. Measured live: locked until the in-flight request returned,
  unlocked ~2 s later, the restart re-sent nothing already finished. A background
  worker thread (the "M" option for R05) was not needed: with checkpoints, a stopped
  or reloaded run costs only the chunk in flight.
- **A visible Stop button, the same mechanism as the toolbar's Stop**
  *(2026-09-30)*. The owner did not notice the toolbar's Stop. The button, under
  Start, is the one control left enabled during a run (only in the run that owns the
  job — not while an earlier run's thread is already stopping), with a caption that it
  stops after the part in progress. Its click is an ordinary rerun request, which
  stops the job's script at its next Streamlit call — **session-state reads and writes
  count too**, not only drawing. How the rerun then runs depends on
  `runner.fastReruns`:
  - *On (Streamlit's default):* the rerun starts at once in a **new** thread while the
    old one finishes its request; the page stays locked and says "Stopping — waiting for
    the request in progress to finish…" within about a second, and the watchdog
    retires the job when the old thread ends — the toolbar Stop's path. This was found
    live, not assumed: the first live test seemed to send one part too many, until the
    fake server's log showed that part had started before the click.
  - *Off (and in AppTest, which has no AppSession):* the rerun runs in the job's
    **own** thread, which would start the job again; the callback sets
    `stop_requested`, and `_settle_job` retires the job when the current thread is
    its worker.
  An instant stop was not built: it needs a background worker, and the part in flight
  is paid either way. A video scan still running (it reports no progress) finishes
  before the stop.
- **Between the history row and discarding the checkpoints there is no Streamlit
  call** *(2026-09-30)*: `run_row_id` is stored after the discard. A Stop landing
  between the two (with session state as a stop point) would have kept the parts of a
  saved transcript, and the next Start would have saved it a second time.
- **Transcription checkpoints are deleted only after the history row is written** —
  in the app, not in the pipeline, for the same reason: a run stopped between writing
  the transcript and saving it must be able to finish without paying again.
- **"Clean temporary files" sits in the sidebar, in a "Working files" section** that
  says how much space `temp/` and `uploads/` take *(2026-10-03, the owner's call)*.
  With the one-day cleanup it is rarely needed; it is maintenance, not a transcription
  step; and under Start/Stop it was a click away from deleting the saved parts of
  unfinished runs. The size counts what the button deletes (`checkpoints.
  working_files_size`): everything in both folders except the history or model folder,
  each file once. The section is drawn after the page, so the size includes what the
  same click prepared (an extracted WAV); the caption is only the size ("**24.6 MB** in
  use.", shortened at the owner's request), the details are in the button's help.
- **"Clean temporary files" is a callback that also empties the uploader** (a new
  widget key). Otherwise the next click saved and extracted the same upload again, the
  WAV download drawn above the button pointed at a deleted file, and a mid-script
  rerun closed open History entries. **It refuses while any transcription runs in the
  process** — in this tab or another: it deletes checkpoints, and a second tab's
  clean-up used to wipe a live run's saved parts, which it then paid for again. Runs
  register in `checkpoints.active_run()` (a module-level counter: `app.py` itself is
  re-executed every run, so state there does not survive). It never deletes anything
  that is or contains the history or model folder, in case `DATA_DIR` points inside
  `TEMP_DIR`.
- **Notices count the saved parts on disk instead of promising them** — "2 of 4 part(s)
  are saved" comes from the checkpoint folder, so a clean-up or disk error cannot turn
  it into a false "will not be paid for again". The "Partial transcript" banner is
  cleared only by a successful run, so a retry that fails early still marks the partial
  text that is on screen.
- **Messages from a run survive its rerun** — errors, warnings and hints go to
  `session_state.run_notices` and are drawn under Start, because the page reruns as
  soon as the job ends.
- **The progress placeholder is created by the run that uses it.** One kept in
  `session_state` pointed, from the second run on, at whatever element now sat at its
  old position: the completion message vanished, and after a layout change the
  progress box replaced a widget.
- **An upload is identified by `file_id`, not its name** — phones and recorders reuse
  names, and a new `call.wav` used to be ignored in favour of the old one, then
  transcribed, billed and saved under the new upload. Clearing the uploader keeps the
  last result on screen.
- **Uploads named alike keep a copy each** *(2027-01-02)*. A copy in `uploads/` is never
  written over: a different file of a taken name becomes `call (2).wav`, the same file
  uploaded again uses the copy it has (compared byte by byte after its size) and makes it
  count as new for the one-day clean-up. The name is taken with exclusive creation, so
  two tabs cannot both get it: until now the second tab's `call.wav` replaced the one the
  first tab was transcribing. A video's WAV and the player's MP3 are named after the
  copy, so they no longer overwrite each other either. What reads the name, checked:
  History and the downloads keep the name as uploaded (`filename`), and the row's
  `audio_path` says which copy it was; the saved parts of an unfinished run are keyed by
  the audio's content, so a resume does not depend on it; the clean-ups take everything
  in `uploads/` by age, or all of it. `rename` on the command line changes both rows of
  one name unless `--id` is given, as before, and leaves the `audio_path` of a numbered
  copy as it is (it goes within a day). The "Download extracted audio" file of a second
  one is called `call (2).wav`.
- **Several uploads are a queue, taken one at a time — not in parallel** *(2026-11-03)*.
  The uploader accepts several files. The page works on the first not yet transcribed
  in this session (`queue_done`, their ids), prepares and shows it exactly as it would a
  single upload, and lists the rest with where each stands. The job that finishes a
  file notes it done, requests the next file's job and reruns, so the next file gets
  the same locked page, run, notices and History row as a single one would — the
  settings are read from the locked widgets each time (their values survive the rerun:
  `disabled` is not part of a widget's identity, which the two-step run relies on
  already), and the trim slider is keyed per file, so later files go whole. Parallel
  runs were considered and rejected, as the owner suggested ("dovoljno je jedna po
  jedan"): Streamlit runs one script at a time per session and Stop works by ending
  that script; the OpenAI rate limits and the CPU-bound local engine gain nothing from
  two at once; and the checkpoint, cost, resume and History logic is all per file. One
  at a time keeps every bit of it as it is. A failed, partial or keyless run leaves its
  file current, so the queue stops there with the error on the page and a note of what
  still waits, and Start takes that file again before the rest; the files got through
  are reported once the queue ends. Uploads only: the folder source still picks one
  recording (a multi-pick there is a possible follow-up). *Shown (2026-11-04, the
  owner):* each file carries a Streamlit badge — green *done*, yellow *transcribing*,
  *next* in the primary colour (the Start button's), grey *waiting* — so the colour
  comes from the theme, readable in light and dark; the file name stays plain text. A
  **2 / 5 done** line heads the list and **File 3 of 5** stands under Start
  (`queue_place`, set while the page is drawn, like `queue_waiting`).
- **A button that deletes something is tinted red and asks once** *(2026-11-04, the
  owner: "destruktivne radnje da budu blago crvene i možda da pitaju jednom pre
  deleta")*. History's **Delete** and the sidebar's **Clean temporary files** (it also
  deletes saved parts of unfinished, paid runs) first show a warning with **Cancel**
  and **Yes, delete** / **Yes, clean up**; Cancel comes first, where the button was,
  so a double click lands on it rather than confirming. The question is a session
  value (`delete_asked` with the row id, `clean_asked`), set and cleared by button
  callbacks like the delete itself. The tint is CSS picked by the buttons' keys
  (Streamlit's `st-key-<key>` class) with `light-dark()`: Streamlit sets
  `color-scheme: dark` on `.stApp` in the dark theme, so the red is #c92a2a on light
  and #ff8a8a on dark (checked live: the computed colours switch with the menu's
  theme); disabled buttons keep Streamlit's grey. A coloured label (`:red[...]`) was
  the alternative, but it would change the labels the tests and the clicks look for.
  **Downloads get the same light tint in the accent colour** *(2026-11-04, the owner:
  "da li i ovo dugme da zapobojiš")* — #2563eb on light, the dark theme's link colour
  #93c5fd on dark (indigo until the accent became blue the same day) — rather than `type="primary"`: a filled button would compete with
  Start, and in an open History entry it would stand next to the red Delete. The
  result's downloads got keys (`result_dl_txt`, `result_dl_srt`) for it; History's
  had them. One table, `_TINTED_BUTTONS` in `app.py`, holds both tints.
- **The player gets a small MP3, not the working file** — videos, AMR/WMA/AIFF (which
  browsers cannot play: all 28 phone calls in the history are AMR) and uploads over
  25 MB get a 32 kbps mono preview (LAME's fastest mode: ~5 s for 90 minutes). The full
  WAV was re-read and hashed on every rerun; the extracted-WAV download is now a
  callable, read only on click. Measured with a 90-minute recording: the audio block
  went from **329 ms to 25 ms per rerun**.
- **Part of a recording can be left out with a slider, and the sound is drawn under the
  slider, above the player** *(2026-10-20, the owner's request: a recording left running for two hours
  after the meeting would cost tokens for nothing)*. `waveform.py` measures the loudness
  of 1,200 equal stretches (pydub: 0.1 s to read a 75-minute WAV, 0.13 s for the
  buckets; other formats go through one ffmpeg conversion to a mono 16 kHz WAV and are
  never decoded at their own rate — a two-hour stereo file would take over a gigabyte)
  and draws them with Pillow: the part to transcribe in the theme's accent, the rest grey
  under a light shade, on a transparent background so both themes work; the bars are
  scaled to the 98th percentile, not to the loudest moment (one clap would flatten the
  rest). The control is a plain `st.slider` of two `datetime.time` values (`H:mm:ss`, a
  second a step, Page Up/Down ten) rather than an Altair brush or a custom component: it
  works in AppTest, needs no JavaScript, and its one limit is a day (a recording that
  long gets no slider). Its key carries the recording's id, so a new recording starts
  whole and the value survives reruns; "Whole recording" sets the key in a callback.
  The stretch is a `span` given to both engines. OpenAI plans its chunk boundaries
  inside the stretch — the pause search stops at its end, as it stops at the
  recording's end for the whole, so sound the owner left out never decides a cut (a cut
  past the end was absorbed by the tail merge even before, as the review showed) — and
  every time stays on the recording's own timeline, so `(10:00)` in the transcript is
  10:00 in the video. The local engine cuts the stretch out into a WAV with ffmpeg and
  offsets the segments, because faster-whisper's own `clip_timestamps` switches its
  silence filter off. The checkpoint folder carries the stretch (`…_v1_600-3607s`):
  chunks are named by index, so a stretch's run would otherwise overwrite — and, when
  it finished, discard — the whole recording's saved parts. Parts saved for the whole
  recording or for another stretch are still borrowed when their boundaries match the
  plan exactly: a stretch that starts where the whole does plans the same leading
  chunks, so a run stopped by an empty credit and started again with the tail left out
  pays for none of them twice (the review's case: 9 parts, 45 minutes, about $0.18).
  The hint before a run counts only the stretch's own parts exactly, and otherwise
  promises just "those that fit". The whole video is
  still scanned for screenshots (the scan is kept and serves any stretch);
  `frames.clip_scan` keeps only the frames within it, for the caption and the run
  alike. The transcript's first line says which part was transcribed, and the history
  row records the `span` in its usage details. Not done: an automatic "the last 15
  minutes are silent — leave them out?" suggestion from the same measurement (§5).
- **History entries are lazy** — `st.expander(key=…, on_change="rerun")` and only the
  open one is read from SQLite. Every rerun used to fetch and render all transcripts
  (1.6 MB of text at 104 rows). Measured with 104 synthetic rows: **281 ms → 14 ms per
  rerun** server-side, and 0 instead of 104 text boxes sent to the browser.
- **History is searched in Python, not with SQLite's `LIKE`** *(2026-12-07, the owner:
  "a search here on History, and sorting by date ascending and descending")*.
  SQLite's own `lower()` and `LIKE` fold only a to z: "četvrtak" would not find
  "ČETVRTAK", nor Cyrillic its capitals, and his transcripts are Serbian in both
  scripts. So the query calls a function registered for it (`has_all` in
  `db.list_transcriptions`: every word typed, casefolded, somewhere in the file name,
  the title, the model, the date or the transcript), and the query's text is fixed:
  nothing typed is put into it. The transcripts are read only while something is
  searched for, so an empty search costs what the list cost before. **Sort by date**
  turns the same list round (oldest first). Neither choice is kept between visits:
  History opens as it always did, newest first and whole. On his own History the
  page found 9 of 333 entries for a model's name and all 333 again once the box was
  emptied (counts only were looked at).
- **Model dropdowns say what each option is** *(2026-09-29, the owner's request)*: the
  OpenAI models show release year, strength and price per minute
  (`TRANSCRIPTION_MODEL_NOTES`), and the local list is labelled "Local Whisper
  model" — its options are sizes of one model, which the owner could not tell. The
  gpt-4o-transcribe figure (~$0.004/min) comes from the recorded cost of the owner's
  first 4 runs ($0.0027–0.0033) and the dense-Serbian estimate (~$0.0045); whisper-1's
  is its list price, kept in step with `TRANSCRIPTION_PRICE_PER_MINUTE` by a test. A
  hint must stay under ~360 px (about 55 characters): on a 1860 px window the
  dropdown cut the old large-v3-turbo hint mid-word.
- **Recordings can come from a folder on this computer, read where they lie**
  *(2026-09-29)*. A 372.6 MB video upload failed: `MemoryError` in Tornado's
  `parse_multipart_form_data`, then `Invalid multipart/form-data`, HTTP 500, the file
  red in the uploader. Streamlit receives an upload as one request body in memory, and
  Tornado copies it while parsing (the slice and the split: roughly 3–4× the file for a
  moment); measured soon after, the machine had **1.1 GB of commit free of 47.5 GB**
  (Claude 11.3 GB, Edge 9.6 GB), and the app held 834 MB, partly the previous 437.6 MB
  upload still in the uploader. Streamlit 1.56 has no chunked or on-disk upload, so the fix is
  not to upload: the app runs on the machine that has the file. A source choice
  ("Upload a file" / "From a folder on this computer") above the uploader; the folder
  is typed or pasted once — a pasted recording path (Explorer's *Copy as path*, with
  quotes) means its folder with that file chosen — and kept with the source in the
  `preferences` table; the list shows the folder's video and audio files (not
  subfolders), newest first, and starts empty so opening the page never starts an
  extraction. The file is used in place: no copy in `uploads/`, ffmpeg reads the
  original, on-screen context scans the original, clean-up never touches it (only
  `temp/` and `uploads/`).
- **A folder recording is identified by its path; a change on disk is reported, not
  acted on** (a review finding). The first version keyed it on path + size + mtime,
  like an upload's `file_id`; a recording still being written (OBS, a OneDrive sync)
  then had a new identity on every click, which wiped a finished transcript from the
  page and extracted the video again. Now the size and mtime at the moment of choosing
  are kept (`source_version`), and a later change shows a warning with "Load it
  again". The checkpoint and screenshot-cache digests are taken when the run starts
  and reused at its end, so a file that grows during the run does not leave its saved
  parts behind.
- **The folder field takes full paths only, and not the app's own folders**
  (review findings): a relative path or a bare `C:` was read against the app's working
  directory, whose `temp/` and `uploads/` hold its working copies — and "Clean temporary
  files" would have deleted a recording picked there. `temp/`, `uploads/`, `data/` and
  `models/` (and folders inside them) are refused with a warning. A folder that cannot be
  read says so ("cannot be read: Access is denied") instead of "no video or audio files";
  a chosen file that disappeared says so instead of being forgotten silently (a Start at
  that moment did nothing); a path pasted in another letter case finds its file
  (`os.path.normcase`).
- **Browse… opens the computer's own file window, in a process of its own**
  *(2026-09-30, the owner: recordings live in different folders, and pasting paths is
  clumsy)*. The app runs on the owner's machine, so the server can show Windows' *Open*
  window (tkinter's `askopenfilename`, which is the native dialog); the chosen file's
  folder becomes the recordings folder and the file is chosen. Decisions:
  - **A child process** (`sys.executable -c <script>`), not a thread: Tk must not be used
    from Streamlit's script threads (a Tk object collected in another thread aborts the
    whole process with `Tcl_AsyncDelete`), and each rerun may be a different thread. The
    child prints the path; `PYTHONUTF8=1` keeps č, ć, š intact in the pipe.
  - **Topmost, not foreground:** measured on the owner's machine, the window appears in
    0.7 s, 960×540, on top of the browser — but Windows does not let a background process
    take the keyboard focus, so the owner clicks into it. The spinner says where to look.
  - One window at a time for the whole app (a process-wide lock: a second click or tab
    gets "already open — it may be behind the browser"), opened in the last folder, and
    given up after 10 minutes (`FILE_PICKER_TIMEOUT_SECONDS`), since the page waits.
  - A native picker, not a file tree drawn in the page (a component) or a list of
    several fixed folders: it goes anywhere, looks like every other program, and needs
    no dependency (tkinter ships with the uv Python). Only where the folder source is
    offered (loopback), since the window opens on the machine that runs the app.
  - Labelled "Browse…" (with a folder icon): "Choose file…" wrapped onto two lines at a
    1440 px window; with the icon, "Browse…" itself wrapped at 1320 px until its column
    got wider (5:3 instead of 2:1).
- **The folder list's labels: length first, then name and creation time — nothing that
  changes while a file grows.** Streamlit 1.56 keeps a keyed selectbox's value as the
  *formatted label*, so labels hold no size or modification time (they would change on
  every click while OBS records the next meeting into the same folder). Labels are
  `length · name · creation time` (`st_birthtime`, Windows/macOS; Linux falls back to
  mtime), the list is ordered by creation time for the same reason, and the size and
  last save are a caption under the list.
  - **The length** *(2026-10-03, the owner's request)* is read by ffprobe
    (`recordings.duration`): about 0.13 s a file, mostly starting the program, so eight
    are read at once and each file once per version (size, mtime; `lru_cache`). It
    leads because recorder names (`2026-09-30 15-02-17 - daily okej prep for
    deployment.mkv`) are cut off at the list's width (about 55 characters), date and
    all. Format `M:SS` / `H:MM:SS`, as elsewhere on the page.
  - Measured on synthetic files: an open-ended MKV being recorded gives `N/A` (no
    length until the recorder finishes it), an MP4 without its index fails, a
    fragmented MP4 gives the length so far. So a recording in progress shows no length,
    and its entry changes once, when it is finished.
  - **A changed entry of the chosen recording is sent again.** Checked in a real browser
    (puppeteer, a probe app): after the chosen entry's text changes, the browser keeps
    the old text and sends it back. The first click still works (the server reads it
    with the previous run's options before the script runs); the second matches no
    entry, and the choice is lost. AppTest does not show this — it re-sends the value in
    its new wording — so the test sends the held text itself. The page remembers every
    entry it drew (`folder_shown`) and, when the chosen one's text differs from what was
    drawn, sets the value again, which sends the new text. Every entry, not only the
    chosen one (pre-commit review): a recording picked from a list drawn before its
    length appeared was lost on the next click — Start.
  - Only the newest 200 recordings get a length (`RECORDING_PROBE_LIMIT`): a phone's
    call folder can hold thousands, and 1,500 would take about 25 s.
- **The folder source is offered only while the app listens on loopback, and
  `ALLOW_LOCAL_FILES=false` turns it off anyway.** The page can list and read any
  folder of its machine; that is the point locally, and a leak to anyone else who can
  open it — including someone on the LAN after `--server.address=0.0.0.0`, the way
  `.streamlit/config.toml` suggests for reaching it from another device (they would also
  transcribe with the owner's key; a UNC path they type would make the machine connect
  to their SMB host). So `server.address` must be `localhost`, `127.0.0.1` or `::1`;
  Docker (which binds `0.0.0.0` inside the container) gets only the uploader. See
  Hosting in §5.
- **CSS hack for the uploader label** — Streamlit prints the full list of 27 extensions; it
  is hidden and replaced with short text. The element to target is a **`<span>`** (not
  `<small>` — established by inspecting the DOM).
- **The look: a theme in `.streamlit/config.toml` and Material icons instead of emoji,
  still Streamlit** *(2026-10-30; the owner found the UI "a bit ugly" and asked whether
  React would be worth it)*. React + FastAPI would not need two ports in use (FastAPI
  serves the built bundle; two processes only while the frontend is developed), but it
  means rewriting the 2,700-line UI and adding an API, a job worker, Stop and chunked
  uploads; NiceGUI (Python, event-driven, one port) would also drop the rerun workarounds
  in this section, in days rather than weeks. The theme was the cheap first step:
  - a blue accent instead of Streamlit's red: #2563EB on light; #2F6FED on dark, a
    lighter blue that still carries white text at 4.5:1 and stands out from the dark
    background (4.1:1) as much as the indigo did. Links are #1D4ED8 / #93C5FD. *Changed
    2026-11-04 from indigo (#4F46E5 / #6366F1):* the owner saw the indigo as violet and
    asked for blue ("Da, plava #2563EB"). The system font (Segoe UI on
    Windows, `system-ui` elsewhere: nothing is fetched from the internet, the app also
    runs offline), bordered fields, smaller headings (h1 2rem), a lighter sidebar with a
    border; `[theme.light]` and `[theme.dark]` are both set, so the menu's theme choice
    (System / Light / Dark) works; `client.toolbarMode = "viewer"` drops Deploy, Rerun
    and Clear cache but keeps that menu. *Corrected 2026-11-04:* it was `"minimal"`,
    which hides the whole menu when nothing else adds to it, so no theme could be
    chosen and the page followed the browser's or Windows' setting; a test now holds
    `"viewer"`. The README screenshot script still passes `"minimal"` on its own
    command line, so the pictures show no menu;
  - the UI's emoji (Windows draws them as colour pictures of uneven size) became
    Material icons — `:material/…:` in headings, captions, tabs and History labels,
    `icon=` on buttons — which take the text colour. A History entry with timestamps
    carries `:material/timer:` in its label, not as the expander's `icon=`, which
    replaces the open/close arrow (seen in a screenshot). The transcript's own markers
    (🖥️, ⚠️, ⏭️) stay: they are part of the saved text and the downloads;
  - `waveform.py` draws the kept stretch in the dark theme's accent (#2F6FED), which reads
    on both backgrounds.
  What would change this: if the look is still not enough, or the rerun model's limits
  (the locked page, a Stop that waits for the part in flight, uploads held in memory)
  start to matter more — then NiceGUI before React.
- **The layout: a bordered card per step, the result in a card of its own**
  *(2026-10-30, after the theme; the owner: "okej kreni sada to sledeće")*. The theme
  changed the colours, not the page — one long column of controls was the rest of what
  looked untidy. Now:
  - cards "1 Recording" (source, folder or upload), "2 Audio" (slider, sound, player)
    and "3 Transcription" (engine, model, options, Start and Stop side by side, then the
    run's progress and notices), and "Result" on the right; the columns are 5:6, not
    2:3, so the engine choice fits on one line;
  - the result's downloads in one row, labelled **Transcript (.txt)** and **Subtitles
    (.srt)** with the download icon — "Download Transcript" and "Download Subtitles
    (.srt)" did not fit side by side in the card and wrapped onto two rows; History uses
    the same labels;
  - the extracted WAV's download is a link-like (`tertiary`) button: rarely needed;
  - in History the downloads and the title button share a row, and Delete stays alone
    under it, so a click meant for a download cannot land on it (a confirmation is
    still open in §5, P2); the title request's message is drawn under the row;
  - the sidebar's `.env` tip went into the key field's help, and "uses your OpenAI key"
    into the title model's help; the caption keeps only the price per hour.
  Not done: a "More options" fold. The only optional block, on-screen context, already
  shows its settings only when ticked, and a paid option folded away is easy to forget
  while it is on.

### Data
- **SQLite lives in `data/`, not `temp/`** — history **survives** "Clean temporary files"
  (which wipes `temp/` and `uploads/`). That is the whole point of having it.
- **Working copies of recordings are deleted after a day, each time the page is
  opened; transcripts are not — yet** *(2026-09-30, the owner's choice)*. Nothing but
  the "Clean temporary files" button removed uploads and extracted audio: `uploads/`
  held 11 MKVs back to 2026-09-14 (2.67 GB) and `temp/` 794 MB, mostly WAVs.
  `checkpoints.prune_working_copies` now deletes files directly in `uploads/`, and
  `.wav` / `.mp3` files directly in `temp/`, whose modification time is over 24 h
  (`WORKING_COPY_MAX_AGE_HOURS`), once per page opened — next to the existing 24 h
  scratch rule and the 14-day rule for saved parts, whose folders it does not touch.
  - *Rejected by the owner:* also deleting the previous file's copies whenever a new
    file is chosen. The age rule alone is simpler and bounds the pile to one day.
  - *Transcripts (`.txt`, `.srt` in `temp/`) are kept for now* — the owner's call
    ("to ćemo kasnije"); they are small (18 files, 0.3 MB) and the Result panel reads
    them. See §5.
  - *Safe by construction:* nothing while a run is active in this process; nothing in
    a folder that holds the history or the models (with `DATA_DIR` = `UPLOAD_DIR`
    nothing there is deleted at all); a file another program holds open is skipped and
    logged. The guard is per process — a second app instance does not see this one's
    run — but a run reads its WAV at the start and digests it then, so a copy deleted
    under it costs nothing.
  - *A page that outlived its copy prepares it again* (`prepare_audio` checks that the
    prepared file still exists): an upload is re-saved from the browser's copy in the
    session, a folder recording re-read, a video's audio re-extracted. Re-extraction is
    byte-identical (checked: two extractions of the same video a moment apart gave the
    same checkpoint digest), so the saved parts of an unfinished run are still used.
  - When introduced it frees about 1.9 GB on the owner's machine at the first page
    opened (12 uploads, 1.5 GB; 15 WAV/MP3, 0.4 GB — sizes read, nothing opened).
- **PRAGMA `journal_mode=WAL`, `busy_timeout=5000`, `foreign_keys=ON`** — better defaults
  for Streamlit's rerun model and multiple open sessions.
- **Migration without a migration tool:** `init_db()` checks `PRAGMA table_info` and adds
  any missing column — currently `provider`, `elapsed_seconds`, `cost_usd`,
  `usage_json` and `title` — and creates the `preferences` table, so existing
  databases are not lost. New columns must be nullable, since existing rows have
  no value for them.
- **`make backup` copies the history beside itself and checks the copy** *(2027-01-02,
  R24)*. Every copy so far was made by hand in a throwaway script before a change to
  the rows. `db.backup()` does it in one place (the Serbian backfill script uses it too):
  `Connection.backup()`, which reads through the `-wal` file, so the app may be open
  (a plain file copy would miss the newest rows); the name the copies already had,
  `data/transcriptions.db-backup-<date>-<time>[-label]`, which `.gitignore` covers; the
  file is created exclusively, so a copy is never written over; then `integrity_check`
  and the number of entries, counted in the same read as the copy. A copy that fails
  either is deleted, so that no damaged file stands there looking like a good one.
  Chosen over `VACUUM INTO`: that writes a new, smaller file, but the method was
  already the repo's own, and a page-for-page copy is what a restore should give. It is
  on the same disk: it protects from a mistake, not from a lost disk, and does not hold
  `data/runs/` or `data/live/`. Nothing deletes the copies, and nothing makes one by
  itself (§5, R57).
- **Audio is NOT stored as a BLOB** — only the transcript and SRT text; `audio_path` is a
  best-effort reference that may disappear after a cleanup.
- **Every run records what it actually used and cost** *(2026-09-25)* — per history row
  `cost_usd` and `usage_json` (requests, audio seconds, input → output tokens for the
  transcription and for the screenshots). Tokens are the ones the API reports in each
  answer's `usage`; the cost is those tokens at the prices in `config.py` (checked on
  OpenAI's pricing pages), or audio minutes for models billed per minute (whisper-1,
  gpt-transcribe). When an answer carries no usage, the per-minute estimate is used and
  the figure is shown with `≈`. Each record travels with its checkpointed result, so a
  resumed run counts what its first attempt paid, and a capped answer that was split
  counts too. The owner's question "how much does a clip cost?" had no answer before:
  the app knew only its own pre-run estimate. The OpenAI dashboard (Usage) remains the
  authority for billing; this is per transcript.
- **Run time is measured in `app.py`, around the whole click**, not inside the
  pipeline: on-screen context can dominate the wait, and the number worth
  reporting is how long the user actually sat there. Stored per run in a new
  `elapsed_seconds` column — deliberately not the unrelated (and still unused)
  `duration_minutes`, which means the *audio* length. Measured with
  `time.monotonic()`, not `datetime.now()`: it is a duration, so a clock change
  must not corrupt it.

### Code and process
- **Functional-first**, classes only where natural (Pydantic Settings, service clients).
- **Modern type hints (PEP 585/604) + Google-style docstrings** everywhere; ruff `ANN` + `D`.
- **Domain exceptions** instead of `raise Exception(...)`; **logging** instead of `print()`.
- **A single ffmpeg conversion** (`audio.to_wav` → mono 16 kHz). Video used to be converted
  to a full stereo WAV first and then again to mono-16k — a huge intermediate file and
  double the work.
- **Conventional Commits** (`feat(scope): ...`).
- **No `Co-authored-by` trailer** in commit messages (owner's decision; also removed from
  the entire history).
- **History was rewritten and cleaned** before the repo went public (22 messy commits → a
  clean root plus conventional commits). Verified: `.env` was never committed and no key
  material appears anywhere in the history.
- **README images come from a script, on made-up recordings** *(2026-10-21)*. The real
  recordings are client meetings, and hand-made screenshots went stale for five months.
  `scripts/dev/readme-screenshots/run.ps1` makes the recordings (Windows
  text-to-speech), runs a copy of the app with no key and its own folders, and takes
  the three screenshots and the demo GIF in under three minutes. The GIF is **a real run
  of the app**, not a composed video: HyperFrames (HTML → MP4) was considered and kept
  for later — it would draw an imitation of the page unless it wrapped this recording,
  and adds a toolchain. **GIF, not MP4**: a README shows a GIF playing in a loop, while a
  video plays only when uploaded through GitHub's web editor (a committed MP4 is just a
  link). Frames are screenshots with their own times, not Chrome's screencast, which
  stopped sending frames once a run started.

### Distribution / running
- **Launchers live in `scripts/`, not the repo root** — the root of a public Python repo
  stays clean and platform-neutral.
- **No `.vbs`** — it carries a historical malware reputation and some AV products flag it.
  Instead of hiding the console, the shortcut starts the app **minimised**
  (`WindowStyle=7`).
- **The Desktop shortcut runs `uv.exe` itself, not `run.bat`** *(2026-10-30)* — with the
  same arguments (`run streamlit run app.py`, in the repo folder). Windows offers *Pin to
  taskbar* only for shortcuts to an `.exe`, so the owner could not pin the old one.
  `cmd.exe /c run.bat` would pin too, but a shortcut handing `cmd /c` a command is a
  pattern some antivirus heuristics watch, and other console windows would group under
  the pinned icon. The shortcut stores uv's absolute path (found with `Get-Command`), so
  `create-shortcut.ps1` is run again if uv moves. `run.bat` stays for a double-click.
  It also stores the repo folder: after moving the repo, run it again, fix the pinned
  taskbar copy separately, and reinstall `.venv` (`uv sync --frozen --reinstall`, plus
  `--extra local`), whose `.exe` launchers hold the old path — journal 2026-10-30 (part 2).
- **Docker is optional and additive** — it bundles ffmpeg (the host needs nothing), but
  `make run` / `uv run` keep working exactly as before.
- **Python is pinned to 3.13 in `.python-version`** *(2026-11-03)* — `requires-python =
  ">=3.12"` has no ceiling, so without a pin uv used whatever it found, or downloaded the
  newest Python on a computer with none: a version nobody tested (3.14, or 3.15 from
  October 2026), where wheels of the offline engine may be missing. 3.13 is what the owner
  runs and CI tests. CI keeps its matrix because setup-uv's `python-version` sets
  `UV_PYTHON`, which overrides the file (checked: the file alone gives 3.13.7,
  `UV_PYTHON=3.12` gives 3.12.10). Docker ignores the file (`.dockerignore`): the image
  runs its own 3.12. On a computer whose `.venv` is on another version, the next plain
  `uv run` (what `run.bat` and the shortcut run) removes it and makes a new one on 3.13
  with the default packages, so the offline engine needs `make sync-local` again;
  `uv run --no-sync` only warns and keeps the old one (both checked on a copy). The
  `.gitignore` template ignored `.python-version` (a pyenv habit); that line went, or the
  pin would never have left this computer.
- **A missing ffmpeg is named, at the top of the page** *(2026-11-03)* — without it every
  recording failed with "Error preparing audio: [WinError 2] The system cannot find the
  file specified", which reads as a missing recording, while the README's troubleshooting
  looked for "ffmpeg not found", a message the app never showed. `audio.missing_tools()`
  checks `ffmpeg` and `ffprobe` with `shutil.which` on every rerun (cheap; a process keeps
  the PATH it started with, so the message says to start the app again), and `audio._run`
  turns the `FileNotFoundError` of a missing program into `FfmpegMissingError` with the
  same message. The Windows command is `winget install --id Gyan.FFmpeg.Essentials -e`
  (`config.FFMPEG_WINDOWS_INSTALL`; no admin rights, puts both programs on PATH; package
  checked with `winget show`, 9.0.1 on 2026-11-03), first in the README, the manual steps
  after it. The tests report both programs as installed by default (conftest), because
  CI has none and the page tests expect no error box.
- **The app listens on localhost only** *(2026-09-25)*. Transcripts are confidential and
  there is no login, yet Streamlit binds every interface by default and the firewall let
  the LAN in. `.streamlit/config.toml` sets `server.address = "localhost"` (both
  loopbacks — verified with `netstat`: 127.0.0.1 and ::1 only) and turns off usage
  statistics; docker-compose publishes `127.0.0.1:8501`. The Dockerfile keeps
  `--server.address=0.0.0.0` because inside a container that is required, and the CLI
  flag beats the config file. Exposing it is a deliberate flag, documented in README.
- **`make sync` keeps the offline engine** *(2026-09-25)*. `uv sync` is exact: it removed
  faster-whisper after a dependency change, and the Local engine vanished for two
  months. The Makefile's `EXTRAS` adds `--extra local` when the package is installed or
  models are downloaded (`:=`, so `reset` decides before deleting `.venv`); CI installs
  the extra in a separate job so a broken lock for it is caught.

---

## 4. Done

**Features**
- **A live transcript** *(2026-12-04)*: the Live tab and `cli.py live` write out what is
  said while it is said (speakers and microphone, OpenAI's live model), into a file that
  grows, with a question box over it and a History row at the end. Built and checked on
  synthetic speech, reviewed by two independent readers on 2026-12-05 and their findings
  fixed; first used on a real call that evening (4:35, "works OK"; what it showed is in
  §5, "The first real use"). "Copy all" over the text since then; a pause of one
  second, a word or two joined to its neighbouring paragraph; the languages (none
  named by the app itself since 2026-12-06; the owner's `sr, en, mk` are in his
  Settings), the model's delay and the labels for who speaks in Settings in the
  sidebar, read by the command line too; each paragraph marked `Me:` or `Them:` from
  which device was loud, and ended where the other side takes over (§3 Live transcript;
  the labels first ran on a real call on 2026-12-07 and held: §5, "Seen on
  2026-12-07"). Since the night of 2026-12-05 a session
  can be left to itself and to Claude: it ends after ten minutes without speech, a
  small window on top of the others shows that it listens and has Stop, `live
  --detach` starts it as a process of its own and `live --wait` returns when it is
  over, and `live --check` / **Test the sound** say what the speakers and the
  microphone give (tried on this laptop's devices with a pretend connection; no real
  call yet). Since 2026-12-06 a live transcript gets its AI title when its session
  ends, where that setting is on or `live --title` is given. Later that day: the
  pause that ends a paragraph is a setting; a session can be paused and resumed and
  a moment of it marked (tab, small window, `live --pause` / `--resume` / `--mark`);
  the small window has Pause, Mark and Copy all; the sound check answers device by
  device; `rename` takes a live transcript's entry; the last session is one closed
  line when the page is opened anew. At noon of that day: two bars show how loud the
  speakers and the microphone are (on the tab while a session listens, in the small
  window, and in **Test the sound**, which now moves and counts its seconds down);
  the pause that ends a paragraph is set on the Live tab and can be changed while a
  session runs (`live --change-paragraph-pause`); the names for the model are kept
  from session to session and their field can be hidden; Mark is in the small window
  and on the command line only. That evening: every live setting is in the Live tab's
  own **Settings** box, first on the tab and closed until opened, the pause (changed
  there while a session runs too) and the microphone included, with a switch that
  puts Mark in the small window (off unless it is switched on); the page has no field
  for names any more (`LIVE_KEYWORDS`, `--keyword`; **back in the box since
  2026-12-08**, showing what is given and kept once changed), and the form over
  Start opens with one short line. **Since 2026-12-07** (the day of the first whole meeting on
  it, 42:51): a paragraph ends at the pause that is set or where the other side
  takes over, not where a turn was cut for its length, and one that goes on ends
  where a sentence does from 30 s on; the small window has a thin frame, opens to
  the whole transcript in a wider window (**Transcript ▼**: the sides in colours, the
  wheel, a part selected with the mouse and copied with **Copy part**), is hidden and shown with a shortcut
  (`Ctrl+Shift+Space` unless Settings names another), and its absence from
  screenshots and screen sharing is a switch in the Live tab's Settings box.
  Since that evening (22:23, 23:17 and 23:50) the window is one short row with
  everything at the right (three dots, the dot, for how long, two thin bars,
  **Copy all**, one large arrow, drawn signs for pause and stop, ✕; the arrow in
  place of "Transcript ∨" and the dots at the left end since 2026-12-28), grey, a
  little see-through, with round corners and round buttons; the transcript drops
  down under the row, as wide as the row every time (pulled wider it grows to the
  left and stays so for that session), so that the row's buttons and ✕ stay where
  they are, with a thin scrollbar with a round thumb; the opened window
  is pulled larger or smaller with the mouse by any side or corner and comes back
  that high; the arrow's button is twice as wide as Pause since 2026-12-29, and
  **Show the small window** on the Live tab brings back a window that was
  hidden or closed; since 2026-12-29 the window also stands with the app,
  as the same row with Start in Stop's place, shows every session, goes
  back to that row after the end and lists the last sessions under its
  arrow (§3, "The window stands with the app…"); the three dots, or a click with the right button on the row, open a menu (out of
  screenshots, the Mark button, hide, size and place), and the mouse resting on ✕
  says which shortcut shows the window again.
- **Settings on a tab of their own** *(2026-12-06)*: Transcribe, Live, History,
  Settings; no sidebar. The key, the AI title, Serbian in Latin script (a switch
  there now, before `SERBIAN_LATIN`) and the working files: what holds for the whole
  app (the live transcript's settings were there too until that evening, and are now
  in the Live tab's own Settings box). The browser's tab carries the shortcut's icon
- Upload **video** (16 formats) and **audio** (11 formats, incl. AMR); video audio is extracted automatically
- **Or pick a recording from a folder on this computer** — read in place, no upload, no
  copy; for large files that an upload cannot hold in memory *(2026-09-29)*; found with
  **Browse…** in Windows' own file window, in any folder *(2026-09-30)*; each entry
  shows the recording's length *(2026-10-03)*
- **Several files at once** *(2026-11-03)*: uploaded together, they are transcribed one
  after another with the settings chosen once, each saved to History as it finishes;
  the page lists them with where each stands, a failure stops the queue at that file
  and Start goes on from it
- **About how much time is left** *(2026-11-15)*: each "part N of M" of an OpenAI run adds
  "about M:SS left", estimated from the parts the run has got back; on the page the
  figure counts down every second until the next estimate replaces it
- **From the command line** *(2026-11-15)*: `cli.py transcribe` does what Start does and puts
  `transcript_<recording name>.txt` beside the recording; `estimate`, `latest` and `pending`
  answer without starting anything. One JSON object per command, for scripts and AI
  agents; a paid run above $1 needs `--yes`
- **A thin first part is caught too** *(2026-11-15)*: the part that had nothing before it
  to be compared with is judged once the others are back and, if it holds sound, sent
  again in two halves; a silent start is left alone
- **A part a third short is caught too** *(2026-11-24)*: the thin bar is three quarters
  of the typical words per minute, not a half (`THIN_CHUNK_SHARE` 0.75), after two parts
  that had lost speech passed at 0.56 and 0.68
- **A recording of one part is judged too** *(2026-12-16)*: a part with nothing to
  compare with is held against slow speech (80 words a minute, sent again under 60),
  and `notices` says when it was; a 2:17 call had come back with one sentence and no
  notice
- **A thin part can be explained afterwards** *(2026-11-16)*: words per minute are
  counted over the part's speech, so a mostly silent part is no longer marked; a split
  part keeps OpenAI's first answer in its saved parts; every part logs its speech,
  silence, mean volume and request parameters; `THIN_RETRY_AUTO_CHUNKING` (off) tries
  `chunking_strategy="auto"` before a split
- **The app's part of the Claude skill is in the repo** *(2026-11-16)*:
  `.claude/skills/video-to-text/` — the calls, the statuses, the estimate, the check
  for lost speech, the rules; README, "From Claude Code"
- **A Claude skill drives the command** *(2026-11-15, outside this repo)*: finds the
  recording (OBS, Viber voice messages, phone calls), transcribes it, says the next
  steps and moves the pair to its project's `Meeting` folder after the owner's yes
- **Faster local Whisper (batched)** *(2026-11-04)*: an opt-in box wherever a local
  pass runs (the Local engine, or the cross-check) — pieces cut at pauses, 8 written
  at once, split back into sentences by their word times; 1.7× on a 14-minute clip with
  every word kept. "Describe what's on screen" now comes before the subtitle box
- **Clearer queue and safer deletes** *(2026-11-04)*: coloured marks per file in the
  queue with a **2 / 5 done** count and **File 3 of 5** under Start; downloads say
  **Download transcript (.txt)** / **Download subtitles (.srt)**, tinted in the accent
  colour; **Delete** and **Clean temporary files** are tinted red and ask once (Cancel
  first)
- **A calmer look** — blue theme (light and dark; indigo until 2026-11-04), system font, bordered fields, Material
  icons instead of emoji, no Deploy button; a bordered card per step and for the result,
  downloads in one row *(2026-10-30)*; the theme is chosen in the menu at the top right
  (System / Light / Dark) *(2026-11-04)*
- **Audio player** before and after transcription, with **a picture of the sound and a
  slider to leave the start or the end of the recording out** of the run *(2026-10-20)*:
  only the chosen stretch is sent, described and paid for; its times stay the recording's
- **Two engines**: OpenAI API (`gpt-4o-transcribe` / `whisper-1`) and **Local offline** (faster-whisper, selectable model size)
- **Timestamps + `.srt`** export (whisper-1 and every local model)
- **Readable transcript**: inline `(M:SS)` + paragraphs *(2026-07-20)*
- **On-screen context** for video: key frames described by a vision model and placed
  in the transcript by time — exactly with whisper-1 or the local engine, at
  approximate `(~M:SS)` paragraphs with the default gpt-4o-transcribe *(2026-09-25)* —
  with a selectable screenshot interval *(2026-07-20)*; the distinct screens found by
  a one-pass scan are described *(2026-09-27)*, and the most they can number and cost
  is shown as soon as the box is ticked, with no wait *(2026-10-03)*
- **Reliable long runs** *(2026-09-25)*: 5-minute chunks cut in pauses (no silent
  truncation at the output cap), checkpoints so a failed or stopped run resumes without
  paying again, partial transcripts clearly marked, one-sentence errors for a bad key
  or an empty balance, controls locked during a run with a watchdog after Stop, and a
  visible Stop button that stops after the part in progress *(2026-09-30)*
- **An incomplete answer is noticed** *(2026-11-03)*: a chunk with far fewer words per
  minute than the run's median is split and redone like one at the output cap, and
  what is still thin is marked `⚠️` in the transcript, under the result and in History;
  every answered chunk leaves a line in `data/logs/app.log` and a record in the history
  row, and a finished run's raw answers are kept in `data/runs/<row id>/`
- **Verify with local Whisper** *(2026-11-03)*: an opt-in local pass after an OpenAI
  run re-times every paragraph of a gpt-4o-transcribe transcript to the recording's own
  time and adds the stretches the API answer lacked, marked `🧩`, with the figures in the
  transcript's first line, under the result and in History
- **Parts still incomplete are filled by themselves** *(2026-11-20)*: after an OpenAI
  run, a part still thin, looped or capped is transcribed by local Whisper (`medium`),
  that part only, and what its answer lacked is added, marked `🧩`; its `⚠️` becomes a
  `🔍` line, and the notice, History and the transcript's first line say what was
  filled (`LOCAL_FILL`, `LOCAL_FILL_MODEL`; needs the offline backend)
- **Original script kept by default**; Serbian → Latin is opt-in (`SERBIAN_LATIN=true`)
  *(2026-09-25)*; one-off backfill script for saved records
- **Playable previews** for AMR/WMA/AIFF, video and large files; fast History at 100+
  records *(2026-09-25)*
- **The transcript is read-only and has a copy button**, next to the run and in History
  *(2027-01-02)*
- **Run time reported** next to the transcript and in history *(2026-07-28)*
- **Actual tokens and cost of every run** next to the transcript and in history *(2026-09-25)*
- **AI title** *(2026-09-29)*: an optional sidebar setting, kept across sessions, that
  names each transcript from its content (nano or mini) and uses the title instead of,
  or after, the file name in History and in downloaded file names; the title keeps to
  the transcript's script (one retry), and saved rows can be (re)titled from History
- **Persistent history** (SQLite): browse, re-download TXT/SRT, delete; from the command
  line `history` lists it and `rename` gives a renamed or moved recording's rows its new
  name *(2026-11-17)*; **Search** (every word typed, in a name, a title, a model, a date
  or a transcript, any case) and **Sort by date**, newest or oldest first *(2026-12-07)*
- **Working copies clear themselves** — uploads and extracted audio over a day old are
  deleted when the page is opened *(2026-09-30)*; the sidebar shows the space working
  files take, with the button to delete them now *(2026-10-03)*
- **Hybrid API key** (`.env` or sidebar); offline works with no key
- **Wide layout + tabs** (Transcribe / History), two-column arrangement

**Quality / infrastructure**
- Modular refactor (config/audio/transcribe/align/db/exceptions/logger), type hints + docstrings
- **ruff: 0 errors** (down from 74), `ruff format` clean; modern ruff config (`[tool.ruff.lint]`, `target-version=py312`, plus D/RUF/PTH/T20/S)
- **pytest: 936 tests** *(2027-01-02)* (DB CRUD + PRAGMAs + schema migration + preferences, AI titles and their script check, recordings from a folder, the picture of the sound and the slider that leaves part of a recording out, SRT/formatting helpers, frame selection and dedup, count/cost estimates, `.env` overrides, the OpenAI pipeline and vision step against fake clients and a fake network, the thin-chunk guard, the per-chunk log lines and records, the kept parts, the log file, the cross-check on synthetic transcripts, checkpoints, transliteration, the backfill, the upload queue and its count, batched local decoding, the questions before a delete, headless UI flows with AppTest) — no network, no ffmpeg; the regression tests were each checked to fail with their bug put back
- **CI** (GitHub Actions): ruff + format check + pytest on Python 3.12 and 3.13 (`uv sync --locked`), plus a job with the offline engine installed
- **Makefile**: `run` / `sync` (keeps the offline engine) / `sync-local` / `lint` / `format` / `test` / `check` / `backup` *(2027-01-02)* / `clean` / `reset`
- **Localhost-only by default** (`.streamlit/config.toml`, compose `127.0.0.1`), usage statistics off *(2026-09-25)*
- **Docker**: `Dockerfile` + `docker-compose.yml` + `.dockerignore` (ffmpeg bundled, offline backend opt-in via `INSTALL_LOCAL=true`)
- **Launchers**: `scripts/run.bat`, `scripts/run.sh`, `scripts/create-shortcut.ps1` + icon
- **README**: badges, full-width screenshots, offline mode, Docker, quick launch;
  screenshots retaken and a **demo GIF** at the top *(2026-10-21)* — folder list, trim
  slider over the picture of the sound, a Local run, history with titles and costs — by
  `scripts/dev/readme-screenshots/run.ps1` (made-up recordings, an isolated copy of the
  app; one command, under three minutes)
- Repo is **public**, history cleaned, no `Co-authored-by` trailers
- **Full review** of code, live UI, security, dependencies, API options, docs and real
  usage *(2026-09-25)* — 62 verified findings, prioritised in §5; Streamlit 1.64 assessed

---

## 5. Next steps

The verified backlog from the full review of 2026-09-25 (see the journal entries for
method and measurements). Ids such as R01 refer to that review; every item survived
2–3 independent skeptics, and severities and fixes below are the skeptics' corrected
versions, not the first claims. Effort: S / M / L.

### Done 2026-09-25 — P0 and the owner's P1–P3 table

Approved as "do the whole table"; implemented, reviewed by four adversarial reviewers
(32 findings; all fixed except the low ones recorded under P4), the fixes verified by a
second round (3 reviewers + a skeptic per finding: 7 more, all fixed) and checked live on
an isolated instance.
Reasons and measurements are in §3 and the journal.

- [x] **Offline engine stays installed** (R10) — Makefile `EXTRAS`, `sync-local`, a
      sequential `reset` whose `clean-venv` can delete `.venv` on Windows, CI job with
      the extra (and its tests).
- [x] **Localhost only, no usage statistics** (R08 + R50) — verified with `netstat`.
- [x] **Same-name upload** (R06) — keyed on `file_id`; upload names made path-safe.
- [x] **Progress placeholder per run** — plus progress reported as finished/total and
      elapsed time on every spinner (R21).
- [x] **No futile retries, one clear message** (R04) — one request on an empty balance,
      measured against the live API.
- [x] **Output-token cap** (R01) — 5-minute chunks for gpt-4o, cap guard that splits
      once and marks what may still be cut off.
- [x] **Chunk edges** (R13 + R14) — cuts in pauses, tiny tails merged, size heuristics gone.
- [x] **Serbian script** (R02) — Latin in every new transcript; the 10 affected saved
      records converted with the owner's OK (backup
      `data/transcriptions.db-backup-2026-09-25-145853-serbian-latin`; the other 92 rows
      byte-identical, integrity ok). **Later reversed at the owner's request:**
      `SERBIAN_LATIN` is off by default and the 10 rows were restored to their original
      script (§3, journal 2026-09-25).
- [x] **Paid work kept** (R03 + G01) — chunk, half-chunk and frame checkpoints; partial
      transcript with a marker; resume hint and notices counted from disk; pruned after
      14 days; clean-up refused while any run is live.
- [x] **A click no longer aborts a run** (R05) — controls locked, History in a fragment,
      downloads `on_click="ignore"`, watchdog after Stop. The background-worker option
      was not needed (checkpoints make a stopped run cheap to resume).
- [x] **History fast** (R18) — lazy entries: 281 → 14 ms per rerun at 104 rows.
- [x] **WAV no longer re-read per click** (R19) — MP3 preview + lazy download: 329 → 25 ms.
- [x] **AMR/WMA/AIFF play** (R22) — verified: AMR duration 56.4 s, previously NaN.
- [x] **Notes placed by time with the default model** (R12) — approximate `(~M:SS)`
      paragraphs; help text and README say where it is exact.
- [x] **Burst thinning keeps the settled frame** (R09) — found again while checking the
      screenshot count; see §3.
- [x] Partly: per-run scratch folders for chunks and frames (R07); CI `--locked` and a
      3.12 + 3.13 matrix (R33); the dead `default_model` setting removed and
      `SEGMENT_DURATION_MINUTES` wired (R46); fake-client tests for the paid pipeline
      (R52); automatic pruning of checkpoints (R48).

### Done 2026-09-27 — scan review findings (S1–S4) and the second review

The work after commit 46f3212 — real tokens and cost per record (`usage.py`, DB
columns), the original script kept (`SERBIAN_LATIN` off), and the video scan with the
exact screenshot count — was held back until the scan was reviewed. The first review
(workflow `wf_6030706f-ea1`) stopped mid-run with 4 scan findings; the second covered
scan, UI, cost and docs. Committed and pushed with the owner's approval ("komituj i
pušuj"). Gate: 210 tests pass, ruff clean.

- [x] **S1 (high, regression) — a described screenshot could show an earlier
      screen.** Fixed 2026-09-27: shared frames are marked and re-extracted at their own
      time before being described (§3); byte-identical to the scan's frame.
- [x] **S2 (medium, regression) — the cap-widened interval snapped to the 5 s grid.**
      Fixed 2026-09-27: no widening in the scan selection, the cap spreads evenly and
      the caption gives both numbers (§3).
- [x] **S3 (medium, pre-existing) — the 8×8 dhash calls different screens repeats.**
      Studied 2026-09-27 and **not changed**: the candidate rules add mostly Teams UI
      noise on the owner's real recordings (§3). The picture-sharing part is solved by
      S1. Follow-up in P3.
- [x] **S4 (low) — `extract_keyframes` defaulted to a shared `temp/frames`.** Fixed
      2026-09-27: the function (no callers) is deleted, and a scan stores its threshold
      and grid, so one made with other settings is redone.
- [x] Regression tests for S1/S2/S4, each checked by putting its bug back (9 of 9 caught).
- [x] Second adversarial review (4 lenses: scan, UI, cost, docs; a skeptic per finding):
      26 confirmed, 1 refuted — all fixed (§3 entries of 2026-09-27; journal), each code
      fix with a regression test that fails with its bug put back (17 of 17).
- [x] Committed and pushed (code, then docs), CI on GitHub.

### Waiting for the owner
**Next step: the owner tries the live checks below** (the app is in daily use since
2026-10-05, and the one-day cleanup is verified).
- [ ] **Owner:** [from 2026-12-28] **the small window's row of 2026-12-28 and
      2026-12-29, in a real session** (§3, "As wide as its row every time…" and "A
      larger button for the arrow; the window asked back from the Live tab"; not
      committed until he says): does the window come up exactly as wide as its
      row; does the arrow's button suit him at twice Pause's width (once the arrow
      stays, the small arrow beside words, `beside` and its test, goes from the
      code); are the three dots right at the row's left end, or did he mean
      another place (his sentence could be read two ways); **Show the small
      window** on the Live tab after ✕, with a real mouse.
- [ ] **Owner:** [from 2026-12-29] **the window that stands with the app, in
      real use** (§3, "The window stands with the app…"; step 1 of the item
      below, built on his "do this", not committed until he says). After a
      restart of his app: does the row with Start come up with it; Start in
      it, in a real call (his key, his sound); does it go back to the row a
      few seconds after Stop; the last sessions under the arrow, a click on
      one, Copy all; ✕ and the shortcut while nothing runs. He tried it at
      05:25 and had it changed (Start at once after the end, open stays
      open, the row's width; the whole row stays): those are to be tried
      again. His to say: whether the window should stay when the app is
      stopped (it does today).
- [ ] **Owner:** [from 2026-12-29] **a session's start: try the shorter
      one, and say whether to go on** (§3, "A live session's process loads
      only what a live session needs"; done at 08:09 on his "speed up the
      session's start", journal 2026-12-29). His next Start already has it,
      with no restart: each session is a new process. Measured here: 2.4 to
      3.6 s from the process's start to listening, where it was 6.6 to 7.7
      s. Two further steps,
      offered and not built: (1) **a process kept ready**: while the window
      stands and nothing runs, one session process has its code loaded and
      waits for Start, so a start is the connection alone, about 1.3 s; the
      price is one more idle process (about 45 MB) and code for its
      lifetime (it must end with the window, and take the settings at Start,
      not when it was made); (2) **the window before the page at the app's
      start**: today it comes when the page first runs, after Streamlit (2.5
      s) and the page's own modules (4 s) are loaded and the browser has
      opened; a launcher that opens the window first would show it after
      about 2.5 s (`scripts/run.bat` and the Desktop shortcut would start
      that launcher instead of `streamlit run app.py`).
- [ ] **Owner:** [from 2026-12-29] **say when to commit and push; the personal
      laptop is to be brought in line then.** Read over SSH on 2026-12-29 04:05,
      nothing changed there: its checkout is clean (no uncommitted fix of the
      window's width, no stash), it never pulled `d258624` and `d4800f9` (the fix
      of 2026-12-15, so its window still opens too wide; `live_window_size` =
      549,489 is kept there), and it holds `c045249` of 2026-12-25 ("docs: open
      items and recurring checks carried into Next steps", `docs/PROJECT.md` +19
      −1: two sections at the end of §5 and a `[due …]` on one item), which is on
      neither GitHub nor the work laptop. A dry run on copies says it merges with
      `origin/main`, with `50976f3` and with the text of 2026-12-29 without a
      conflict. Recommended order: on the personal laptop `git pull --rebase` and
      push of `c045249`; then here commit, `pull --rebase`, push; then pull there.
- [ ] **Owner:** [from 2026-12-28] **the window as the front of the app** (his
      question: the window comes up with the program and offers to start a
      session, perhaps with the last sessions in it; in the end no browser at
      all; "for now I would run both, what do you think"). *Step 1 is built*
      (2026-12-29, on his "do this"; the item above): the window starts with
      the app, stands as one row with Start, starts a session the way the page
      does and goes back to that row after Stop, with the last live sessions
      under the arrow. Still recommended, nothing built, his to say whether
      and when: *not* the whole page again in Tk (upload, the queue, History,
      Settings: every part would exist twice for as long as both run, and
      every change would be made twice). For "no browser": his question of
      05:25, whether the page in a window without the browser's bars could
      be "invisible, as this Python code can be", has the answer no for a
      window of Edge (`--app=`, recommended on 2026-12-28 and withdrawn):
      Windows lets a process keep only its own windows out of screen
      captures (`SetWindowDisplayAffinity`), and the same holds for staying
      on top without taking the keyboard. To be tried instead, on his word:
      the page inside a window that is this app's own (a web view,
      `pywebview` over WebView2), which can be kept out of captures the way
      the small window is; whether the page's picture inside it is left
      out too is the first thing the trial has to show. The small window
      stays what is in sight during a call either way.
- [ ] **Questions of 2026-12-07 (his message of 11:09, after the first whole meeting
      on the live transcript), answered with a recommendation each; 1, 3, 4 and 5
      built the same day on his "da, kreni" of 12:03** (in his checkout at 12:36; §3,
      "A paragraph ends at the pause…" and "The small window has a frame…"; journal
      2026-12-07 (part 2)). 2 needed nothing. **Still open: 9** (the names: he says
      them, Claude writes them). 6, 7 and 8 were "not now", and nothing of them is
      built. **For him to look at on the next call:** the paragraphs (do they end
      where a sentence does; is one that runs to a minute too long to read); the
      wheel and the scrollbar in the opened text with a real mouse; the shortcut with
      real keys, in Teams; whether the others see the window when he shares his
      screen. **Since 22:23 the same evening also the window's new look** (§3, "Short,
      grey, round…"): whether a row without the newest words and with signs for
      Pause and Stop suits him in a call; whether 0.93 is the right see-through;
      pulling the edges with a real mouse; and the row and the panel as two separate
      boxes, as in the program he showed, if one box is not what he meant. **And
      since 23:17** ("The row's buttons at the left…"): which version he likes
      better, from the page that shows versions 1 to 4 side by side
      (`video-to-text - Slike\Verzije prozorcica\Verzije.html`, outside the
      repository); whether Pause stays in the row ("we may throw it out later"); and,
      if the row at the edge of the screen still makes him chase the button, the
      panel opening upwards there instead of the window moving. **And since 23:50**
      ("Everything at the right…"): whether the row is too long now with Copy all
      in it (549 pixels here with the three dots of 2026-12-08, 527 without them,
      422 before); the menu with a real mouse (whether 0.8 s
      off it is too soon or too late to close); what else he wants in the menu
      (recommended next: the pause that ends a paragraph; then the size of the text
      and how see-through the window is); the names' field **is back** in the Live
      tab's Settings box since 2026-12-08 02:35 (his "go" at 02:19; journal part 3
      of that day): for him to look at it on his page, and to say whether the line
      over Start should name the count; and **a
      functional specification of the whole product** (he asked whether there is
      one to rebuild the app from: there is not, as one document. On 2026-12-08 he
      doubted putting it into this repository, which is public: "whoever takes it
      can copy the whole application". Recommended then: write it, **outside this
      repository** (in the private workspace repository), since the code and this
      journal are public already and the specification would only make a copy
      easier; whether the repository itself stays public is his call. Not
      written).
      What the meeting showed is in "The first real use of the live transcript" below
      ("Seen on 2026-12-07"). What was recommended, in the order it was to be built:
      1. *"How were the paragraphs and sentences made, does it make sense?"* Three
         paragraphs in four end inside a sentence, because fluent speech reaches
         `LIVE_SOFT_TURN_SECONDS` before any pause that is set. Recommended: the turns
         stay as they are (their final text keeps coming every 15 s or so), and **a
         turn that ended by its length, not by the pause, continues the paragraph**
         when the same side goes on; a paragraph then ends at the pause that is set,
         where the other side takes over, or, for somebody who speaks without a
         pause, at the first turn that ends in `.`, `?` or `!` once the paragraph is
         some 30 to 45 s long. The cutter has to say why a turn ended (`Step`); the
         writer already continues a paragraph for the turns of a word or two. Open at
         the build: the model begins every turn with a capital letter, also inside a
         sentence.
      2. *"I changed the pause from 1.5 to 2 s during the meeting: did it count, can it
         be made to?"* It did count (10:36:11 in the session's log) and nothing is to
         be built; it showed almost nothing only because of 1. With 1 built, the pause
         is what ends a paragraph.
      3. *"A light frame around the small window, so that it does not drown on a dark
         background?"* Yes: one pixel of a lighter grey around it.
      4. *"A screenshot does not catch the window: did you do that, is it Cluely's
         feature, can it be switched and given a shortcut?"* Yes, on purpose
         (`WDA_EXCLUDEFROMCAPTURE`: screenshots, recordings and screen sharing leave
         it out). Cluely's name for it is "Make invisible" (an eye on its bar or in
         its settings, off until switched on, in its dearest plan only); "detached /
         attached" is not in Cluely's guide. Recommended: a switch in the Live tab's
         Settings box, on by default, for when he wants the window in a screenshot;
         and one shortcut that works from any program to hide and show the window
         (Cluely's is Ctrl+\, which VS Code uses: the key is to be chosen with him).
      5. *"A button on the window that opens more: the whole talk, who said what and
         when, text that can be selected; nearly everything the Live tab shows."*
         Yes, and the most useful of these: a button that opens a taller part under
         the window's lines with the whole transcript, which follows the newest text
         until it is scrolled, can be selected and copied, shows `Me:` and `Them:` in
         two colours, and is left out of screen captures like the rest; whether it is
         open is kept. (Candidate B1 of 2026-12-06, without its preset questions.)
         The settings stay on the page: they are changed rarely.
      6. *"A question box in the window too? It spends the API on a model that answers
         less well; Claude Code in another session read the transcript and answered
         well."* Not now: what he found is the better way (the transcript is a file,
         Claude Code reads it with the project around it and without the API's
         cost). The page keeps its box for when Claude Code is not open.
      7. *"Give the app my Claude session's token as well, for titles and thinking; and
         other lasting tokens, ChatGPT's too, all through LiteLLM, as an option?"*
         Not the token: Anthropic's page on Claude Code says the subscription's login
         is for Claude Code and Anthropic's own applications, and that session tokens
         are not to be collected or stored by other programs; what is documented is a
         program running the `claude` command itself (`claude -p`), which uses its
         own login, so the app never holds the token. Recommended: nothing for
         "thinking" (6), and for the title, only if he wants it, a choice "by Claude"
         that runs `claude -p` without tools. Not LiteLLM now: two small requests do
         not need it, and its PyPI package carried a credential stealer twice in 2026
         (March and October), which weighs most for a program that would hold every
         key he has. Another provider later: a small choice of our own.
      8. *"The key says 'Loaded from .env': if I type it into the app instead, is it
         written to `.env`; should it be editable here, never shown?"* Today a key
         typed on the page is kept for that browser session only and never written
         anywhere (a live session started then gets it handed over); with a key in
         `.env` the page shows no field at all. Recommended: not now, his key is in
         `.env` and works; worth building (Replace and Remove, the key never shown,
         written to `.env`) when somebody else is to use the app.
      9. *From the meeting itself, not asked:* the names of people and systems are
         where the text was weakest; a list in `LIVE_KEYWORDS` (he says the names,
         Claude writes them) is the free fix, for meetings with the same people.
         **Done 2026-12-07 evening**, the other way round at his word: Claude took the
         names from the meeting's own mistakes and wrote seventeen into his `.env`
         (§3, "The names for the model…"). To look at on the next call: whether the
         colleague whose name came out six ways is now written one way.
     10. *(20:11, with three pictures of one dictated sentence in the Claude app:
         wrong words, then a few Cyrillic ones, then the right sentence)* *"How does
         the dictation in Claude Code put it right so fast; from the history of my
         speech? Research it and maybe we build it here."* Documented for the command
         line's `/voice` only (code.claude.com/docs/en/voice-dictation): the sound is
         streamed to Anthropic, the text shown while speaking is provisional until the
         transcript is final, the hints are coding words plus the project's and the
         branch's name, the language is one setting and Serbian is not among the
         twenty listed. Nothing says a history of the user's speech or a second pass
         by a language model is used; the microphone of the desktop app is not
         documented at all. So what he saw is a streaming recogniser changing its
         first guess as more of the sentence arrives (read from the pictures, not
         documented). **Nothing to build:** the live transcript already works that
         way inside a turn (the words of a turn are shown as they arrive and replaced
         by the turn's finished text), and its "hints" are these names. What it does not
         have is memory from one turn to the next, which is why one name came out six
         ways; the names are the fix for that. A language model rewriting each
         paragraph is not recommended: it costs tokens on every paragraph and can
         change what was said.
- [x] **Questions of 2026-12-06 (his message of 08:54 and one sent at 09:01 while
      the work ran), answered with a recommendation each, and built later that
      morning on his word** ("kreni ovo da ispravljaš i radiš … uradi i sve ostalo",
      with the nine recommendations pasted back). Built: 1 the Settings tab, 3 the
      rename of a live transcript and the skills, 4 Pause and Resume, 5 the folded
      last session, 6 Pause, Mark and Copy all in the small window, 7 the line that
      says what a running session started with, 8 the pause that ends a paragraph and
      the Latin switch, 9 the one icon; 2 needed nothing. **Not built, of 6:** the
      unfolded second size of the window with preset questions (candidate B1), which
      was recommended for later. What was done and why: §3 Live transcript, the
      entries of 2026-12-06 from "Settings is a tab of its own" on; journal
      2026-12-06 (part 2). What follows is the record of what was recommended.
      1. *"A Settings tab, with all the settings in it?"* Recommended: yes, as a step of
         its own. The sidebar holds only what is set once (the key, the AI title, the
         live settings, the working files), it takes a fifth of the width from the Live
         transcript's box, and in a tab every setting can stand in the open with its
         explanation instead of behind a help icon or under "More live settings". The
         tabs would be Transcribe, Live, History, Settings. *Where it goes:*
         `render_sidebar`, `render_title_settings`, `render_live_settings` and
         `render_working_files` move from `st.sidebar` into the fourth tab (the working
         files are drawn after the page so that their size includes what the run
         prepared: a tab can be written into a second time at the end of `main()`).
         *Traps:* without a key the field must still be found (the warnings on
         Transcribe and Live say "add it in the sidebar": 21 places in `app.py` name
         the sidebar); 62 lines of the tests name the sidebar; the
         README's three screenshots and `demo.gif` are retaken then, once.
      2. *"The minutes of silence after which it switches off: in Settings too?"* They
         are there since the night before: Settings, *Live transcript*, **More live
         settings**, **Stop after this many quiet minutes** (10; 0 is never). Nothing to
         build; in a Settings tab they would stand in the open.
      3. *"When I run it through Claude, let Claude give it a title even with the AI
         title off; write that in the skill?"* Recommended: yes, and by Claude itself
         rather than by the small model: Claude reads the transcript anyway, knows the
         project, and it costs nothing. The name goes to the end of the file's name, as
         the private skill already does for recordings, so History shows it whatever the
         title mode is (while the mode is off the page shows no AI title, so one made
         with `live --title` would be stored and not seen). *What it needs:* `rename`
         refuses a `.txt` today ("give the recording, not its transcript"), so it must
         learn a live transcript's name; and the Live tab's "last session" then looks
         for the file under its old name (`status.json` keeps the path), which wants a
         kinder line than "its transcript is no longer at…". *Without any code:* the
         skill starts sessions with `--title` (built today); the title is then in the
         answer and in the row.
      4. *"A pause button, to go on later?"* Recommended: yes. For a break, and for a
         part of the call that should not be written down. *How:* a `pause` file in the
         state folder, like `stop`; while it is there the capture goes on (so the clock
         and the paragraphs' times stay true) but nothing is sent or written, and the
         transcript gets one line where the pause began and ended; **Pause** / **Resume**
         on the tab, in the small window (amber while paused) and as `live --pause` /
         `--resume`; `paused` in the status. A pause counts as quiet, so a forgotten one
         ends by itself after the quiet minutes. Size: about what the quiet stop was.
      5. *"After a live session, when I close the app and start it again, the Live tab
         still shows the previous session. Is that meant?"* It is meant, and too much:
         the last session's status is a file in `temp/live/`, so its text survives a
         closed tab or a restart, and nothing ever takes it off the tab until the next
         session starts or the working files are cleaned. Recommended: keep it open
         right after Stop (the text and the download are needed then), and from the
         next visit on fold it into one closed line, "The last session · started … ·
         saved in History", that opens on a click (`_render_live_last`; "this visit" is
         a flag in the browser session set by Stop).
      6. *"How is the small window made, through the browser? Can it be switched off,
         for when I share my screen? Or more controls on it, as in Cluely?"* It is a
         small program of its own (Python's built-in Tk), started by the session, not a
         part of the browser, which is why it stays when the browser is minimised.
         Both things he asks for exist since the night before: Windows leaves it out of
         screen sharing (measured with a screen grab; not yet seen in Teams' own
         sharing), and **Show a small window while it listens** under More live settings
         switches it off. *More controls, recommended in this order:* Pause / Resume
         (with 4), **Copy all**, a mark at this moment (candidate B2); then, as a second
         size of the same window that unfolds on a click, the last lines of the
         transcript and the preset questions (B1), which is what Cluely's panel is. Not
         a settings panel in the window: settings are set once.
      7. *From the session he spoke into that morning and pasted: "can I remove a
         language during the conversation, and is the model's delay applied when I
         change it after the start?"* No: a running session keeps what it started with
         (the line under More live settings says so); the change is stored and holds
         from the next Start. Recommended: leave it so, and say on the Live tab, while
         a session runs, what it started with (the status has `languages`, `delay`,
         `who`) and, when Settings differ, "changes hold from the next session".
         Changing a running session would need a second `session.update`; whether the
         live model takes one for the languages or the delay has not been tried.
      8. *The same session: "can what defines a paragraph be a setting? It still parts
         sentences too much: everything is a new paragraph and is not one."* Recommended:
         yes. His 1:41 of speech came out as 13 paragraphs (read from the text he
         pasted): he pauses to think for more than a second in the middle of a sentence,
         and one second of quiet ends a paragraph (`LIVE_PAUSE_MS`). A number under More
         live settings, "A paragraph ends after this long a pause" (seconds), with
         `--pause` and `LIVE_PAUSE_SECONDS`; the words of the open stretch are shown
         meanwhile, so a longer pause delays only the moment a paragraph is final. A
         better default than 1 s is a guess until he has tried 1.5 and 2 on himself.
         **Also seen in that text:** Serbian came out partly in Cyrillic and partly in
         Latin, within one sentence; `SERBIAN_LATIN=true` in `.env` rewrites Serbian
         Cyrillic as Latin in live text too (`live.py` applies it per line), and it is
         not in Settings on the page.
      9. *(09:01, with two small pictures) "Is it right that these two signs differ?"*
         The browser tab's is an emoji (`page_icon="📝"` in `app.py`), the Desktop
         shortcut's is `assets/icon.png` (the blue square with the sound bars).
         Recommended: the same one, the blue, in both places; one line.
- [x] **Five questions of 2026-12-05 22:10: answered with a recommendation each that
      night, and built on 2026-12-06 on his word** ("da uradi sve predloge", do all the
      proposals): the languages (1), the title at Stop (3), the rest of the sidebar (4)
      and the order of the tabs (5); for the noise (2) the recommendation was "not
      now", so nothing was built. What was done and why: §3 Live transcript, the last
      four entries; journal 2026-12-06. What follows is the record of what was
      recommended, and of where each was to go.
      1. *"My languages stay with me locally, and whoever takes the repo sets their
         own."* Recommended: yes. The app's own default becomes "any language" (the
         field empty), because `sr, en, mk` as the default of a public repo makes a
         German meeting come out as one of those three; his three are then written into
         his own Settings (the preferences of his database) in the same pass. **They are
         not stored there today** (read 22:40, names and values only: `live_delay`
         `medium` and `title_mode` `off` are; no `live_languages`), so the default must
         not change before that is done. Touches `config.py`, README, `.env.example`,
         the skill, and the tests that pin the three languages.
      2. *"The room was not quiet, so noise was sent: should the stretches without
         speech be filtered out?"* The sentence he read was about a five-minute check of
         the session's clock, not about a session of his. Recommended: not now. A steady
         noise is already taken for the room within seconds and not sent, and a sound
         under 0.3 s is dropped; what passes is an irregular noise of more than that. A
         voice model in front of the loudness test (Silero VAD) would add a dependency
         and could cut quiet speech, which loses text, to save cents: a wrongly sent
         minute costs $0.017. Decide from a real call: the tab shows minutes sent
         against the session's length (his first: 4.0 of 4.6, people talking), and since
         this pass such noise no longer holds a session open.
      3. *"A checkbox that names the meeting with a small model when I press Stop?"*
         Recommended: yes, and without a new checkbox: the sidebar's **AI title** already
         says "name each transcript from its content", and a live transcript is one. The
         session's own command would ask for the title after its History row (so it
         works from the page, the command line and Claude alike), with the model chosen
         there (`gpt-5.4-nano`, a fraction of a cent). Today a live row gets a title
         only from the button in History.
      4. *"Settings is getting crowded: only the important things there, the rest in
         more detailed settings?"* Done for the Live section in this pass (§3, last
         entry). Recommended for the rest: the green "key loaded" box becomes one small
         line, and **Title model** shows only when the AI title is on. Not done.
      5. *"Transcribe, Live, History, with History last?"* Recommended: yes. The two
         tabs that make a transcript stand together, and History, where both end up, is
         last. A few lines in `app.py` (no test depends on the order); the README's
         screenshots would then show the old order until they are retaken.

      **Put to him as one question at 22:53** ("shall I also do what is recommended:
      the languages only with you, the title at Stop, History last, the rest of
      Settings?"). His next message (23:01) asked for everything to be written down
      before a compaction, so it stood unanswered until his next message, on 2026-12-06: "do all
      the proposals". *Where each would go, read from the code that night, so the reading
      need not be done twice:*
      - *1, the languages.* `DEFAULT_LIVE_LANGUAGES` in `config.py` becomes empty (the
        validator already reads `any` as empty). His three go into his own database
        with `db.set_preference(live.PREFERENCE_LANGUAGES, "sr, en, mk")`: a
        preference, not a History row, but his real data, so on his word; the sidebar
        cannot do it for him, because the field saves only when it is changed and it
        already shows the three. Texts that name the default: README (three lines),
        `.env.example`, both skills, the help of `--language` in `cli.py`, the
        comments in `config.py`, the docstring of `render_live_settings`. Tests that pin it:
        `test_what_a_session_starts_with…` (`test_live.py`),
        `test_live_expects_the_owners_three_languages…` (`test_cli.py`),
        `test_start_passes_the_settings…` and `test_the_tab_says_what_is_set…`
        (`test_app_live.py`).
      - *3, the title.* In `cli._live`, after `live.save_to_history(result)` gave a
        row: `_title_setting(None)` (it exists for `transcribe`) for the mode and the
        model, then what the History button does in `app._retitle`:
        `titles.make_title(text, key, model)`, `usage.add_to_cost(…, "title", records)`,
        `db.set_title(row, title, cost, usage_json)`. Lift that into one shared
        function instead of a third copy (`runs._make_title` is the run's own). A
        `TitleError` must not turn a finished session into a failed one. The answer
        gets `title`. It happens after the session's lock is free, so `live --wait`
        already waits for it, **but only `LIVE_ANSWER_WAIT_SECONDS`, 20 s, while a
        title request may take `TITLE_TIMEOUT_SECONDS`, 60 s:** raise the wait with
        it, or `--wait` would fall back to the status and report no row. **His AI title is Off today:** either he switches it
        on (it then names recordings too), or it needs a setting of its own after all,
        and a rule for showing a live row's title while the mode is off
        (`titles.display_name` shows none then).
      - *4, the rest of the sidebar.* `render_sidebar` (the `st.success` box) and
        `render_title_settings` (draw **Title model** only when the mode is not off;
        `tests/test_app_titles.py` reads that selectbox around its lines 176 to 195).
      - *5, the tabs.* `main()` in `app.py`: the list of labels and the line that
        unpacks `st.tabs(labels)`. Live is offered only where local files are, so the
        order is Transcribe, Live if offered, History. The screenshot tool clicks
        History by its text (`shoot.mjs`), so it keeps working; `docs/screenshots/`
        and `demo.gif` show the row of tabs.
- [ ] **The first real use of the live transcript** (built 2026-12-04, §3 Live
      transcript; checked only on synthetic English and Serbian speech from a file). What
      only the
      owner can try, in this order:
      **Begun 2026-12-05 18:18:** the owner ran it on a real call in English, from the
      page, for 4:35 (4.0 of 4.6 minutes sent, 29 paragraphs, about $0.07; whether the
      microphone was on is not recorded) and found that it works. Read from the
      session's files as counts only: the languages field was left empty, and 5 of the
      29 paragraphs carry letters outside Latin (Cyrillic and Devanagari, in a call held
      in English), which is what point 1 is for; 9 of the 29 are one or
      two words ("Yeah", "Bye.", "Um" each as its own paragraph), which is point 3's
      question about `LIVE_PAUSE_MS`. Nothing was lost to a failure (no `⚠️` line).
      Still not seen: the cost against OpenAI's page, both sides at once (Serbian was
      first heard on 2026-12-06, the owner speaking alone: "Seen on the morning of
      2026-12-06" below).
      **Changed the same evening, for the next session to show** (§3 Live transcript):
      the pause is 1 s, a turn of one or two words joins its neighbouring paragraph;
      then, later that evening, the languages (`sr, en, mk`), the model's delay and the
      labels went into Settings in the sidebar, and each paragraph says `Me:` or `Them:`.
      To look at in the next real session: are there still paragraphs of a word or two,
      is anything joined that should have stood apart, and, with `medium` chosen once
      in Settings, is the text visibly later and are fewer words wrong. **And the
      labels, which have never heard real sound:** is `Me:` the owner and `Them:` the
      others; does a paragraph end where the other side starts; with loudspeakers
      instead of a headset, are there stray `Me:` paragraphs that repeat the others'
      last word (the microphone's echo outlasting the speakers' sound; then raise
      `LIVE_WHO_SWITCH_MS`, or switch **Mark who speaks** off); is a sentence cut in
      two where somebody coughed or a notification played; does naming `mk` beside
      `sr` change how Serbian comes out.
      **Added by the research of 2026-12-05** (`docs/live-features-research-2026-12-05.md`
      §5), all free: one session with the languages named and one with the field
      emptied, on the same kind of call (do the paragraphs in other scripts go away; the
      list has not been seen on a real call yet); after a session of an hour or more,
      the last paragraph's time against the time of day (five minutes on the real
      devices showed no drift); when the session is started through Claude, whether it
      is still running after Claude's desktop app is closed (`live --detach` was seen to
      outlive the command that started it, 2026-12-05 22:36; the app closed was not
      tried); and, in a Teams call, whether the microphone's capture sessions show
      Teams holding it, muted and not (candidate A6).
      **Added with what was built on the night of 2026-12-05** (§3, the last entries):
      **Test the sound** with the call playing and the owner speaking (both "heard",
      the devices named are the ones in use); the small window in a real call: is it
      in the way, does a click on Stop with the mouse work and leave the keyboard where
      it was, and **is it missing from what the others see when he shares his screen
      in Teams** (measured only with a screen grab); the stop after ten quiet minutes
      on a real meeting: did it ever end a meeting that was still going on (then raise
      the minutes), and did it end the session after the call (a video or music with
      words afterwards keeps it alive); through Claude: "start the live transcript" →
      `live --detach` and a `live --wait` in the background, and whether Claude speaks
      up when the session ends by itself.
      **Seen on the morning of 2026-12-06** (the owner spoke Serbian into the microphone
      by himself and pasted the text; it is the first real Serbian speech the live
      transcript has heard): 1:41 of speech came out as 13 paragraphs, sentences parted
      wherever he paused to think (his words: "everything is a new paragraph and is not
      one"), and Serbian written partly in Cyrillic and partly in Latin, within one
      sentence. During that session he emptied the languages field and set the delay
      to `xhigh` to see whether a running session takes the change (it does not). What
      is recommended for each is in "Waiting for the owner", 7 and 8.
      **Added with what was built on 2026-12-06:** with **AI title** switched on, does a
      live session get a sensible title a few seconds after Stop, in the language that
      was spoken (the title model has only seen recordings' transcripts, without the
      `Me:` / `Them:` labels and the times of a live one).
      **Added with what was built later on 2026-12-06** (all of it tried only with a
      pretend connection and a synthetic recording): **which pause suits his speech**
      (Settings, "A paragraph ends after a pause of": 1 s is still set; try 1.5 and 2
      on the kind of dictation that gave 13 paragraphs in 1:41, and see whether
      sentences stay whole without two speakers running into one paragraph);
      **Pause and Resume in a real call** (is the text of the sentence that was being
      said when Pause was pressed complete; does a break longer than the quiet
      minutes end the session when he did not want that); **Mark** (is the `📌` line
      where he expects it among the paragraphs); the small window's three buttons
      with the mouse during a call (do they leave the keyboard where it was, as Stop
      does), and **Copy all** from the window pasted into another program; **Test the
      sound** with a call playing and himself speaking (two green lines); the Latin
      switch on a meeting with Macedonian in it, before he leaves it on.
      **Seen on 2026-12-07, the first whole meeting** (10:16 to 10:59, a team call in
      English, a USB headset, from the page with the small window; read at his word
      from the session's transcript and log, counts only here): 42:51 long, 40.9
      minutes sent (about $0.70), 185 paragraphs (151 `Them:`, 31 `Me:`, 3 `Both:`), no
      `⚠️` line, no reconnect. **The labels held:** what he said is under `Me:`, the
      others under `Them:`, and the three `Both:` are words said at once; a short answer
      of the other side sometimes rides at the end of a paragraph ("… Yep"). **`Them:`
      is everybody else:** a paragraph often holds two people, a question and its
      answer, because only the two devices are told apart. **Three paragraphs in four
      end in the middle of a sentence** (139 of 185 without `.`, `?` or `!`; the next
      one begins with a capital letter), and the time from one paragraph to the next
      is 15 to 19 s for 87 of them (median 16 s): people in a meeting do not stop for a
      second or more, so a turn ends at `LIVE_SOFT_TURN_SECONDS` (15 s) on the first
      300 ms of quiet, not at the pause that is set. **So the pause he changed did
      almost nothing here:** he raised it from 1.5 to 2 s in the box at 10:36:11, the
      session took it ("a paragraph now ends after 2 s of quiet" in its log), and the
      others' paragraphs have the same median before and after (16 s, 33 words).
      Names of people and systems came out in several spellings (no names were given:
      `LIVE_KEYWORDS` is empty); two paragraphs carry a few Cyrillic letters and one a
      Serbian word, in English speech, with `sr, en, mk` named; six have a doubled space
      or a space before a mark (cause not looked for yet); 13 are one or two words. The
      small window: used through the whole call and praised ("I need not be on the
      browser"); a screenshot of his own leaves it out, as built; sharing the screen in
      Teams was not tried. Claude Code in another session read the growing transcript
      and answered from it, which he found better than the page's own question box.
      What is recommended from this is in "Waiting for the owner", the questions of
      2026-12-07.
      1. Nothing to set for the languages: his Settings hold `sr, en, mk` (since
         2026-12-06 they are his own stored choice, no longer the app's default; a page
         left open from before that morning shows the field empty until it is loaded
         again).
      2. With something playing (a video with speech) press **Start** on the Live tab:
         does the text follow what the speakers play? Then speak: does the microphone's
         side arrive too? **This is the one path that was never run with real sound.**
      3. A real Teams call with the headset he uses: both sides heard? paragraphs of a
         sensible length (the pause is `LIVE_PAUSE_MS`, 1 s)? anything lost when a
         Bluetooth headset switches to its call mode?
      4. Serbian: are the words right in a real conversation, and does the text stay in
         Latin (`SERBIAN_LATIN=true` rewrites Cyrillic if it does not)? On a synthetic
         voice it did, with the words right and one error at a switch from English back
         to Serbian (§3, "Checked live"); nobody has measured the model on real Serbian
         speech. The research's other candidate is Soniox (§5 P5).
      5. After an hour of real use: the cost the tab shows against OpenAI's usage page
         (the tab's figure is an estimate from the sound sent).
      6. Tell the other side that the call is being transcribed (research §10).
      7. Both sides at once: let the call play and speak over it. The two devices are
         mixed by what each delivers (`live._Aligner`, written 2026-12-05 after the
         review); it is tested on made-up deliveries and was never fed by two real
         devices at the same time. Choppy or doubled words in such a moment would be it.
      If the microphone in a quiet room, or a quiet speaker, is cut or missed, the
      numbers to move are `LIVE_SILENCE_RMS`, `LIVE_NOISE_FACTOR` and `LIVE_PAUSE_MS` in
      `config.py`; if a noisy room is sent all the time, `LIVE_NOISE_FACTOR` upwards.
- [ ] **Live checks of the 2026-11-03/04 work** (committed and pushed 2026-11-04 as
      `feat: chunk tracing, local cross-check, upload queue, batched decoding`). The
      queue: try it with two short recordings first. Batched local decoding: run a
      recording you know with the box ticked and without it, and compare the two
      transcripts. The next OpenAI
      run should leave one `Part NNN (…)` line per chunk in `data/logs/app.log` and a
      `data/runs/<row id>/` folder; a run over the 2026-11-03 presentation with
      **Verify with local Whisper** (`base`, then `small`) ticked should re-time the
      paragraphs and add the 2:16 of chunk 09 as `🧩` paragraphs — compare with the
      hand-merged transcript from the hackathon folder; and watch whether the thin guard
      gives a false alarm on a quiet stretch (the median floor of 40 words/min is a
      guess). It has fired on a real thin chunk since: 2026-11-15, the first chunk of a
      stand-up, both halves came back in full (§3, "The first chunk is judged once the
      others are back").
      Checked here only with fakes, and the cross-check with the real `base` model on
      synthetic English speech.
- [ ] **The trim slider on a real recording** (2026-10-20, §3 UI): a Teams recording
      with a long empty tail — does the picture show where the meeting ended, is Page
      Down (ten seconds a press) enough to reach it, and does the OpenAI run's cost drop
      with it? Checked here only on synthetic sound (a square wave, Windows
      text-to-speech) and with the Local engine.
- [x] **OpenAI credit ran out** — 2026-10-14 the page said "OpenAI credit exhausted";
      the owner was told how to top up (platform.openai.com → Settings → Organization →
      Billing → Add to credit balance, on the marko2212 organization the `.env` key
      belongs to; Start again resumes from the saved parts). Runs succeed again from
      2026-10-14/15. Pace for budgeting: 41 OpenAI runs from 2026-10-05 to 2026-10-20
      cost $2.41 in all, about $0.06 a run, so $5 lasts about a month.
- [x] **Commit and push the CI fix** — done 2026-10-09 ("komituj i pušuj"): CI had
      failed on `9b4e622` (run 37087537499) — `frames.video_duration` raised
      `FileNotFoundError` where no ffprobe is installed, which the new screenshot caption
      reaches as soon as the box is ticked. Fixed in `frames.py` with a test; 335 tests
      pass with and without ffmpeg on PATH (journal 2026-10-03, part 4).
- [x] **Commit and push** — done 2026-10-03 ("komituj i pušuj"): the title's script
      check and the History title button, the folder source with 📂 Browse…, the ⏹ Stop
      button and the one-day cleanup, after a last review of Stop, Browse and the cleanup
      (journal 2026-10-03). One feat commit and one docs commit: `app.py` carries all
      four features, so commits per feature would have left states that do not pass.
- [x] **Commit and push the three changes of 2026-10-03 (parts 2 and 3)** — done the
      same day ("komituj i pušuj"), after a reviewer subagent's pass and its fixes
      (journal), again one feat and one docs commit, as `app.py` carries all three
      (`af83254`, `9b4e622`). CI failed on them; fixed by the item above.
- [x] **Move "Clean temporary files" to the sidebar** — done 2026-10-03 (owner: "uradi"),
      in a "🧹 Working files" section with the space the files take (§3); its caption
      cut to "**24.6 MB** in use." at the owner's request, the rest in the button's help.
- [x] **The recording's length in the folder list** — done 2026-10-03 (owner's request),
      checked live on an isolated instance (§3).
- [x] **On-screen context: show its settings at once** — done 2026-10-03 ("uradi
      ovako"): no scan before Start, the caption gives a ceiling (§3).
      The discussion that led there: ticking "Describe what's on screen" shows a spinner for about a minute
      and a half per hour of video before the slider appears — the scan decodes the
      whole video once so the caption can give the exact screenshot count and cost (the
      run then reuses it). The owner does not want the wait, and asked why the rough
      estimate (length ÷ interval) is so far off: it counts samples, while the run
      describes *distinct screens* (repeats dropped, every change added) — 231 vs 10 on
      a static 115-minute meeting, 4 vs 28 on a busy 16-minute screen share (§3).
      Proposed: draw the settings at once; estimate from **keyframes only**
      (`-skip_frame nokey`: the full pictures the file stores every few seconds, hashed
      like the scan's frames) — measured on a synthetic 5-minute 1080p MKV: 0.9 s
      against 8.5 s for the full scan (about 10 s per hour of video instead of 1.5
      min), one picture every 8.3 s (x264's default keyframe interval); the exact scan
      runs at Start, as part of the run. To check first, on the owner's recordings
      (numbers only): their keyframe interval, and the quick count against the exact
      one. **Simpler, now recommended** (after the owner noted a maximum is always
      known): no scan before Start; show at once "at most N screenshots (at most $X) —
      usually fewer, a repeated picture is not described again". N = length ÷ interval
      for slides (ffmpeg's change detection rarely fires on them: a full-screen slide
      change scored 0.077, under the 0.1 threshold), never more than one per 2 s
      (`FRAME_MIN_INTERVAL_SECONDS`, fast changes) nor the cap (`FRAME_MAX_COUNT`, 300
      in the owner's `.env`). Cost of the cap: nano $0.18, mini $0.67. The owner chose
      this one.
- [x] **First real run of the one-day cleanup** — verified 2026-10-20 (totals only): the
      oldest working copies left were from 2026-10-19 15:15, just over a day old, so they
      go at the next page opened; `uploads/` held 6 files (894 MB) instead of 16 (2.67 GB,
      back to 2026-09-14) on 2026-10-03. The transcripts (`.txt`) in `temp/` stay, as
      decided. A page left open for days does not clean again until it is reloaded.
- [ ] **Live check of 📂 Browse… with a real choice** — the window was opened and
      cancelled from scripts only; choosing a file in it is the owner's to try.
- [x] **The key and the credit were on different accounts** — resolved 2026-09-25: the
      old key belonged to another OpenAI login (balance $0); the owner put a key from the
      funded marko2212 account into `.env`.
- [x] **Live check of the OpenAI path** (with the owner's OK, synthetic 30 s video):
      gpt-4o-transcribe + 3 screenshots on nano, $0.0023 in total; `usage` is returned
      (300 input / 79 output tokens for 30 s — so the cap guard works on real answers),
      `(~M:SS)` paragraphs with the notes in place, the cost saved with the row.
      Still untested live: a resumed run after a real failure.
- [x] **Live check of the AI title** — done by the owner 2026-09-29 ("radi okej"): a
      7:30 English meeting (MKV) on gpt-4o-transcribe, title on nano in Replace mode:
      "Validation and Release Blockers Coordination", 1,146 → 9 tokens, so nano's answer
      fits the 200-token limit with room to spare. Whole run $0.02, 18 s. Still unseen
      live: a Serbian title, and a Local run with a title.
- [ ] **Live check of the script guard and the History title** (the owner's credit,
      ≈ $0.002): open the 2026-09-29 "Venki join us" entry, whose title nano wrote in
      Chinese, and press 🏷️ New title — it should come back in English, and the entry's
      cost grow by the title. Checked only without OpenAI: on an isolated copy with
      OpenAI unreachable (the warning, the unchanged row) and against a local fake chat
      server (Chinese answer → correction → English title, entry kept open), and in
      AppTest.
- [ ] **Live check of a large recording from a folder** — e.g. the 372.6 MB "Cisco"
      MKV whose upload failed. The isolated check used a 4 MB synthetic MKV and a
      synthetic M4A (extraction, player, a Local run, clean-up leaving the originals).

### P1 — transcript correctness
- [ ] **Fill a half that stays thin from `whisper-1` first, local Whisper only after**
      (the owner's idea, 2026-11-25; tested, not built — the owner decides). `whisper-1`
      over three halves that `gpt-4o-transcribe` had left almost empty gave 269, 294 and
      138 words (6, 16 and 3 before; local `medium` had 264 and 149 for the first and
      third), in 6–10 s each, $0.015 each. Shape: in `_fill_flagged`, send each flagged
      part to `whisper-1` (its segments have real times, like a local pass), align and
      add only what the answer lacks, as now; local `medium` only for a part `whisper-1`
      fails, leaves thin or looped, or adds nothing to. Works without the offline
      backend. **Guard needed:** on a half of 7.8 s of speech in 150 s, `whisper-1`
      wrote the one real sentence six times (48 words; under `LOOP_MIN_WORDS`, so not
      judged looped). Such a half is no longer flagged (under 30 s of speech), but a
      filler segment that repeats the one before it, or lies in measured silence, must
      be dropped. Journal 2026-11-25.
- [x] **The first part of a run had no thin-chunk guard, and a real meeting lost its
      first 4:50 that way** — fixed 2026-11-15 (§3 Transcription, "The first chunk is
      judged once the others are back"). Found on the first real recording through the
      command line, a 15:26 stand-up: part 000 (0:00–4:50) came back with 5 words in
      4.3 s, twice, while a local pass heard about 460–590 words there, and the run
      ended `done` with no notice. Left open on purpose: a recording of one chunk (done
      2026-12-16, the item after next), and the next item.
- [ ] **Transcripts already in History that lost their start** (found 2026-11-15, the
      owner's call). Three earlier runs have a first chunk far under the rest with sound
      in it: History rows 200 (13 words/min against 141; the run started at 14:34 of the
      recording), 207 (50 against 122) and 210 (23, then 2, against 88 — ten minutes).
      Their recordings are still in the project's `Meeting` folder. Running them again
      now recovers the start (about $0.13 and $0.10 for the two shorter ones, $0.26 for
      the long one); row 222 is the stand-up's first, incomplete run and 223 its verified one.
- [x] **A recording of one part was never judged, and a 2:17 call came back with one
      sentence** — fixed 2026-12-16 (§3 Transcription, "A part with nothing to compare
      with is held against slow speech"). 17 words for 98 s of speech, `done`, no
      notice; four models gave 134–147 there.
- [ ] **A voice message with under 30 s of speech is never judged** (found 2026-12-16
      in the replay for the item above; the owner decides). Two stretches of 23 and 26 s
      of speech, sent ten times through four models (personal laptop, rows 362–371),
      came back with 1–29 words, where `whisper-1` gave 57 and 42 (and once 1).
      `THIN_MIN_SPEECH_SECONDS` keeps such a part out on purpose (a rate over a few
      seconds says nothing, §3), and a part under a minute cannot be split
      (`MIN_SPLIT_SECONDS`), so the repair would be the local fill alone, or sending it
      once more whole. First: how many real messages are that short and that thin.
- [x] **A part that loses a stretch without falling to half the others' rate is not
      flagged, so nothing fills it** (found 2026-11-20, rows 240–241). Part 40:03–45:05
      of a 48-minute meeting came back with 108 words/min against about 155 and had lost
      197 words at 40:50–42:30, which only the whole-recording `--verify` found; the
      automatic local fill (§3, "Parts still incomplete…") takes flagged parts only.
      *Done 2026-11-24 the other way, after a second such part (row 254, 0.56): the
      owner had the bar itself raised, so the paid resend takes it and the local fill
      follows when the halves stay under — `THIN_CHUNK_SHARE` 0.75 (§3, "The thin bar is
      three quarters…", with the replay over History). Losses above the bar remain
      (0.76–0.86 seen); the whole-recording `--verify` is the check for those.*
- [ ] **A short last part can lose its closing sentence, and no guard sees it** (found
      2026-11-15, one observation, synthetic English speech). A 2:09 recording cut into
      one-minute parts ended with a 13 s part (1:55–2:08). `gpt-4o-transcribe` answered
      that part with 19 words and left out the last sentence, spoken at 2:02–2:08 ("Point
      14. That is all for today, thank you, and see you next week." — 14 words); the same
      recording sent as one part had it, and so did a local `small` pass. The thin-chunk
      guard stayed silent: 82 words/min against a median of about 123 was above its 50 %
      (since 2026-11-24 the bar is 75 %, but a 13 s part has less than the 30 s of speech
      the guard needs, so it is still not judged), and a 14-word loss is under the cross-check's 25-word minimum too. A 13 s part only
      happens here because of the one-minute setting, but with the default five minutes a
      recording still ends in a part of any length from 10 s up (`MIN_TAIL_SECONDS`).
      Options to weigh, none tried: join a tail shorter than a minute or so to the part
      before it (a six-minute part of dense Serbian is about 1,750 output tokens, close to
      the 1,900 cap guard, which would then split it); or always check the last part's
      end against a local pass of its final seconds. First: see how often it happens on
      real recordings (the last part's words/min against the run's median, from
      `usage_json`, read-only).
- [ ] **Why does `gpt-4o-transcribe` drop most of a part, and does a request option
      prevent it?** (2026-11-16, row 230: 11 words for five minutes of normal speech,
      216 + 206 from its halves.) The next thin part now leaves its first answer, its
      sound and its request in the log and `data/runs/` (§3, "Thin is judged over
      speech"). Then, on the owner's word: one run with `THIN_RETRY_AUTO_CHUNKING=true`,
      and weigh a `language` hint (a half of row 230 came back in Cyrillic; in the live
      check of 2026-11-16 the `chunking_strategy="auto"` answer wrote "last短 break" for
      "Short break" in English speech — 短 is Chinese for "short").
- [ ] **Blind test of providers on real audio before 2027-02-26** (M). 10–15 min of real
      Serbian and Macedonian meeting audio plus an AMR call, hand-corrected reference;
      candidates: gpt-transcribe, ElevenLabs Scribe v2 (Data-use opt-out on), Gemini 3.5
      Transcribe (paid tier), Deepgram Nova-3 (language sr/mk, `mip_opt_out`), Soniox;
      compare WER and which script each returns. The winner gets a thin adapter at the
      two call sites (`transcribe._request`, `vision._describe_frame`). Costs a few
      dollars across vendors — the owner decides.
- [ ] **Local default model** (S). `base` is weak for South Slavic; `large-v3-turbo`
      (1.6 GB) or `medium` would be the honest default — measure CPU time on a real
      meeting first.
- [ ] [due 2027-02-26] **Migrate to `gpt-transcribe` before 2027-02-26** (deprecation + R26, M). WER check
      on the fixture and on one real Serbian meeting judged by the owner, then make it the
      default; `languages=["sr","en"]`, a Latin-script `prompt`, an optional keywords
      field for names and jargon. Chunk length stays 5 min until its output cap is known;
      the `(~M:SS)` placement already works without timestamps. Decide what replaces
      whisper-1 timestamps/SRT (local engine). The diarize model is retired too: dropped.
- [x] **Repetition loops** (R15, S) — done 2026-11-19: `repeat_share()` / `is_looped()`
      in `transcribe.py`, calibrated on 298 saved parts; a looped answer is sent again in
      halves like a thin one, and a half still looped is marked (§3, journal 2026-11-19).

### P2 — responsiveness and UI
- [x] **A visible Stop button next to the progress** — done 2026-09-30 (the owner's
      "uradi sada dugme stop"): "⏹ Stop" under Start while a run works, the same
      mechanism as the toolbar's Stop (§3 UI).
- [x] **Transcript box** (R20, S) — done 2027-01-02: read-only, scrolls, has a copy
      button, in the Result panel and in History (§3 UI / flow).
- [x] **Delete needs a confirmation** (R11) — done 2026-11-04, inline rather than a
      popover: Delete asks once with Cancel first, where the button was; Clean
      temporary files asks too (§3 UI, the delete bullet).
- [ ] **Several recordings from the folder source** (S–M). The queue takes uploads
      only; the folder source still picks one recording. A multi-select there could
      feed the same queue (`queue_done` by path instead of upload id).
- [x] **Same-name uploads in one queue** (S) — done 2027-01-02: the second one's copy is
      `call (2).wav`, its WAV and MP3 likewise (§3 UI / flow).
- [ ] **Search in history** (R23, S–M). Filename and text, with diacritic and script folding.
- [ ] **Parallel API calls** (R16, M). Thread pools for chunks (3–4) and frames (6–8),
      progress reported on the script thread; start frame extraction while chunks run.
      Twice as many chunks since R01 make this more worthwhile.

### P3 — on-screen context quality
- [ ] **The caption prompt describes the call window** (R29, S). Describe only shared
      content; NONE for a participant grid (12–24% of notes are only about the call UI).
      Bump `vision._CACHE_VERSION` with it.
- [ ] Smaller: a pixel-diff second opinion for panel-sized changes dHash misses (R28);
      repeated screens re-captioned (R40); downscale frames to 512 px, ~83% less upload
      (R42); an honest time estimate — recorded usage is done, see §3 (R39); faster
      scene scan (R41).
- [ ] **Local OCR as a cheaper visual layer** — reads slide text for zero tokens and fixes
      the "slides differing only in text" dedup limit; adds a second system binary.
- [ ] **A duplicate-screen rule that sees same-template slides but not the call UI**
      (L; S3, §3). Thumbnail rules with motion masks were built and measured
      2026-09-27; on real Teams recordings they counted the active-speaker border and
      tile rearrangements as new screens. Needs a way to ignore the participant area
      (avatars do not move) before it can replace the dHash. A cheap side finding:
      comparing with the last three kept screens instead of one stops a screen that
      toggles back and forth from being described each time (a real 29-minute call at
      slider 5: 23 → 4 frames with the dHash alone) — not adopted, since it also drops
      a genuine return to an earlier slide.

### P4 — hygiene
- [ ] Rest of R07: transcript output files (`temp/transcript_<name>.txt`) are still named
      after the upload, so two tabs with the same file name share them (the uploads and
      their WAVs no longer do, since 2027-01-02; a `call.mkv` and a `call.mp4` still
      share `temp/call.wav`).
- [x] **`make backup`** (R24) — done 2027-01-02: `db.backup()`, with the integrity check and
      the time in the name (§3 Data).
- [ ] Consider a backup before automatic schema migrations (R57): `db.backup()` is there
      for it since 2027-01-02.
- [ ] **Streamlit 1.66** (S–M, ~1 h; no urgency) — go straight to it, not 1.64: 1.64
      was assessed safe 2026-09-25 and 1.65–1.66 add nothing that breaks the app
      (assessed 2026-10-30, journal). Needs `wrap=True` on the checkboxes/buttons
      directly in the left column; re-check the uploader CSS (`stFileUploaderDropzone…`),
      the job/fragment/watchdog behaviour (§3 UI) and the screenshot tool's selectors,
      then retake the screenshots with `run.ps1` and compare. Consider
      `streamlit[performance]` (1.66 made `httptools` optional). If staying on 1.56, bump
      tornado and pillow instead (R31).
- [x] **`load_dotenv(override=True)` → `env_file=BASE_DIR / ".env"`** (R34) — done
      2027-01-02: the environment wins over the file (§3 Configuration).
- [x] **`.env.example` without a fake key** (R37) — done 2027-01-02: the line is empty,
      which counts as not set.
- [ ] Config and repo: duplicated constants (R46 rest);
      `.gitattributes` with `*.sh text eol=lf` (R54); current action versions and a pinned
      setup-uv (R33 rest); Docker cache, non-root user, `.env` passing and a `temp/` volume
      so checkpoints survive a recreated container (R53); openai SDK bump and jiter for
      Python 3.14 (R27); drop pydub (R17); privacy wording and README fixes (R47, R55);
      Host allow-list (R30). (Auto-clean of old uploads, R48 rest, was done 2026-09-30 —
      §3 Data; the README screenshots, R35, were retaken 2026-10-21 — journal.)
- [ ] **Transcript files in `temp/` (`transcript_*.txt` / `.srt`)** — left out of the
      one-day cleanup by the owner (2026-09-30, "to ćemo kasnije"). They are small and the
      Result panel reads them; decide whether they follow the same rule (the history
      keeps the text anyway) or a longer one.
- [ ] **A committed live-check harness.** Today's browser checks used a copy of the app
      with a fake, slow OpenAI client (every request logged with its thread) and
      puppeteer scenarios, kept only in the session scratchpad. Committing them (e.g.
      `scripts/dev/`, paths from env vars) would make "check it live" mechanical.
      A start: `scripts/dev/readme-screenshots/` (2026-10-21) already copies the app,
      starts it isolated, makes recordings and drives the page — a live check can grow
      from it.
- [ ] **The trim caption's total is a second longer than the recording elsewhere**
      (S, low; seen in the 2026-10-21 screenshots). A 9:25.0x recording: the player and
      the folder list say 9:25, the caption under the slider "1:40 of 9:26; 7:46 left
      out" — `_trim_caption` gets `last = ceil(duration)`, the slider's end. Give it the
      duration itself (formatted like the list) and keep `ceil` for the slider only.
- [ ] Review leftovers (low): a stalled upload can wait 4 × 300 s before failing; the SDK
      may resend a chunk after a read timeout (possible double billing); a genuine Russian
      passage inside a Serbian meeting is transliterated too; Macedonian counts as Serbian;
      the developer menu's "Clear cache" stays usable during a run and clears session
      state; a Stop landing in the tens of milliseconds between Start and the job leaves
      it to run on the next rerun.
- [ ] Review leftovers of 2026-10-03 (low, from reading): **a Stop that lands in the
      milliseconds after the history row is saved** (between the insert and the next
      session-state access) retires the job with "stopped before it finished … Start
      transcribes it from the beginning" although the row is saved — pressing Start would
      pay again and save a second row. Suggested fix: record the row on the job dict right
      after the insert (a dict write is no stop point) and let `_settle_job` say the run
      finished. Smaller: a Stop during the title request loses that paid title (it is
      bought again on the next Start). Two tabs titling one row at once can lose one cost
      update (2026-09-29 review).

### P5 — features and later
- [ ] **Live transcript: candidates from the research of 2026-12-05**
      (`docs/live-features-research-2026-12-05.md` §3). *A, a session that can be left
      to Claude:* **A1 to A5 are built** (the owner, 2026-12-05 22:10: "start with A1
      to A4"; §3 Live transcript, the last entries; the skill's text went with them):
      the stop after ten quiet minutes, `live --detach` and `--wait`, the small window
      with Stop (without a Windows toast: §3 says why), `live --check` and Test the
      sound. Open in A: A6, stop when the call has ended (after a trial: the registry
      signal for it does not work on this laptop); a `SessionEnd` hook that stops a
      session Claude started (optional, research §3 A5). *Not built, waiting for his
      choice. B, during the call:* B1 preset questions, B2 marks in the transcript (`live
      --mark`), B3 "a question for me" as a flag, never an answer by itself, B4 a
      notification on a chosen word. *C, after:* C1 keep the session's sound in two
      channels for the accurate transcript, C2 the outcome in one step from a template,
      C3 a living file per client (private skill), C4 a profile per client. Recommended
      next: B1 and B2, then C1 and C2; B3 only after the labels have
      been seen on real speech. The same document's §6 has the notes for building each
      (where it goes in the code, and the traps: a mark must go through
      the session, the file's only writer; a sound file must stay readable when the
      session is killed), §7 the researchers' advice that was not followed and why, §8
      smaller ideas, §4 what is recommended against (answers that fire by themselves, a
      search index over meetings, an MCP server for now).
- [ ] **Rough edges of what was built on the night of 2026-12-05** (seen while building,
      none of them met in use yet; each is small):
      the test of the sound puts its whole answer into one paragraph on the tab (the
      speakers' part and the microphone's would read better apart); ~~`live --wait`
      waits the full 20 s when `process.json` is empty (a start apart that failed
      before it wrote anything, or one that was killed) before it falls back to the
      status~~ (*gone since 2026-12-06:* the answer is waited for only while the
      session's process is there; after a killed session the wait returned in 2 s); a
      window whose session's process dies before it
      takes the lock shows "Starting…" for 30 s and then leaves without a word; a turn
      whose `committed` event never comes would keep `unsettled` above zero and with
      it the quiet stop from ever firing (it fails towards listening on; the four-hour
      limit still ends it); the window writes its place into the preferences at every
      release of the mouse button, also after a plain click; no mutation run was made
      over the new code (the earlier three were: 40, 27 and 54 bugs put back and
      caught), and the new tests were written by the same hand as the code.
- [ ] **Rough edges of what was built on 2026-12-06** (the title at the end of a
      session, the shorter sidebar, the tab order; each is small): the page does not
      say a live session's title anywhere but in History's list, and History does not
      redraw by itself when a session ends, so the row and its title appear at the next
      click; with the AI title off, a title made with `live --title` is stored and in
      the answer but not shown on the page (the page shows no AI titles then); a
      session that failed because the key was refused still asks for its title once
      (refused too, nothing paid, one more line in `notices`); a title request that
      hangs holds the session's answer back, and `live --wait` gives up on it after
      three minutes and answers from the status, without the title; `process_alive`
      takes a process id that Windows has given to another process for the session's
      (then the wait lasts its three minutes); one test failed once in a full run on
      2026-12-06 at about 09:23 and in none of the six runs after it, and its name was
      not kept (journal 2026-12-06): if a run on GitHub fails on a test that passes
      when run again, that is the one to look at; the README's screenshots and
      `demo.gif` show the old tab order and the old sidebar until they are retaken
      (the next item).
- [ ] **Rough edges of what was built later on 2026-12-06** (the Settings tab, the
      pause that ends a paragraph, Pause and Mark, the small window's buttons):
      **the README's three screenshots and `demo.gif` still show the sidebar** and
      three tabs; the Settings tab is decided and built, so they can be retaken once,
      and the tool needs a change first (`scripts/dev/readme-screenshots/demo.py`
      cuts the picture "right of the sidebar" at 310 px; README says under
      "Screenshots" that the pictures are older than the tab); a mark made on the
      page or in the window carries no words (only `live --mark "…"` does); a pause
      counts as quiet, so a break longer than the quiet minutes ends the session:
      if that bites in real use, the choice is between not counting a pause and a
      longer limit while paused; `rename` of a live transcript by name alone changes
      History only, and the Live tab's last session then still names the old file
      (give the new path); the small window is 20 px lower once a session has ended
      (its text takes the lines it needs then); the unfolded window with preset
      questions (B1) is not built; changing a running session's languages or delay
      is not built (the tab says what the session started with instead); the
      Settings tab cannot be opened from a message that names it (Streamlit's tabs
      cannot be switched from code in this version); on the tests' page (AppTest) a
      run that Start interrupts leaves its start form under the running view's row
      of buttons, so the tests draw the page once more after Start (`_start` in
      `tests/test_app_live.py`): a browser does not show that.
- [ ] **Rough edges of what was built at noon of 2026-12-06** (the levels, the pause
      changed while a session runs, the names kept and hidden, the test of the sound
      that moves): **none of it has run on a real call or with a real key**: the
      sessions of the trial ran on a pretend connection, and the bars were seen on
      this laptop's own devices in a quiet room (the microphone's bar moved, the
      speakers' stayed empty because nothing was played); a level in a session is
      the loudest moment of the last second, so its bar moves once a second, while
      the test's moves five times a second; the bar's colour goes by the fixed level
      of speech, not by the room's own level, which the detector also weighs: in a
      loud room a bar can be green for sound the session does not take for speech;
      the start form does not notice a session that was started elsewhere (a
      command, Claude) until the page is drawn anew, as before this pass; changing a
      running session's names, languages or delay is not built; **Test the sound**
      is still a button beside Start (it could become a small link now that a
      running session shows the same bars: the owner's to say); how much the names
      help has not been measured (the page has no field for them since 18:39 of
      that day: `LIVE_KEYWORDS` or `--keyword` only); Mark is in the small window only,
      and since that evening only once it is switched on in that box (off by
      default), and goes for good if it is not used on the next real calls; the
      small window is 22 px
      higher than it was; the README's pictures are older still (see the item
      above).
- [x] **A folding settings box on the Live tab** (the owner, 2026-12-06 17:37: "a
      folding box called Settings on the Live tab, where I set everything and close
      it, and such boxes on every tab with that tab's own settings?"). **Built at
      18:18 on his "da, kreni" of 18:02** (§3, "The live settings are one box on the
      Live tab"; journal 2026-12-06 (part 5)), as recommended but for one thing: the
      box stands first on the tab, not under Start, so that it is in the same place
      idle and running and is drawn before anything that starts the page anew. What
      was recommended at 17:53: yes on the Live tab, as the **one** place of the live
      settings (the block leaves the Settings tab, which keeps what holds for the
      whole app: the key, the AI title, Latin script, the working files); closed by
      default, under Start, outside the part that redraws itself, given a `key`
      (Streamlit 1.56's `st.expander` takes one, so whether it is open is kept by
      the key; widgets in a closed one are still drawn, so their values are
      kept). The names' field and the Mark switch go into it, and the switch
      that hides the names is then no longer needed. The pause stays in the open
      (it is changed while a session runs); while a session runs the box says that
      a change holds from the next Start. Not on the other tabs: Transcribe has its
      choices in the open already, History has none. Nothing to add to the tab's
      face now that the names are hidden.
- [x] **Questions of 2026-12-06, 11:10** (his message after the commit; answered
      with recommendations at 11:15, and **built at noon on his "da, kreni"**, with
      one thing he added while it was being built, the switch that hides the names'
      field: §3, from "What is set for one session stands on the Live tab" on;
      journal 2026-12-06 (part 3). Left as recommended and not built: the quiet
      minutes changed mid-session (they stay on Settings), the test as a link. What
      follows is the record of what was asked and recommended).
      He asked them after dictating through the live transcript for the first
      time: every sentence came out as its own paragraph, 2 to 5 seconds apart, in
      Cyrillic (the Latin switch is off). His saved pause stood at 1.5 s at 11:14
      (he had raised it from 1 s himself); which of the two that dictation ran with
      is not known.
      (1) *What is "Names and terms to recognise" for?* It is sent to the live model
      as `keywords` when the session starts, so that names are written right; the
      page keeps it only while it is open (`LIVE_KEYWORDS` in `.env` is its other
      source), and its effect on his speech has not been measured. Recommended:
      keep it, remember it like the other settings, say on the page what it does.
      (2) *Is Mark worth keeping?* The least proven part: Claude finds what matters
      in a transcript without it. Recommended: off the Live tab, left in the small
      window and as `live --mark`; out altogether if he has not pressed it after a
      few real calls.
      (3) *Settings in two places, the sidebar back beside the tab?* Recommended
      against (two widgets for one setting have to be kept in step by hand, and the
      sidebar takes the width he asked back that morning). What he wants is to set
      things where he starts: of all the settings only the pause that ends a
      paragraph is changed from session to session (dictation against a meeting),
      so that one moves to the Live tab, beside the names and the microphone; the
      rest stays on Settings.
      (4) *Can settings be changed while a session runs?* Not now: everything is
      read at Start. The pause and the quiet minutes could be read by the session
      the way Pause and Mark are (a file in `temp/live`); names, languages and
      delay would need the session's settings sent to OpenAI again, which has not
      been tried on the live model; the microphone means opening a device
      mid-session. Recommended: the pause first, names later if missed.
      (5) *The sound test: a countdown on its button, a level that moves, or no
      test at all?* A running session shows no level either (`_Runner.status` has
      none). Recommended: one level indicator (speakers, microphone), shown in the
      running session and in the test; the test then counts its seconds down
      beside the button (it has to stop being one blocking call for that); with
      levels in the session the test is needed only before a call or without a
      key, and can become a small link.
      (6) *What is ffmpeg for in the live transcript?* Nothing, with the speakers
      and the microphone: the sound comes from Windows as raw samples. Only
      `live --from-file` (a recording played as if it were a meeting) uses it; the
      red line about a missing ffmpeg is drawn above all the tabs.
- [ ] **Live transcript, what was left out on purpose** (2026-12-04; research §11 to §13):
      a second engine behind the same capture (Soniox: $0.12 an hour, Serbian and
      Macedonian listed, speaker labels) and the comparison of engines on the owner's own
      speech, which the 2027-02-26 migration (P1) needs anyway; telling the others in
      the call apart from each other (an engine with speaker labels; "me" and "them" are
      told from the two devices since 2026-12-05, §3);
      a small always-on-top window that leaves the screen capture (measured possible from
      Python); a summary and a follow-up email after the call; a glossary per project;
      a live engine on this laptop's NVIDIA card for meetings that must not leave it;
      following a change of the default output device during a session (review of
      2026-12-05, A7: a headset plugged in mid-call leaves the old loopback silent while
      the microphone still delivers, so the session looks healthy without the other
      side; README says to stop and start); a History row for a session that was killed
      (its text is in `data/live`, the row is made only when the command ends by
      itself); the answers' cost saved with the History row; a voice model instead of
      loudness for the pauses. Of these, the small window was built on 2026-12-05 (A3,
      §3); the summary and email (C2) and the glossary (C4) are candidates in the
      bullet above.
- [x] **A Claude skill on top of the command line** — written 2026-11-15, outside this repo
      (`C:\Work\claude\skills\video-to-text\`; §3 Command line, last bullet). Its listing
      and estimate steps were run on the real folders, its pair-moving helper on a made-up
      pair, and a real stand-up went through the whole flow the same day (journal
      2026-11-15 part 5).
- [x] **A first real OpenAI run through the command line** — done 2026-11-15 on synthetic
      recordings, `--screens`, `--verify`, `--srt`, the title and a killed-and-resumed run
      included (§3 Command line, "Checked live against the real OpenAI API"). A real
      meeting followed the same day and exposed the first-chunk loss (§5 P1).
- [ ] **Compare local `large-v3` with `gpt-4o-transcribe` on one real meeting** (offered
      2026-11-15, not asked for yet). Free but slow, and `large-v3` is a 3 GB download;
      it would turn the model decision in §3 from one side-by-side with `whisper-1`
      into a measurement on the owner's own speech (English with accents, Serbian).
- [ ] **An MCP or HTTP wrapper over `runs.run`** — only when a caller cannot run a command on
      this computer (§3 Command line).
- [ ] **Show the OpenAI credit left** (asked 2026-11-03). The owner chose a read-only
      Admin key to ask Claude about spend: `C:\Work\tools\openai-potrosnja.py` (outside
      this repo; key in `C:\Work\.secrets`, see `PLAYBOOK-API-PRISTUPI.md`), so
      nothing in the app yet. OpenAI has no
      documented endpoint for the remaining prepaid balance (community request of
      2025-11-05; OpenAI support on 2026-10-28: "I'll pass this feedback along").
      The undocumented `GET /v1/dashboard/billing/credit_grants` is reported to answer
      403 to project (`sk-proj-`) keys; the Costs API (`/v1/organization/costs`) needs
      an Admin key (`sk-admin-`) and gives spend, not balance. Options: (a) the owner
      types the balance once (and again after each top-up) and the app subtracts the
      costs it recorded since — no new key, but blind to other apps on the same
      organization; (b) the same subtraction with OpenAI's own spend from the Costs
      API — needs an Admin key on this computer. Not tried against the live API.
      Topping up cannot go through an API either (no payment endpoint was found); OpenAI's
      **auto recharge** (Billing settings: a threshold, the amount, an optional monthly
      cap; at least $5) does it without logging in — the owner's own setting.
- [ ] **"The last 15 minutes are silent — leave them out?"** (S). The loudness the
      picture of the sound is drawn from (`waveform.loudness`) already shows a long
      quiet tail or head; a one-line suggestion with a button that sets the slider
      would save the drag. Needs a threshold that ignores a Teams waiting room and
      hold music — check on real recordings first (aggregates only).
- [ ] **Meeting summary and action items** (R38, M). An explicit button, gpt-5.4-mini, stored
      in a new nullable `summary` column; hidden for very short transcripts. `titles.py`
      is the pattern (one chat request, usage record, failure only warns). *2026-11-15:* with
      the command line, Claude reads the transcript and writes the summary with the
      project's context — decide whether this is still wanted inside the app.
- [x] **AI titles for older rows** — done 2026-09-29: "🏷️ Make a title" in a History
      entry, and "🏷️ New title" for a row that has one (to replace a bad title), while
      the mode is on; its cost is added to the row (§3 AI title).
- [ ] **Hosting** *(researched)* — Hugging Face Spaces or an Oracle Always Free VM; users
      must bring their own OpenAI key. Needs a **concurrency limit + queue** if the offline
      engine is ever public. The folder source switches itself off when the server does
      not listen on loopback only; `ALLOW_LOCAL_FILES=false` makes that explicit.

---

### Carried over from other documents (2026-12-25)

Collected on 2026-12-25 from the journal, the research documents and the long items above, so that `otvoreno.py` lists them; the details stay where each line points.

- [ ] **Owner:** say what the live sessions of 2026-12-08 (15:22) and 2026-12-15 (two) showed against the list "for him to look at on the next call"; Claude then writes it into the journal (details: "Waiting for the owner", the questions of 2026-12-07).
- [ ] **Owner:** decide the sentence said to the other side of a call and which meetings are never transcribed live (details: `docs/live-assistant-research-2026-12-04.md` §10 and §12).
- [ ] **Owner:** the functional specification of the product (asked 2026-12-07, not written): say whether it is wanted and where it goes (recommended: outside this public repository) (details: "Waiting for the owner", the questions of 2026-12-07).
- [ ] **Owner:** confirm that the session of 2026-11-20 is finished; Claude then removes its worktree and branch `claude/verify-thin-parts-c5a798` (all of it is in `main`, the worktree is clean, checked 2026-12-25) (details: journal 2026-11-20).
- [ ] Retake the README's three screenshots and `demo.gif`: they still show the sidebar and three tabs, and `scripts/dev/readme-screenshots/demo.py` needs a change first (details: P5, "Rough edges of what was built later on 2026-12-06").
- [ ] Check that a Claude session opened in a fresh clone, by someone with no personal skill of the same name, lists the repository's own skill (details: journal 2026-11-16 (part 2), "Not checked").

### Recurring checks

| What | How often | Last time | Next time | With |
|---|---|---|---|---|
| OpenAI prepaid credit left (it ran out once, on 2026-10-14; $5 lasted about a month then) | not recorded | 2026-10-14 (ran out, topped up) | | OpenAI Billing page; spend: `python C:\Work\tools\openai-potrosnja.py` |
| Model prices in `config.py` against OpenAI's pricing pages | not recorded | 2026-09-25 | | by hand |

## 6. Journal

### 2027-01-02 — Five items of §5: the transcript box, `.env` against the environment, the example file, uploads named alike, a backup

*Personal laptop, at night, on the branch `noc-2027-01-02` in a worktree of its own; not
merged. Everything that ran the app's code had its own `data/`, `temp/` and `uploads/`
and no key; no request to OpenAI.*

- **Transcript box (R20).** `st.code` in the Result panel and in History instead of a text
  box whose edits were lost (§3 UI / flow). Looked at in a browser before and after, light
  and dark. `shoot.mjs` of the README screenshots looks for the new box; the screenshots
  themselves were not retaken (they are out of date already: §5, "Carried over").
- **`.env` and the environment (R34).** `load_dotenv(override=True)` is gone: a variable
  with a value now wins over `.env`, and only the app folder's file is read. Nothing in §3
  asked for the old order; the one decision that mentions it (`LIVE_API_KEY`) worked
  around it. With the old `config.py` three of the five new tests fail. The rule about the
  key keeps its point: emptied or deleted, `OPENAI_API_KEY` still comes back from `.env`.
  To look at on each laptop: whether `.env` holds a variable that is not the app's own
  (`OPENAI_BASE_URL`, `HF_TOKEN`), and whether Windows itself has an `OPENAI_API_KEY`,
  which would now be the one used (this laptop has none).
- **`.env.example` (R37).** Copied and left as it was, its `<your_openai_api_key_here>` was
  taken for a key: the page said "Loaded from `.env`", offered no field, and OpenAI refused
  the first run. The line is now empty, which the settings read as not set, so the page
  asks for a key.
- **Uploads named alike.** The second one's copy is `call (2).wav`, and so are a video's WAV
  and MP3; no copy is written over any more (§3 UI / flow says what reads the name). The
  six new tests fail with the old `audio.py` and `app.py`.
- **`make backup` (R24).** A checked copy of the history beside it, with the time in its
  name; the backfill script's own copying code is gone in its favour (§3 Data). Tried
  on a made-up database only, with a stand-in for `uv`; damaged databases (a broken page
  of the table, and one of a long text, which only the integrity check sees) leave no
  copy behind. On the way: `make` with no target failed in Git Bash and on Linux, at an
  apostrophe in the help text of `sync-live`.
- **Checked:** 936 tests (20 new) with ffmpeg and without it on the PATH, `ruff check` and
  `ruff format --check` clean; Python 3.13 on Windows only (3.12 and Linux are CI's, once
  there is a pull request).

### 2026-12-30 — The Live tab's tests wait 30 seconds for a page, as the flow tests do

*Work laptop, 10:19 to 10:51.* Before the push of the standing window, the full check
on this laptop on battery gave 915 of 916: `test_start_passes_the_settings_and_the_
running_session_is_shown` ended with "AppTest script run timed out after 3(s)", and run
alone, so did the first test of `tests/test_app_live.py`. Measured, the first page of a
process takes 2.9 to 4.2 s on battery (the import of the app), on the commit before the
standing window as well (3.05 to 4.23 s, three runs), so the change did not slow it; CI
passed on GitHub for `b6ca9a2`. The owner: "extend the limit". `_run` in
`tests/test_app_live.py` now makes its page with `default_timeout=_TIMEOUT` (30), the
value `tests/test_app_flow.py` has; the file passes twice (56 of 56) and the full check
without ffmpeg gives 916 passed, on battery. Not changed: `tests/test_app_ui.py` and
`tests/test_app_trim.py`, which make their pages with the default 3 s and passed in both
full runs (they come after the flow tests, which have loaded the app by then).

Also on this day: the personal laptop's commit of 2026-12-25 was rebased and pushed
(`9d61b4d`), this laptop's two commits were rebased onto it without a conflict and
pushed (`77dbd6a`, `b6ca9a2`), and the personal laptop pulled them.

### 2026-12-29 — A session's start, from about 7 seconds to about 3: its process no longer loads what only a recording needs

*Work laptop, 08:09 to 08:27.* The owner, with a picture of the row saying
"Starting…": "speed up the session's start. Can you load that library you do not
need … later, or better only when you need it. Wait, which one? I wait long when
the app is already on and I press Start for the live transcript … and when I start
the app for the first time, though that matters less. Though that too. Think about
it."

- **Where the wait was, measured** (scratch folders, his real key read by the app
  itself and never shown, silence in place of the computer's sound, so nothing of
  his was heard): a start is a new process, and from its start to listening took
  6.6 to 7.7 s. Of that the connection to OpenAI is 1.0 to 1.3 s (the socket 0.8 to
  1.0 s, OpenAI's confirmation 0.2 to 0.3 s), opening the sound devices 0.1 s, and
  all the rest is Python loading code: about 5 s, most of it for `runs` and
  `titles`, which bring OpenAI's library (578 modules), `transcribe`, `vision`
  and `pydub`. Each file costs about 2 ms to open on this laptop (1,045 files in
  2.3 s in a profile), which is why the count of files is what matters; the cause
  of that price was not looked into (an antivirus that reads each file as it is
  opened would look like this).
- **Done** (§3, "A live session's process loads only what a live session needs"):
  `cli.py` loads `runs` and `titles` at the first use (`_on_first_use`). The same
  measurement after: listening after 2.4 to 3.6 s (four runs each: 7.74, 6.55,
  7.20, 6.58 s before; 3.16, 3.58, 2.43, 3.39 s after). `cli.py live --status`,
  which only starts and answers: 2.0 to 2.3 s before, 0.8 to 1.3 s after. It holds
  for Start in the window, Start on the page and the command line alike, and
  needs no restart of his app: every session is a new process.
- **What is left of the wait:** Python itself 0.3 to 0.5 s, the code a live session
  does need about 1.5 s (settings through `pydantic`, `websockets`, the standard
  library; 382 modules where there were 1,170), the connection 1.0 to 1.3 s.
- **His other question, the app's own start, measured and not changed:** Streamlit
  loads in 2.5 to 2.7 s, the page's own modules in 3.9 to 4.1 s more (944 modules:
  the page does need them), then the browser opens and the page runs; only then is
  the small window asked for, and its own process needs 2.2 to 2.3 s. Two steps
  are offered in §5 (a session process kept ready; the window before the page).
- **Seen on the way, not changed:** after Stop the session's process is gone 1.3
  to 1.7 s later, and 1.0 s of that is the wait for OpenAI to answer the closing
  of the socket (`LIVE_CLOSE_TIMEOUT_SECONDS`), which it did not do once in seven
  tries. `live --from-file` still loads `runs` at once (it asks it what kind of
  file it was given), so trials on a recording are not sooner.
- **Tests:** 916 with ffmpeg, one new (a process that imports `cli` must not have
  loaded `openai`, `transcribe`, `vision` or `pydub`; what was left out is there at
  the first use). The whole suite, run while the measurements above loaded the
  machine: 915 passed and the known slow page test
  (`test_start_passes_the_settings_and_the_running_session_is_shown`, 3 s limit)
  timed out; its file alone right after: 56 passed. `ruff check` and `ruff format
  --check` clean. Not run: the tests without ffmpeg (before a push).
- **Not tried:** his own Start after the change (window or page). Nothing is
  committed; `cli.py` and `tests/test_cli.py` join the uncommitted files of the
  entries below.

### 2026-12-29 — The standing window after his first try: Start at once after the end, open stays open, a row that keeps its width

*Work laptop, 05:25 to 05:34.* The owner tried the window of the entry below in
his own app and wrote: "keep the whole row"; after Stop "it takes long before a new
session can be started, should that be shorter"; "why does it take so long to start
a session"; while the mouse is on it "it will not stop, although I ended the
session"; "when I start a session, only for a moment it shows Live transcript and
the panel is somehow wider, then it goes back to the usual narrower one, I do not
know what for"; "when the transcript is open and I stop the session it folds by
itself: if it is open, let it always be open, and if it is shut, let it stay shut";
and, of running the window and the web page side by side, whether a page in a
window without the browser's bars could be "invisible, as this Python code can be".

- **Decided by him:** the whole row stays while nothing runs (§3).
- **Start at once after the end** (§3, "The window stands with the app…", rewritten
  there): the row with Start is back in the same look that sees the end; how the
  session ended is said under the row ("Ended · 1:07 · 4 paragraphs · ≈ $0.01") for
  8 s, for longer while the mouse is on the window; an end that is news stays until
  Start, ✕ or the shortcut. Before, Start came back only after those 8 s, and "Close"
  stood in its place meanwhile.
- **Open stays open, shut stays shut:** one kept choice (`live_window_open`) for
  every state. The window comes up as it was left, also with the app; opening or
  shutting while nothing runs is kept too; a session's end shuts nothing: the
  transcript of that session stays under the row (read from its file, shown from
  its end, "‹ Last sessions" above it), and Copy all copies it.
- **The row keeps its width while a session connects:** it says "0:00" where it said
  "Live transcript" (`TITLE_CONNECTING`, `brief`); that it connects is in the line
  under the row. 406 pixels in every state now (486 while connecting and 462 at the
  end before). A session's own window (where this one is switched off) says "0:00"
  too.
- **Why a start takes seconds, measured** (scratch folders, no session started): the
  session is a new process, and `cli.py live --status`, which does nothing but start
  and answer, takes 2.9 to 4.2 s here; `import cli` alone 1.87 s, of which OpenAI's
  library 1.12 s (a live session uses it only at its end, for the title) and
  `audio` 0.36 s. After that come the sound devices and the connection to OpenAI
  (not measured: that needs a real session). On top of it the window looked only
  once a second: it now looks every 250 ms while a start is on its way, a session
  connects or the last words are finished (`LIVE_WINDOW_QUICK_REFRESH_MS`,
  `_look_after`). Loading OpenAI's library only when it is needed would take about
  a second off every start: not done, §5. *(Done at 08:09 the same day, entry
  above. Measured there in a process of its own it was worth over 3 s, not one:
  the numbers of this bullet were taken with the files fresh in memory.)*
- **Answered, nothing built:** a window of Edge (`--app=`) cannot be kept out of
  screen captures or on top by this app, because Windows lets a process do that
  only to its own windows (`SetWindowDisplayAffinity`); the recommendation of
  2026-12-28 to try that first is withdrawn (§5, rewritten). What can be tried
  instead: the page inside a window of this app's own (a web view, `pywebview`
  over WebView2), which is ours to keep out of captures; whether the page's
  picture inside it is left out as well has to be seen in a trial.
- **Tried on a made-up session** (`try_window.py --stay`, left open and left shut,
  his kept size 427,290): 406 pixels wide in every picture; left open, 406 by 290
  from the first picture to the last, the ended session's text under the row with
  its last paragraph in sight; left shut, one row throughout (a second line only
  for "Starting…", "Connecting to OpenAI…" and the end's words). Start was back
  11.9 s after the press that started the session, in the same look that saw its
  end; the words went 8 s later.
- **Tests:** 915 pass with ffmpeg (one more than an hour before: the window looks sooner while something is waited for; the test of a session shown in the standing window is rewritten for Start at once, the kept open state and the end's words; `ended_line` and "0:00" while connecting are in the tests of what the row says). `ruff check` and `ruff format --check` clean.
- README, the page's help, `docs/live-mode-spec.md` and `try_window.py` (it follows
  the end by what the window says; open or shut as it is told) say it.
- **Not tried:** a real session; how long the real connection takes.
- **Not committed** (the owner says when).
- **Where it stands at 05:36, for whoever goes on** (the owner asked for it to be
  written down before the conversation is compacted).
  *The working tree of the work laptop*, on `main` at `50976f3` (committed
  2026-12-16, not pushed), holds everything of 2026-12-28 and 2026-12-29
  uncommitted: `live_window.py`, `live.py`, `config.py`, `app.py`,
  `tests/conftest.py`, `tests/test_live_window.py`, `tests/test_app_live.py`,
  `README.md`, `CLAUDE.md`, the skill, `docs/PROJECT.md`,
  `docs/live-mode-spec.md`, and the new `scripts/dev/live-window/try_window.py`.
  *His own app* runs from this working tree (restarted by him at 05:08), and its
  small window is a process of 05:08 with the code of that minute: the changes
  of this entry are not in it. A restart of the app does not replace it (the
  app only asks a window that lives back on the screen): he closes it from its
  menu (**Close the window**) and presses **Show the small window** on the Live
  tab. That holds after every change to `live_window.py`, and is the price of a
  window that outlives the app (§5, his to say whether it should).
  *Asked of him and not answered yet:* whether to load OpenAI's library only
  when needed, for a start about a second sooner (§5; asked once at 05:35, not
  to be asked again unless he raises it; *he raised it at 08:09: "speed up the
  session's start", done, entry above*). *Open from before:* when to commit
  and push, and the personal laptop (§5; asked on 2026-12-29 04:26, not asked
  again).
  *Not tried by anybody yet:* a real session started from the window; the
  changes of this entry in his own window.
  *The pictures shown to him* are outside the repo, in
  `Video-to-text-doc - Slike\`: `2026-12-29_0458_prozorcic-sa-dugmetom-start.png`
  (the first version), `2026-12-29_0534_start-odmah-posle-kraja-ista-sirina.png`
  and `2026-12-29_0534_otvoren-ostaje-otvoren.png` (this entry), and his own
  picture of the wider row, `2026-12-29_0525_1_prozorcic-siri-dok-se-povezuje.png`.
  His prompts are in `Video-to-text-doc - Promptovi.txt` beside that folder. The
  patch scripts of the day were in the session's scratch folder and go with it;
  what is worth keeping is `try_window.py` in the repo.
  *Next, on his word:* the quicker start (§5); commit; the two laptops in line;
  the page in a window of the app's own, as a trial (§5).

### 2026-12-29 — The small window stands with the app: Start, back to that row after Stop, the last sessions

*Work laptop, 04:33 to 05:05.* The owner, on the first step recommended for "the
window as the front of the app" (§5): "do this: the small window opens together with
the program and stands as one row with a button for the start. It starts a session
the way the page does, and after Stop it goes back to that row. Under the arrow
would be the last sessions."

- **Built** (§3, "The window stands with the app…"): `live_window.py --stay`, opened
  by the page once for each start of the app; the same row with "Ready" and a green
  Start; Start as on the Live tab, with what Settings keeps; every session shown in
  it, whoever started it; back to the row 8 s after the end; the last eight live
  sessions of History under the arrow, a click opens one, Copy all copies it; one
  window instead of two (the session's own window is not opened while this one
  lives). A switch in the Live tab's Settings box, on unless switched off; **Show
  the small window** also on the start form.
- **Code:** `live_window.py` (`ready`, `past_line`, `stand`, `with_the_app`,
  `start_session`, `_open`; in `_Window`: `_look_standing`, `_look_session`,
  `_attach`, `_go_idle`, `_start`, `_fill_past`, `_past_chosen`; `menu_lines` and
  `close_hint` take `stays`), `live.py` (`hold_window` and the three beside it
  take `None` for the standing window; `past_sessions`, `past_text`;
  `PREFERENCE_WINDOW_STAY`, `ChosenSettings.window_stay`), `config.py`
  (`LIVE_WINDOW_STANDING`, `LIVE_WINDOW_PAST_SESSIONS`), `app.py`
  (`_live_window_with_the_app`, `_save_live_window_stay`, the second button).
- **Tried on a made-up session** (`try_window.py --stay --kept-size 427,290
  --open`, his kept choices; no sound, no network, a scratch database with three
  made-up sessions): the window is 406 pixels wide in the row with Start, with the
  last sessions open (406 by 290), while starting, listening and back in the row;
  486 while the row says "Live transcript" and 462 while it says "Ended · 1:07",
  as before; its right side stays at the same pixel through all of it. From the
  press on Start: connecting after 2.8 s, listening after 6.1 s (the made-up
  session connects for 3 s), its end at 11.4 s, the row with Start again at 19.7 s
  (8.3 s after the end).
- **Tried with the page, on a copy of the code without `.env`** (no key, a scratch
  history; port 8599, the built-in browser): the window's process (`live_window.py
  --stay`) came up when the page was first opened, one window of 406 by 38 pixels;
  `show(None)` and `start()` from other processes opened no second one; without a
  key Start answers "No OpenAI API key: set OPENAI_API_KEY in the app's .env
  file.", which is what the row then says; a made-up session beside it was shown in
  the same window (the time, Stop), its end as "Ended · 1:10", and the row with
  Start was back after it; **Show the small window** on the start form left one
  window, and opened a new one after the window's process had been ended. The copy,
  its app and its windows were stopped and removed afterwards. The owner's own app
  (running since 04:04) was not touched.
- **A false alarm, and what it left in the script:** in two earlier runs the window
  stood somewhere else at the end (its right side at 577 and at 1697 instead of
  1600), and the end stayed 11 to 12 s instead of 8. No fault of the placing: a
  real mouse took the trial window by its row and moved it (the end stays for as
  long as the mouse is on the window, which is what gave it away; the same happened
  once in the trial with the page, where the kept corner went from 1500,700 to
  1513,616). The script now
  says "dragged with the mouse during the run" when the kept corner changed, and
  follows the started session by what the window shows, not by fixed times.
- **Tests:** 914 pass with ffmpeg (ten new: the row with Start and its three states; the last sessions as History's live rows, a line each; the standing window asked for and no second one opened; with the app unless Settings says no; what Start starts; a session shown and the row with Start again, news until Close; why nothing started; hidden or closed; the tab's second button; the switch in Settings). `ruff check` and `ruff format --check` clean. The page tests
  never open the window: `tests/conftest.py` replaces `stand` and `with_the_app`.
- README, the page's help, the skill, `CLAUDE.md`, `docs/live-mode-spec.md` and
  `scripts/dev/live-window/try_window.py` (`--stay`) say it.
- **Not tried:** a real session started from the window (his key, his sound); ✕ and
  the shortcut on the standing window with a real mouse and keyboard; the window
  beside his app as he runs it (his app was started before this change: it opens
  the window after a restart).
- The pictures of the trial, on one sheet, are outside the repo:
  `Video-to-text-doc - Slike\2026-12-29_0458_prozorcic-sa-dugmetom-start.png`.
- **Not committed** (the owner says when). Uncommitted in the work laptop's working
  tree now: everything of 2026-12-28 and 2026-12-29 (the list in the entry below,
  plus `tests/conftest.py`).

### 2026-12-29 — A larger button for the arrow; "Show the small window" on the Live tab; the personal laptop read

*Work laptop, 04:00 to 04:30.* The owner, after the pictures of 2026-12-28: "enlarge
the button that folds the transcript"; "the personal laptop is on now, check it"; and,
taking yesterday's offer, "add the Show the small window button on the Live tab".

- **The personal laptop, read over SSH, nothing changed there** (`drugi-laptop.py
  veza`, then a script that only reads): no uncommitted change and no stash, so the
  width was not solved there and left uncommitted. It is behind and ahead at once:
  it never pulled `d258624` and `d4800f9`, and it holds `c045249` (2026-12-25 09:00,
  "docs: open items and recurring checks carried into Next steps", `docs/PROJECT.md`
  +19 −1), which is not on GitHub. Its kept choices: `live_window_size` = 549,489,
  `live_window_open` = on. A dry run on copies (`git merge-file` over the three
  versions of `docs/PROJECT.md`, same line endings) merges `c045249` with
  `origin/main`, with this laptop's `50976f3` and with today's text without a
  conflict. Nothing was pulled, rebased or pushed on either machine; the order is in
  §5, "Waiting for the owner".
- **The arrow's button** twice as wide as Pause, its arrow larger; the row 406 by 38
  pixels here. **Show the small window** on the Live tab: §3, "A larger button for
  the arrow; the window asked back from the Live tab" (how a window that lives is
  told from a missing one, and why one window stays one).
- **Found while trying, and closed:** started anew, a window is on the screen after
  3.4 s here, and a second press in that time started a second window. `main` takes
  the session's window lock before it builds anything; a process that finds it held
  asks the first to show and leaves.
- **Tried on made-up data** (scratch folders throughout): `try_window.py` hides the
  window and has another process call `live_window.show` — shown again; with no
  window, two calls 0.4 s apart give one window, a third call a few seconds later
  starts none, and no file is left in the state folder once the session and its
  window are gone. **And through the page:** a second copy of the app on port 8599
  over the made-up session, in the built-in browser: the button stands beside Stop
  and Pause, a press opened the window (406 by 38), a second press left it at one.
  Not tried: ✕ with a real mouse followed by the page's button (the hidden case was
  tried only through the script), and a real session.
- **Tests:** 904 pass with ffmpeg (four new: asked back or started; a second window
  leaves; a new session clears what earlier windows left; the tab's button), the
  slow one of 2026-12-15 among them this time. `ruff check` and `ruff format
  --check` clean. Not run without ffmpeg (that is for before a push).
- README, the page's help, the skill, `docs/live-mode-spec.md` and
  `scripts/dev/live-window/try_window.py` (it now also hides the window and asks it
  back) say it. The open items of 2026-12-28 in §5 are written as `**Owner:**` with
  `[from …]`, as `c045249` writes them.
- **Not committed** (the owner says when).
- **Where it stands at 04:30, for whoever goes on** (the owner asked for everything
  to be written down before the conversation is compacted). All of 2026-12-28 and
  2026-12-29 is in the working tree of the work laptop, uncommitted: `live_window.py`,
  `live.py`, `config.py`, `app.py`, `tests/test_live_window.py`,
  `tests/test_app_live.py`, `README.md`, `CLAUDE.md`, the skill, `docs/PROJECT.md`,
  `docs/live-mode-spec.md`, and the new `scripts/dev/live-window/try_window.py`.
  `50976f3` (2026-12-16) is committed here and not pushed. He was asked "commit
  these changes?" and has not answered; the question about the window as the front
  of the app (§5) is unanswered too, and was not asked a second time. His own app
  was started before these changes: it shows the new button after a restart. The
  pictures shown to him are outside the repo, in `Video-to-text-doc - Slike\`
  (`2026-12-28_1835_prozor-pre-i-posle.png`,
  `2026-12-29_0422_vece-dugme-sa-strelicom.png`,
  `2026-12-29_0426_dugme-prikazi-prozorcic-na-live-tabu.png`); his prompts are in
  `Video-to-text-doc - Promptovi.txt` beside it. The scripts of the two days that
  are worth keeping are in the repo (`try_window.py`); the rest was in the
  session's scratch folder and is gone with it. Next, on his word: commit; bring
  the two laptops in line (§5); then he tries a real session (§5, the first item).

### 2026-12-28 — The live window as wide as its row every time; a large arrow for the transcript; the dots at the left end

*Work laptop, from 18:10.* The owner, with a picture of the opened window about
160 pixels wider than its row: it still opens wider than agreed ("I already asked
you to solve this"); look whether it was solved on the personal laptop and not
committed; what does ✕ do ("I practically lose that window"); the three dots,
"somehow between stop and x"; the Transcript button too large, "only one large
arrow"; and a question: the window as the front of the app, in the end without
the browser.

- **The personal laptop could not be asked:** `drugi-laptop.py veza` hung without
  an answer (stopped by hand) and every Remote Control session of that machine is
  offline, so it sleeps or is off. What can be told from here: the fix of 2026-12-15 was
  made on this laptop and is in `origin/main` (`d258624`), and `origin/main` has
  nothing this checkout lacks. Whether something uncommitted lies there is open
  until that laptop is awake.
- **Cause, change, what was not chosen:** §3, "As wide as its row every time…".
  In short: a kept size counted as pulled by hand, so the fix of 2026-12-15 did
  not apply; a kept width is no longer taken back at all.
- **Tried on made-up data** (scratch `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR`, a made-up
  session that holds the lock and writes a status, the real window; no mouse or
  key touched, the window's own methods called), with `live_window_size` =
  427,290 and the transcript open from the start, as on this laptop. The code as
  it was (`git archive HEAD`): 507 wide while connecting, still 507 with a row
  of 427. Now: 462 while connecting (the row then says "Live transcript"), 382
  once it listens, the row 382, the right side at the same pixel throughout;
  opened 382 by 290 (the kept height); the menu under the dots with left sides
  in line; the hint "Shut the transcript" over the arrow; pulled 150 wider it is
  532, shut and opened again 532, pulled back 382 and following the row again.
  A picture of before and after was shown to him
  (`Video-to-text-doc - Slike\2026-12-28_1835_prozor-pre-i-posle.png`, outside
  the repo).
- **The trial is a script now:** `scripts/dev/live-window/try_window.py` (the
  made-up session as a child process, the window in this one, a picture and the
  widths after each step; `--kept-size`, `--open`, `--code` for another copy of
  the code). It was written from nothing on 2026-12-08 and again today.
  `CLAUDE.md` says to try the window with the owner's kept choices: the fault
  was reported twice because the fix of 2026-12-15 was tried with nothing kept.
- **✕:** not changed; `Ctrl+Shift+Space` is taken by Windows here (checked), so ✕
  hides and the shortcut shows. Told to him, with an offer (§5).
- **His question** (the window as the app's front): answered with a
  recommendation, nothing built (§5, "Waiting for the owner").
- **Tests:** `tests/test_live_window.py` follows (the kept width is not taken
  back, with the figures of this laptop; a pulled width holds for the session
  and is left again at the row's width; a large arrow alone and a small one
  beside a word; the menu's left side in line with the dots). `ruff check` and
  `ruff format --check` clean; 899 of 900 tests pass with ffmpeg, the one being
  `test_app_live.py::test_start_passes_the_settings_and_the_running_session_is_shown`,
  which passes alone (slow under the full suite here, as on 2026-12-15 and
  2026-12-16). Not run without ffmpeg (that is for before a push). README, the
  page's help, the skill and `docs/live-mode-spec.md` say the new row.
- **Not committed** (the owner says when). Not yet seen in a real session.

### 2026-12-16 — A recording of one part is held against slow speech

*Work laptop, written at 18:09, a session started from another one.* A 2:17 phone call
(`.amr`, one part 0:00–2:12, History row 36 here) came back `done` with 17 words for
98.2 s of speech (10 words/min), an empty `notices` and one sentence of transcript; the
same command with `--from 0:00 --to 2:17` through `gpt-4o-transcribe`, `gpt-transcribe`,
`gpt-4o-mini-transcribe` and `whisper-1` gave 134–147 words (rows 37–40). The thin guard
compares a part with the run's others, and a part alone has none.

- **Measured first** (read-only, numbers only, both laptops' History; the personal one
  over SSH with `drugi-laptop.py pokreni`, a script that opened the database read-only):
  484 whole-looking parts with 30 s of speech or more, and the 87 one-part runs. Whole
  answers of one part: 82 words/min of speech or more; total losses 0–11; partial
  losses 64–108. The choice and the figures are in §3, "A part with nothing to compare
  with…", and in `config.py` beside `THIN_ALONE_TYPICAL_WORDS_PER_MINUTE` (80; the bar
  is three quarters of it, 60).
- **Built:** `_votes` (who sets a typical rate) out of `_thin_floor`; `_judge_unjudged`
  holds a part against slow speech when nothing votes, without the loudness check (there
  is no normal part to measure against); `alone` goes through `_send_again_in_halves`,
  `_transcribe_span`, `_send`, `_auto_chunking_retry` and `_chunk_record` into the
  records, the `⚠️` line, the warning and the log line; `chunk_records` adds
  `sent_again` (figures of a replaced answer) to the row; `describe_alone` gives the info
  notice, first in `runs.run_warnings`.
- **Tests:** seven new in `tests/test_pipeline.py` (an only part at 10, 55, 65 and 85
  words/min; one that stays thin; one with 20 s of speech; one whose other part is a
  silent tail); three older ones got audio or answers a real run would have (two had a
  5-minute and a 2-minute tone answered with a few words, which is now rightly a thin
  part), and the one that keeps the first answer out of the row checks `sent_again`.
  With the rule switched off, four of the new tests fail. `ruff check` and
  `ruff format --check` clean; 900 tests pass with ffmpeg, 899 of 900 without — the one
  is `test_app_live.py::test_start_passes_the_settings_and_the_running_session_is_shown`,
  which passes alone (the page is slow under the full suite here, as on 2026-12-15).
- **Checked through the command line** with `scripts/dev/fake_openai.py`, scratch
  folders and a copy of the code with no `.env` above it, on a 2:03 synthetic call: see
  §3. Seen there: the fake's own answer, one sentence twelve times, is (rightly) judged a
  loop, so a whole answer for such a check must not repeat itself.
- README (features) and the repo's skill (step 4, the second case) say it. Committed
  locally, not pushed (the owner says when). Open: §5 P1, "A voice message with under
  30 s of speech is never judged".

### 2026-12-15 — The opened live window comes up as narrow as its row

Work laptop, 11:00. The owner, with two pictures: opened, the window was about a
hundred pixels wider than when he pulled it as narrow as it goes; "I want it always,
when I first open it, like on the right, then I can make it larger if I want".

- **Cause:** the transcript opens while the row still says "Live transcript", so the
  window took that row's width; when the row said only "0:06" a moment later, the
  row got narrower and the window did not (it only grew with a wider row). No size
  was kept in the history database, so it was not a size pulled earlier.
- **Change (`live_window.py`):** while the size was not pulled with the mouse, in
  this session or an earlier one, the opened window follows its row's width in both
  directions, its right corner staying. Once pulled, it keeps that size, as before.
- **Tests:** a new one in `tests/test_live_window.py`; the old one for a wider row
  now says that window was pulled. `ruff check`, `ruff format --check` and 892 of
  893 tests pass; `test_app_live.py::test_start_passes_the_settings_and_the_running_session_is_shown`
  fails on this laptop with and without the change (the page takes longer than the
  test's 3 s).
- **Pushed** on the owner's word ("yes, send it") as `d258624`; CI green.
  Not yet seen in a real session.

### 2026-12-14 — Everything since 2026-12-06 pushed, so that the work laptop gets the Settings tab

Personal laptop, from 09:56. The owner asked whether the last work had gone to
GitHub, because on his work laptop the last tab was not Settings. It had not:
GitHub and that laptop stood at `f432a57` of 2026-12-05 20:39, when the settings
were still in the sidebar. His word after the answer: "yes, push".

- **Committed and pushed:** the three earlier commits and the seventeen files of
  2026-12-07 (parts 5 and 6) and 2026-12-08 (parts 1 to 3), no new code.
- **Two commits rebuilt before the push:** the tests used the name of a real company
  as an example of a name to recognise, and this repository is public. It is
  "Contoso" now, also in the two commits that were not yet pushed, so their hashes
  changed: `0e9c3e8` (was `e0f2226`) and `93276ce` (was `a7f772e`); the entries
  below name the new ones. Nothing else in them changed (compared tree with tree).
- **Read before the push, by patterns and not line by line:** all the text that was
  not public yet: no keys, no addresses, no names of people, no private folders.
- **Checked:** `ruff check`, `ruff format --check` and 892 tests, with and without
  ffmpeg.
- **On the other laptop:** `git pull` and the page started again. `pyproject.toml`
  and `uv.lock` did not change, so nothing is to be synced.

### 2026-12-08 (part 3) — The names' field back in the Live tab's Settings box

Personal laptop, from 02:19 to 02:39, right after the session was compacted. The
owner: "put the names field back in Settings" (his "go" to the recommendation of
part 2).

- **Built** (§3, the paragraph on the names, "The field is back since 2026-12-08
  02:35"): `live.py` (`PREFERENCE_KEYWORDS`, `typed_keywords`, `chosen_settings`
  reads the stored names before `.env`'s), `app.py` (a text area in
  `render_live_settings` under the languages and the delay, `_save_live_keywords`,
  the count in the line over Start through `_live_choices`), `cli.py` (the help of
  `--keyword`), a comment in `config.py`. Tests: the three that said "from `.env`
  only" rewritten (`test_live.py`, `test_cli.py`, `test_app_live.py`), two new
  ones (how typed names are read; an emptied field means none and is kept), the
  box's test names the text area, and the History test that said the page has no
  text box now names this one. 892 in all (890 before).
- **Looked at first, read-only** (`names_prefs.py`, counts only): his `.env` names
  17, and no `live_keywords` is stored in his database, so reading that
  preference again brings nothing old back for him.
- **Tried** on the scratch copy's own page (port 8765, scratch data, no key, 17
  made-up names): the field shows them all on two lines; "; teams;Blue Lagoon"
  typed at the end and applied gave 18 (the repeated one dropped, semicolons read
  as commas), and the line over Start said "18 names and terms"; no exception.
- **In his checkout since 02:35**, copied while his page was open in the Browser
  pane and no session or window was running. His page, by structure only: the
  field is there with 17 items, not disabled, the line over Start says "17 names
  and terms", four tabs, no exception; nothing was stored by looking (checked
  again with `names_prefs.py`).
- **Checked:** `ruff check`, `ruff format --check` and 892 tests in the copy, with
  and without ffmpeg; in the checkout the lint and the four changed test files
  (363), and the code compared file by file with the tested copy (the same).
- **Docs:** README (the box, the `live` row, the `.env` keys), `.env.example`, the
  skill, `docs/live-mode-spec.md`.
- **Not covered:** no real session was started with the field (no OpenAI call),
  so that the typed names reach the model is known from the tests' fake start
  only; how much names help is still not measured.
- **Where it stands** (written at 02:39): **not committed**: seventeen files since
  `93276ce` (parts 5 and 6 of 2026-12-07 and the three parts of today together);
  three earlier commits not pushed. **Waiting for him:** the word to commit;
  where the specification goes, if anywhere; the window in a real session with a
  real mouse. The check script and a picture of the field are in
  `research_notes\Live review 2026-12-05\first-meeting-2026-12-07\`.

### 2026-12-08 (part 2) — Three dots for the menu, the arrow drawn, the bars of pause further apart, the opened transcript as wide as the row

Personal laptop, from 01:54 to 02:13, right after the session was compacted. The
owner, with two cut-outs of his window (the Transcript button, the pause sign):
the arrow by Transcript placed better; the two bars of pause a little further
apart; three upright dots, as settings, that give what a right click on the row
gives; opened for the first time, the transcript as wide as the row. And a doubt,
not a task: if the specification goes into `docs` in the repository, whoever takes
it copies the whole application; "you have a journal of all you did, maybe that is
in the repository too". At 01:56: "what do you think, should we bring this [the
names] back from env to settings". At 02:10: "document at the end, then I
compact".

- **Built** (§3, "Three dots for the menu, the arrow drawn…"): `live_window.py`
  (`BUTTON_MENU` and its sign, `_ARROWS`, `beside`, `sign` and `signed` with a
  place, `_smooth`, `_sign_tall`, `popup_under`, `_menu_pressed`, `_menu_by`, the
  hint over the dots, `_PAUSE_GAP` 0.5, the opened width from the row),
  `config.py` (`LIVE_WINDOW_TEXT_CHARACTERS` removed), two new tests of the window
  and the test of the pause sign rewritten for the wider gap. README, the skill
  and the spec's log say the same.
- **Tried** in the scratch copy on made-up data (`window_try.py`, generated
  events, a pretended place of the mouse): the row reads dot, time, loudness,
  Copy all, Transcript, pause, stop, dots, ✕ and is 549 by 46 pixels (527 before);
  opened with nothing kept it is 549 by 467, its right corner where it was and
  nothing in the row moved; the dots open the same four lines as a right click,
  the menu's right side in line with theirs and 5 pixels under them; it stays
  while the mouse is on the dots (1.4 s), a second click closes it, it closes
  once the mouse is off both, and a right click on the dots opens it too; the
  hint over the dots says "Settings"; everything the try of 00:05 checked still
  holds (the corner kept, the switches, out of a capture: 2,982 points, two
  windows; neither popup took the keyboard). Looked at in the pictures, enlarged
  four times: the arrow stands beside the word at the height of the middle of
  the letters, the bars of pause are three pixels wide and six apart.
- **Found on the way:** the dots first drawn (radius 0.14 of the sign, 0.36
  apart) ran into one line; the test written for them caught it, and their
  distance is now never less than their size and two pixels.
- **His own kept size** (read-only, `window_prefs.py`): `527,467`, the old row's
  width, so his window already opens as wide as the row (549 now, the least);
  nothing of his was changed.
- **Answered, nothing built:** the repository is public (MIT licence), and
  `docs/PROJECT.md` with this journal and all decisions is in it and pushed up to
  2026-12-07. Recommended: write the specification, but outside this repository
  (the private workspace repository); the code and the journal already give a
  copier more than a specification would, so if copying is the worry, the lever
  is the repository being public, not the specification. The names: recommended
  again, the field back in the Live tab's Settings box, waiting for his "go".
  §5, "Waiting for the owner".
- **Slip:** once more a script with `\n` in it went through a Bash heredoc (the
  patch of the try script; it did what it should, the try ran from it).
- **Checked:** `ruff check`, `ruff format --check` and 890 tests in the copy, with
  and without ffmpeg; in the checkout the lint and the window's, the live page's
  and the database's tests (105); his page loads with four tabs and no exception
  (structure only). The app had been started anew at 01:49; no session and no
  window was running during the copy.
- **Where it stands** (written at 02:13): in his checkout since 02:08, **not
  committed**: twelve files since `93276ce`; three earlier commits not pushed.
  The card for `docs/SPEC.md` of 00:15 was never started and named the place he
  now doubts: withdrawn at 02:13; a new one once he says where. **Waiting for
  him:** the word to commit;
  his "go" for the names' field; where the specification goes, if anywhere; the
  window in a real session with a real mouse. Where things are: the try and its
  pictures in `research_notes\Live review 2026-12-05\first-meeting-2026-12-07\`
  (version 5's in `archive\2026-12-08_0005\`); `Verzije.html` (versions 1 to 6)
  and his two pictures of 01:54 in `video-to-text - Slike\`.

### 2026-12-08 — Everything at the right and the window grows to the left; Copy all in the row; drawn signs; a menu and a hint

Personal laptop, from 23:50 on 2026-12-07 to 00:14. The owner, after the session
was compacted, with seven pictures (the dictation's field with a sentence misheard,
his window of part 6 open, its pause button, the Live tab's Settings box and two of
its fields): Copy all into the row, between Transcript and the loudness; the pause
sign centred; everything stuck to the right, so that ✕ does not jump when the
transcript opens and shuts; a settings on a right click, with the switch for
screenshots and the shortcut, and the shortcut said over ✕; "think what else of
the settings you would add there"; whether the pictures of Cluely are kept; what
was taken out (the names), was that its purpose and can it come back; how Claude's
dictation corrects itself. While it was being built: is all he says kept as a
functional specification of the whole product, to rebuild it from with an AI.

- **Built** (§3, "Everything at the right and the window grows to the left…"):
  `live_window.py` (the row packed from the right, `opened_at`, `from_corner`,
  `_put`, `_corner`, `_refit`, `sign` and `signed`, `_Popup` with `_Menu` and
  `_Hint`, `menu_lines`, `close_hint`, `popup_at`, `_follow_settings`), two
  constants in `config.py`, three help texts in `app.py` and its two boxes written
  at every draw; four new tests of the window, the tests of the drag and of the
  pulls rewritten for the corner, one of the page extended.
- **Tried** in the scratch copy on made-up data (`window_try.py`: generated
  events, and a pretended place of the mouse for the menu, no real mouse moved):
  nothing in the row moves on the screen when the transcript opens and shuts, ✕
  included (each part's place compared); the window grew 272 pixels to the left
  and its upper right corner stayed; Mark from the menu comes into the row left of
  Copy all and the row grows to the left; the switch for screenshots from the menu
  reaches Windows at once, and a capture of the window's and the menu's places is
  the sheet alone (2,946 points, two windows); the menu stays under the mouse and
  closes 0.8 s after the mouse left, at a press on the row, and at Hide; neither
  the menu nor the hint took the keyboard; the hint over ✕ comes after its delay
  and names the shortcut; a drag and pulls keep the corner, and the next session's
  row would stand where this one shuts; at the left of the screen the opened
  window is moved right by 242 pixels and back; Reset puts it 24 pixels from the
  work area's corner with nothing kept; the longer title at the end grows the row
  to the left. The row is 527 by 46 pixels here, the opened window 799 by 467.
- **Found by the first run of the try:** nothing in the code. The try's picture of
  the menu came after the menu had closed itself (the real mouse was not on it),
  so the try now says where the mouse is taken to be.
- **Answered, nothing built:** the pictures of Cluely are kept (three of 22:23 in
  `video-to-text - Slike`, each with a row in its README). The names: as in part 3
  of 2026-12-07; seventeen are in his `.env`, and the app was started anew at
  23:39, so sessions started from the page since then send them. The dictation: as
  in part 3; asked of the documentation again, nothing new is documented. The
  specification: §5, "Waiting for the owner".
- **Slips:** twice more a script with a backslash in it went through a Bash
  heredoc (both did what they should; the results were looked at); a command with
  `rm` on a relative folder was refused by the harness, and the pictures went to a
  new folder instead.
- **Checked:** `ruff check`, `ruff format --check` and 888 tests in the copy, with
  and without ffmpeg; in the checkout the lint and the window's, the live page's
  and the database's tests (103); his page loads with four tabs and no exception
  (structure only).
- **Where it stands** (written at 00:14): in his checkout since 00:09, **not
  committed**: twelve files since `93276ce` (parts 5 and 6 of 2026-12-07 and this
  entry together); three earlier commits not pushed. No session and no window was
  running during the copy. **Waiting for him:** the word to commit; the window of
  this version in a real session with a real mouse (the menu most of all); whether
  the names' field comes back; whether `docs/SPEC.md` is to be written; and what
  was waiting before (which version he prefers, whether Pause stays in the row).
- **After that, to 00:15, and at 01:09** (his word then: "document everything you
  did, and then we compact"): the specification was put to him as a session of its
  own (a card in the app, "Funkcionalna specifikacija aplikacije (docs/SPEC.md)":
  only that one file, from the code first, no commit; nothing runs until he starts
  it). Four pictures of this version were sent to him, and the reply ended with one
  question, **not answered yet**: should the names' field come back to the Live
  tab's Settings box. Recommended next for the window's menu, not built: the pause
  that ends a paragraph, then the size of the text and how see-through it is. Said
  to him as different from what he may expect: the menu does not close at a click
  elsewhere (the window never has the keyboard) but when the mouse leaves it; at
  the bottom of the screen the row still goes up when the transcript opens; the
  shortcut is shown in the menu, not changed there. Where things are for the next
  session: the try and its pictures in `research_notes\Live review
  2026-12-05\first-meeting-2026-12-07\` (version 4's in its `archive\`); the
  owner's pictures and `Verzije.html` (versions 1 to 5) in `video-to-text - Slike\`;
  the scratch copy this was built in is temporary and need not be kept.

### 2026-12-07 (part 6) — The row's buttons at the left, every edge and corner pulls, a hollow arrow, a drawn scrollbar, a softer red; the versions side by side

Personal laptop, from 23:17. The owner, after a session with the row of part 5,
with six pictures (his window open, its row over another window, the pause button,
the full arrow, a hollow arrow and Claude's scrollbar as models): the window is to
be pulled from any side and any corner, as every Windows application; all the
row's buttons on one side, so that Transcript is clicked in the same place open and
shut; Transcript where Pause was, Pause beside Stop; a nicer pause sign (it may
leave later); the arrow hollow; the scrollbar as in Claude; Stop in a gentler,
pastel red; and pictures of the versions of the window kept as version 1, 2, 3, so
that he can compare them tomorrow. At 23:25, while it was being built: "document
everything at the end, and then we compact".

- **Built** (§3, "The row's buttons at the left, every edge and corner pulls…"):
  `live_window.py` (the row's order and side, `_edge`, `_edge_row`, `_pulled` for
  eight directions, `_Scroll` with `thumb` and `scrolled_to`, the signs, the red),
  the help texts in `app.py`, a comment in `config.py`; one new test (the
  scrollbar's thumb) and the test of pulling rewritten for all sides.
- **Tried** in the scratch copy on made-up data (`window_try.py`): the button that
  opens the transcript is on the same pixel before and after; the order in the row
  is Transcript, pause, stop; a generated drag on each of the eight edges and
  corners changes only the sides it names; the thumb dragged up turns the text up
  and a click under it turns a page; the rest as in part 5 (also the capture with
  the switch on: the sheet alone, 5,369 points). **Found by the try:** the place
  kept after a pull from the left was the old one, because Tk had not yet drawn the
  window where it was told; the place is now taken from the pull. The row is 422
  by 46 pixels here (410 in part 5: the edges and the time's least width).
- **The versions:** `video-to-text - Slike\Verzije prozorcica\Verzije.html`, beside
  the prompts' file and outside the repository: versions 1 (12:24), 2 (20:24), 3
  (22:40) and 4 (23:24), each with what changed, pictures of the try and his own
  screenshots. The window before 12:24 was never photographed. His six pictures of
  23:17 are kept and listed in that folder's README.
- **Not done, and said to him:** a row that stands at the right or lower edge of
  the screen still moves with the window when the transcript opens there; the
  scrollbar has no arrows at its ends.
- **Checked:** `ruff check`, `ruff format --check` and 884 tests in the copy, with
  and without ffmpeg; in the checkout the lint and the window's, the database's and
  the page's tests (136); his page loads with no exception (structure only).
- **Where it stands** (written at 23:29, before the owner compacts the session):
  in his checkout since 23:28, **not committed**: eleven files since `93276ce`
  (parts 5 and 6 together: seven of code and tests, four of docs); three earlier
  commits not pushed. Nothing running, nothing half done. The workspace's files
  (the rule about pictures, the playbook, the private skill, its journal) are
  committed and pushed. **Waiting for him:** the word to commit; to start the app
  anew once (the names of part 3); the window of version 4 in a real session with
  a real mouse (a window that is already open keeps the old code); which version he
  prefers; whether Pause stays in the row.

### 2026-12-07 (part 5) — The window as one short row, grey, round, a little see-through, pulled with the mouse; History searched and sorted

Personal laptop, from 22:23, after the session was compacted. The owner, with five
pictures (his window open and paused, the History tab, three of another program,
Cluely): the opened window is to be spread and shrunk with the mouse; History is to
have a search and a sort by date, ascending and descending; the window is to look
like that program's (a very short main row, the transcript under the Transcript
button, its grey and its contrast, round as Claude Code is and no rounder, a little
transparent, the box that is always seen permanently smaller), with whatever else
of it is useful; and the pictures he sends are to be kept on this computer, those of
other programs above all, and medical reports too (the picture stays here, what was
read from it may go to GitHub).

- **The window** (§3, "Short, grey, round, a little see-through…"): one row that is
  always there (about 410 by 47 pixels here, against about 400 by 130), the line
  under it only while something is the matter, Mark and Copy all over the opened
  text, Windows 11's round corners and line, buttons as smoothed pictures, 0.93 of
  its own colour, and the opened window pulled by its lower edge, right edge or
  corner and kept that size (`live_window_size`). `config.py`
  (`LIVE_WINDOW_OPACITY`, `LIVE_WINDOW_TEXT_LEAST_LINES`), `live_window.py`, two
  help texts in `app.py`, four new tests.
- **History** (§3, "History is searched in Python…"): `db.list_transcriptions(search,
  oldest_first)`, `db.count_transcriptions`, a Search field and Sort by date on the
  tab (`HISTORY_ORDERS`), two new tests.
- **Tried** in a scratch copy on made-up data (`window_try.py`, rewritten): the
  window is see-through now, so a picture of its place would carry what lies under
  it; the try puts a plain sheet of its own under the window and keeps a picture
  only when the sheet's colour is in all four corners (one picture was rightly
  dropped: something else stood in a corner). Seen in the pictures: the row, the
  paused row with its line, the opened window, a selection by a drag, the window
  pulled smaller and at its least, stopping, ended. By the generated mouse: a drag
  over the text selects, by the title it moves, the corner changes both sides, the
  lower edge the height, the right edge the width, never under 410 by 214 nor off
  the screen, and the size comes back when it is opened again. **With the capture
  switch on, a capture of the window's place showed the sheet alone** (5,520
  points looked at): Windows leaves a see-through, rounded window out as it did the
  square one. The wheel, Copy part, the shortcut and ✕ hold as before.
- **Not taken from that program**, and why, is in the decision. Its two separate
  boxes are the one thing he may have meant and did not get; it is in §5 for him to
  say.
- **Pictures he sends are kept from now on** (his rule of today, written into the
  workspace's shared rules and its Claude playbook, "Slike iz razgovora"): this
  project's are in `video-to-text - Slike\` beside the prompts' file, outside the
  repository, with a list of what each showed and what was taken from it. The
  sixteen earlier pictures of this session were copied there as well, by the time
  they were sent.
- **A slip, the fourth of the day:** two small scripts with `\n` in their strings
  went through a Bash heredoc again (one was run and did what it should, one was
  deleted unrun); the rest were written with Write. Nothing was damaged.
- **Checked:** `ruff check`, `ruff format --check` and 883 tests (877 and six new)
  in the copy, with and without ffmpeg; in the checkout the lint and the window's,
  the database's and the page's tests (135); his page loads
  with no exception and its History has the two new fields (structure and counts
  only).
- **Where it stands:** in his checkout, **not committed** (seven files of code and
  tests, four of docs, since `93276ce`); three earlier commits still not pushed. A
  window that is already open keeps the old code; the next session starts the new
  one, and the page needs no restart for History. Nothing running.

### 2026-12-07 (part 4) — The window after he used it: selecting works, clearer borders, a drop-down button, a wider text

Personal laptop, from 20:19. The owner, with a picture of the window open during a
session of his own: the text cannot be selected, the whole window moves instead;
the borders are unclear, everything greyish; Show less should be a simple drop-down
button; the text can be much wider than the small window.

- **Built** (§3, "The small window has a frame…", "Four things changed the same
  evening"): a drag moves the window only when the press fell on a grip; lighter
  buttons with a line around each, a darker lined text with larger letters;
  **Transcript ▼** / **▲** at the right of the row; the opened text 84 characters
  wide and 16 lines high, the window growing with it and staying on the screen
  sideways too. `config.py` (`LIVE_WINDOW_TEXT_CHARACTERS`, new;
  `LIVE_WINDOW_TEXT_LINES` 14 to 16), `live_window.py`, two help texts in `app.py`,
  three new tests.
- **Why the fault got through at noon:** the selection was tried by setting the
  `sel` mark, never by a drag. The try now generates the press, three moves and the
  release on the text and on the title: the text selects and the window stays; by
  the title it moves. With a real mouse it is his to try.
- **Tried** in a scratch copy on made-up data (`window_try2.py`, pictures of the
  window's own rectangle): closed 402 pixels wide, open 820; everything of noon
  still holds (the wheel, Copy part, the shortcut, ✕, the capture switch, shut
  brings back the size and the place).
- **A slip, the third of the day:** the documents' passages were swapped by a small
  Python script passed through a Bash heredoc, with `\n` in its strings (the rule
  says Write or Edit for any text with a backslash). Each swap asserted that its
  old text stood exactly once, and the diff shows only the lines meant.
- **Seen in his picture, not asked:** his own Serbian speech is written in Cyrillic
  (the languages named are `sr, en, mk`). Not changed: transcripts keep the script
  the model returned unless the Serbian-to-Latin setting is on (§3, his choice of
  2026-09-25; the live transcript follows the same setting). Told to him.
- **Checked:** `ruff check`, `ruff format --check` and 877 tests (874 and the three
  new ones) in the copy, with and without ffmpeg; in the checkout the lint and the
  window's and the page's tests; his page loads with no exception (looked at by its
  structure only).
- **Where it stands** (written at 21:24, before the owner compacted the session; his
  "dokumentuj sve" and then "comituj"): committed with this entry (eight files since
  `0e9c3e8`: four of code, four of docs). **Not pushed:** three commits now
  (`ebc2e74`, `0e9c3e8` and this one); the push waits for his word. Nothing running,
  nothing half done; the workspace's files (the private skill, two playbooks, its
  journal) are committed and pushed (`2d79a4e`). **Waiting for him:** to start the
  app anew once (the names, part 3); the window with a real mouse on the next
  session (the drag over the text, the wider text at the edge of his screen); what
  the next real call shows with the names and the new paragraphs; whether the names'
  field should come back to the page; the word to push. A window that is already
  open keeps the old code until the next session starts one.

### 2026-12-07 (part 3) — Names for the model, taken from the meeting's own mistakes; how Claude's dictation puts itself right; the commit

Personal laptop, from 20:11. The owner, after compacting the session: maybe the
names are useful after all, fill them in yourself from the mistakes of this
morning's meeting; how does the dictation in Claude Code correct itself, research it
and maybe build it here; "what is `LIVE_KEYWORDS`, is it what I was talking about,
that we took out earlier"; "komituj sve".

- **`LIVE_KEYWORDS` is that function** (§3, "The names for the model…"): on
  2026-12-06 its field left the page at his word, the function stayed (`.env`,
  `--keyword`). No code changed today for it.
- **The names** (read-only, counts and candidates only): the words the meeting's
  transcript writes with a capital letter more often than without, grouped by like
  spelling. One colleague's name is there ten times in six spellings and never
  right; another's in three; a system's name once as an English possessive; the
  owner's own name seven times in two English forms. Spellings were taken from his
  project documents (how often each form is written there), not from the sound.
  Seventeen written into `LIVE_KEYWORDS` in his `.env` by a script that prints only
  that no such line was there, the line counts (17 to 18) and that every other line
  is unchanged. Checked with the app's own code on scratch data folders: a session
  started now would send seventeen. `.env` is ignored by git; no name is in the repo.
- **For him to do once:** start the app anew. The page that is running read `.env`
  when it started (`get_settings` is cached), so sessions started from it still go
  without names until then. Not done for him: his page was open on port 8501.
- **The dictation** (§5, the questions of 2026-12-07, 10): documented for `/voice`
  only; provisional text until the transcript is final, hints from the project's and
  the branch's name, Serbian not among the languages listed; no history of his
  speech, no second pass documented; the desktop app's microphone is not documented.
  Recommended: nothing to build, for the reasons there.
- **Committed** at his word, with the work of 2026-12-06 evening and of today (17
  files since `ebc2e74`). **Not pushed:** his word was to commit, and `ebc2e74` of
  2026-12-06 is not pushed either; the push waits for his word. Before it: `ruff check`, `ruff format --check`
  and the tests, with and without ffmpeg, on scratch data folders.
- **Kept outside the repo** (`research_notes\Live review 2026-12-05\`, a row each in
  its README): `names_in_transcript.py`, `set_live_keywords.py`,
  `check_live_keywords.py`.
- **Still waiting for him:** the word to push (two commits); what the next real call
  shows (§5, "For him to look at on the next call"), now with the names; whether the
  names' field should come back to the Live tab's Settings box, so that he can see
  and change them there.

### 2026-12-07 (part 2) — Paragraphs that end where a sentence does; the window opens, has a frame, a shortcut and a capture switch

Personal laptop, 12:03 to 12:42. The owner's "da, kreni" of 12:03 to the order
proposed at 11:17: the paragraphs, the frame, the switch with the shortcut, then the
part of the window that opens.

- **Built** (§3, "A paragraph ends at the pause…" and "The small window has a
  frame…"): `Step.cut` and the writer that lets a cut turn's paragraph go on
  (`_say`, `_go_on`, `sentence_break`, `ends_sentence`,
  `LIVE_PARAGRAPH_SOFT_SECONDS` 30, `LIVE_PARAGRAPH_MAX_SECONDS` 90); in the window a
  one-pixel frame, **Show all** / **Show less** with the whole transcript in colours,
  **Copy part** for a selection, the wheel (`watch_the_wheel`), the shortcut
  (`hotkey.py`, `Shortcut`, `Ctrl+Shift+Space`), ✕ that hides while there is a
  shortcut; in the Live tab's Settings box **Keep the small window out of
  screenshots and screen sharing** and **Shortcut that hides and shows the small
  window**; the help of **Mark who speaks** no longer says the labels were never
  tried.
- **Checked, in a scratch copy:** 874 tests with ffmpeg on PATH and without it
  (12:36; 59 new: the cutter, the writer, a session that keeps fluent speech in one
  paragraph and tells its text the pause, where a sentence ends, the shortcut's
  reading, the window's settings and pure parts, the page's switch and field). 36
  bugs put back one at a time: 35 caught, and the 36th was a check that did nothing
  (an empty part of a shortcut is refused by the key's own reading), so it was
  taken out. **The window itself is Tk and not in the tests:** built on scratch data
  with a made-up status and transcript, shown for a few seconds and looked at in
  pictures of its own rectangle (frame, three buttons, the opened text with its
  colours and its end followed, the selection and "Copy part", the dark scrollbar);
  by the same script: only what is new is added, a place scrolled to is kept, a
  wheel message as Windows sends it turns the text up and down, the shortcut's
  message hides and shows the window (registered with Windows as `Ctrl+Shift+F23`
  for the try, so that no key of his was taken), ✕ hides it, the capture switch is
  followed at the next look, Show less brings back the size. **Estimated on the
  morning's meeting**, counts only: 113 paragraphs instead of 185, 61 % ending
  where a sentence does instead of 25 %.
- **Two slips of mine:** the first pictures were of the wrong place on the screen (the
  script's process was not told the screen's scale, so Tk's coordinates were not
  Windows'): a strip of whatever stood there was saved for a minute, two of the three pictures were looked at, and all were deleted
  at once; the script now takes the rectangle from Windows and keeps a
  picture only when all four corners have the frame's colour. And twice a small
  script was written through a shell heredoc although it held backslashes (both ran
  right, each guarded by its own asserts; the rule is the Write tool).
- **Into his checkout at 12:36:28** with his page on 8501 open, no session running:
  loaded again without an exception; the Live tab's box has the new switch (ticked)
  and the shortcut's field (`Ctrl+Shift+Space`), his other values as they were (the
  pause 2 s, `sr, en, mk`, 10 minutes). Ruff clean; 874 tests in the checkout
  (12:38).
- **Docs:** README (the feature list, the Settings box, the small window, how a
  paragraph is cut), the public skill, `live-mode-spec.md` (log), §3 / §4 / §5 here;
  the private skill, the workspace journal and `PLAYBOOK-WINDOWS-SKRIPTE.md` (a Tk
  window without the keyboard: selection, wheel, shortcut; a picture of one's own
  window).
- **Not seen:** a real call on any of it (§5, the questions of 2026-12-07).
- **Kept outside the repo** (the review folder beside it, `research_notes/Live review
  2026-12-05/first-meeting-2026-12-07/`, described in that folder's README): the
  script that builds and tries the window, its three pictures (made-up words), the
  two that count a transcript's shape and replay it through the new writer (counts
  only), and the list of the 36 bugs. The scratch copy the work was done in is in the
  session's scratchpad and may be gone.
- **Where it stands** (written at 12:42, before the owner compacted the session):
  not committed: 15 changed files and 2 new ones (`hotkey.py`,
  `tests/test_hotkey.py`) since `ebc2e74`, all of it in his checkout and loaded by
  his page; nothing running; the workspace's own files (the private skill, the
  playbook, its journal) committed and pushed (`e04d971`). **Waiting for him:** the
  word to commit and push; the names for `LIVE_KEYWORDS`; what the next real call
  shows (§5, the questions of 2026-12-07, "For him to look at on the next call").
  Nothing is half done.

### 2026-12-07 — The first whole meeting on the live transcript: what it showed, nine recommendations

Personal laptop, 11:09 to 11:17. The owner's message of 11:09, after a team call he
had just held with the live transcript running (10:16 to 10:59): look at how it came
out (sentences, paragraphs, `Me:` / `Them:`); did the pause he changed during the
call count; a light frame for the small window; is it on purpose that a screenshot
leaves the window out, and what does Cluely have there; a button on the window that
opens the whole talk; a question box there or not; his Claude session's token and
LiteLLM for titles and thinking; should the key be editable on the page.

- **Read, at his word, read-only:** the session's transcript and log. Counts only are
  written down (§5, "The first real use of the live transcript", "Seen on
  2026-12-07"); none of the meeting's words are in the repo.
- **Found:** the labels held on their first real call; three paragraphs in four end
  inside a sentence, because fluent speech reaches the 15 s limit of a turn before
  any pause that is set; the pause changed at 10:36:11 was taken by the running
  session and changed almost nothing for that reason; names came out in several
  spellings; the window served him through the call.
- **Looked up:** Cluely's guide and support pages (its shortcuts, "Make invisible",
  what its widget shows: the transcript is in its dashboard, not in the widget);
  Anthropic's pages on what a subscription's login may be used for (`claude -p` is
  the documented way for a program; the token is not to be held by another one);
  LiteLLM's two compromised PyPI releases of 2026.
- **Recommended, nothing built** (§5, "Waiting for the owner", the questions of
  2026-12-07): paragraphs that end where a sentence does; a frame; a switch for the
  capture exclusion and a shortcut to hide and show the window; the whole transcript
  in a part of the window that opens; no question box there; no Claude token in the
  app and no LiteLLM; the key's editing later; names in `LIVE_KEYWORDS`.
- **Stale since today:** the help of **Mark who speaks** on the page still says the
  labels have "not been tried on a real call yet" (`app.py`); to be changed with the
  first build that touches the page.
- **Where it stands:** not committed, the same 15 files since `ebc2e74`; nothing
  running.

### 2026-12-06 (part 7) — Mark in the small window off by default

Personal laptop, 18:58 to 19:11. The owner's message of 18:58, with a picture of the
switch **Mark button in the small window**: "this should be unticked by default".

- **His own choice was off already:** `live_window_mark`, read read-only before any
  change, was `off`, so his window and his page do not change; the change is the default, for
  when nothing is stored.
- **Built** (§3, "Mark is not on the Live tab"): Mark is in the small window only once
  `on` is stored (`chosen_settings`: `== WINDOW_ON` instead of `!= WINDOW_OFF`);
  `ChosenSettings.window_mark` defaults to false, and `live_window.has_mark` gives
  false when the choice cannot be read, as when nothing was chosen. The help of the
  switch and of **Show a small window** says so.
- **Checked:** in a scratch copy: 815 tests with ffmpeg on PATH and without it
  (19:03); seven bugs put back one at a time, six caught by the tests (the old
  default back, the comparison turned round, the dataclass's default, the window's
  fallback, the page's box ticked by default, the callback storing the opposite); the
  seventh, the window drawing Mark whatever was chosen, is Tk and not in the tests, so
  the window was built hidden on scratch data: Pause and Copy all with nothing stored
  and with `off`, Pause, Mark and Copy all with `on`. **Into his checkout at 19:10:00**
  with his page on 8501 open; loaded again: the switch unticked, the new help shown, no
  exception. Ruff clean; the three changed test files pass in the checkout (219).
- **Docs:** README (Pause, and marks), the public skill, `live-mode-spec.md` (log and
  the Live tab in §3), §3 / §4 / §5 here; the private skill.
- **Where it stands:** not committed, the same 15 files since `ebc2e74`.

### 2026-12-06 (part 6) — Everything in the box, no field for names, one line over Start

Personal laptop, 18:28 to 18:45. The owner's message of 18:28, with two pictures: of
the names' field, "hide it completely, I do not need it"; of the pause and the
microphone's box, "move this up into the settings"; of the three sentences over
Start, "too much, maybe one or two short sentences". At 18:28 too: "document
everything at the end".

- **Built** (§3, "The live settings are one box on the Live tab" and "The names for
  the model…"): the pause and the microphone's box are in the Settings box, which
  stands over a running session too, so the pause is changed there while one listens
  (the running view no longer draws it); the page has no field for names, and
  `chosen_settings().keywords` is `LIVE_KEYWORDS` only (a stored `live_keywords` is not
  read; `--keyword`'s help changed with it); the form over Start opens with "Writes
  down a call as it happens, from the speakers and the microphone.", and its line of
  what is set names the pause again. The Live tab, closed: the heading, the box's
  line, that sentence, the line of what is set, the cost, Start and Test the sound.
- **Checked:** in a scratch copy: 815 tests (the two page tests of the names became
  one that the page has none and sends none it once kept; the command line's test
  now shows a kept name is not read); eleven bugs put back one at a time, all
  caught (the pause out of the box, the pause beside the running session again, the
  microphone out of the box, Start sending the old field's names, the old names read
  again, the long introduction back, Start always with the microphone, the line over
  Start without the pause, the running line still saying "here", a pause changed in
  the box not asked of the running session, the keep-alive loop after the box). **The
  copy on port 8766** (18:38 to 18:39; scratch data, a made-up key, a pretend session
  without network): the closed tab as above; the box opened with the pause and the
  quiet minutes side by side and the microphone first among the switches; the pause
  raised to 2 in the box while the pretend session ran, and the state folder had
  `paragraph` = `2`, which is how a running session is asked; Stop, box still open,
  no exception. **Into his checkout at 18:39:23** with his page on 8501 open (his app
  had been started anew meanwhile: other process ids); loaded again: no exception, no
  field for names, the pause (1.5) and the microphone (on) in the box, his other
  values as they were. Ruff clean; 815 tests with ffmpeg on PATH (18:41) and without
  it (18:42).
- **Docs:** README (the Live tab, the command line's table, the `.env` keys),
  `.env.example`, the public skill, `live-mode-spec.md` (log, §3.5, the names in
  §3.4); the private skill and the workspace journal; `PLAYBOOK-WEB-APLIKACIJE.md`
  (a tab's settings in a box that opens: the expander's `key`, a key assigned after
  its widget is refused, and AppTest lists an expander with an icon under `status`).
- **Where it stands:** not committed, 15 files since `ebc2e74`; nothing running (the
  copy's server stopped, the pretend session ended, the temporary `launch.json` entry
  removed).

### 2026-12-06 (part 5) — The live settings in one box on the Live tab

Personal laptop, 18:02 to 18:25. The owner's "Da, kreni" (18:02) to the recommendation
of 17:53 (part 4, and §5 "A folding settings box on the Live tab").

- **Built** (§3, "The live settings are one box on the Live tab"): a closed
  **Settings** box first on the Live tab, idle and running, with the languages and
  the delay, the names and the quiet minutes, the labels, the small window and its
  Mark; the pause and the microphone stay beside Start. The Settings tab keeps the
  key, the AI title, Latin script and the working files; Latin script went to the
  right column, seen to leave the left one longer. The names' switch and
  `live_keywords_shown` are gone (not read any more), and so is the clause about it in
  `--keyword`'s help. The lines that said "open the Settings tab" now say "Settings
  above".
- **Built differently from the recommendation in one thing:** first on the tab, not
  under Start (the box is then in one place whether a session runs or not, and is
  drawn before anything that reruns the page). The loop that keeps the tab's widget
  keys alive moved above the box: a key assigned after its widget is refused.
- **Checked:** in a scratch copy: 816 tests (one new for the box, one gone with the
  switch, the command line's test of hidden names now tries `--no-keywords`); twelve
  bugs put back one at a time, all caught (the box open from the start, no box, the
  box after the start form, the keep-alive loop after the box, Start not taking the
  box's names, the settings on the Settings tab as well, the names' field left out,
  the two lines that still pointed at the Settings tab, the names not read, the old
  switch read again, the pause put into the box). **The copy on port 8766** (scratch
  data, a made-up key, a pretend session without network, 18:15 to 18:17): the box
  closed, opened, still open after a change of the quiet minutes, after the pretend
  session was noticed and ran under it, and after Stop; the copy's Settings tab with
  three settings and the working files. **Into his checkout at 18:18:21** with his
  page on 8501 open; loaded again: four tabs, no exception, the box closed, the Live
  tab holding every live setting, the Settings tab only the app's own, and his
  values as they were (`sr, en, mk`, `xhigh`, 10 minutes, the labels on, the window
  on, Mark on, the pause 1.5 s, no names; read from the fields' values only). Ruff
  clean; 816 tests with ffmpeg on PATH (18:20) and without it (18:21).
- **Process slip:** three small scripts with `\n` in Python strings went through a
  Bash heredoc (quoted, so they arrived whole, and each asserted its replacements
  before writing); the rule is Write, then run.
- **Docs:** README (the Live tab and its box, the Settings tab, the command line's
  table), `.env.example`, the public skill, `live-mode-spec.md` (log, §3.5, §5); the
  private skill and the workspace journal.
- **Where it stands:** not committed, 15 files since `ebc2e74`; nothing running (the
  copy's server stopped, the pretend session ended, the temporary `launch.json` entry
  removed).

### 2026-12-06 (part 4) — The names' field hidden until asked for, Mark in the window can be switched off

Personal laptop, 17:37 to 17:53. The owner's message of 17:37, with a picture of the
small window, quoted the noon reply's line about the names and said: make it off by
default; give me an option in Settings to switch this off too; and, the field being
off, what else should go on the Live tab, or should there be a folding "Settings" box
on it, and such boxes on every tab with that tab's settings?

- **Read as:** "this" is Mark in the small window, the one thing in it the noon reply
  had left open ("Mark stays in the small window"); the window itself already has its
  switch. Said so in the reply.
- **Built** (§3, "The names for the model are kept…" and "Mark is not on the Live
  tab"): a `live_keywords_shown` never stored means hidden, unless `LIVE_KEYWORDS`
  names some; **Mark button in the small window** on Settings (`live_window_mark`, on
  until switched off), read by the window when it opens. His stored choices, read
  read-only at 17:39: the names' switch `off` already, nothing stored for Mark; so
  nothing changed for him but the new switch.
- **Checked:** in a scratch copy (no `.env`, no data): 816 tests (three new, seven
  changed: those that typed into the names' field switch it on first); ten bugs put
  back one at a time, all caught; the window built with Tk but never shown (a
  scratch history, `deiconify` replaced): `Pause, Mark, Copy all` and `Pause, Copy
  all`, the same size both times. Copied into the checkout at 17:46:57 with his page
  on 8501 open in the Browser pane; loaded again, it drew four tabs, no exception,
  the new switch on and the names' switch off (read through the page's structure
  only). Ruff clean; 816 tests with ffmpeg on PATH (17:48) and without it (17:50).
- **Docs:** README (the Live tab, Settings, Mark), `.env.example`, the public skill,
  `live-mode-spec.md` (log, §3.5); the private skill and the workspace journal pushed
  (`work-workspace` f7fa934).
- **His question about a "Settings" box on the tabs** was answered with a
  recommendation, nothing built (§5, "A folding settings box on the Live tab").
- **Where it stands:** still not committed, now 15 files since `ebc2e74`; nothing
  running; no scratch page.

### 2026-12-06 (part 3) — How loud each side is, the pause changed while it listens, the names kept, a test that moves

Personal laptop, 11:10 to 12:30 (and 17:32, the records checked before his next
compact: last bullet). After the commit of 10:55 and his compact, the
owner dictated a question through the live transcript itself (its first use for
dictating; every sentence came out as a paragraph of its own, in Cyrillic) and sent
it with a picture of the names' field and five more questions (11:10): what the
field is for ("it looks of little use"), whether Mark is really useful, whether the
settings could be in two places (the sidebar back beside the tab, the ones that
matter on the Live tab itself), whether they could be changed while a session runs,
whether the sound test could tick its seconds on the button and show something that
moves, or is needed at all, and what ffmpeg is for in the live transcript.

- **Answered with recommendations first** (opinion questions; nothing built in that
  turn; recorded in §5 as "Questions of 2026-12-06, 11:10"). ffmpeg: nothing, for the
  speakers and the microphone; only `live --from-file` uses it.
- **Built on his "da, kreni" of 11:44**, in the order offered (the pause to the Live
  tab and changeable while a session runs, the names kept, then the levels), **and
  one thing he added while it was being built** (with the first look at the code, by
  11:45): "for these names, make it an option that can be switched off so that it is
  not seen". §3 Live transcript, the six entries from "What is set for one session
  stands on the Live tab" on, say what and why: the pause that ends a paragraph on
  the Live tab (start form and beside the running session), asked of a running
  session through a `paragraph` file, `live --change-paragraph-pause`; the names
  kept as a preference and read by the command line, **Offer names and terms on the
  Live tab** in Settings; `levels` in a session's status, two bars on the tab and in
  the small window; **Test the sound** started and not waited for, with the bars
  moving and the seconds counted down; Mark off the tab (the small window and the
  command line keep it).
- **Mark's button left the tab on my reading of his word.** He had asked whether to
  throw Mark out; the answer recommended taking it off the tab and keeping it in the
  window, and its closing question named the other three things only. "Da, kreni"
  was read as a yes to the recommendations as a whole. One line of `app.py` and a
  line of the tests bring it back if he meant otherwise.
- **Not changed for him:** his saved pause (1.5 s, which he had set himself; for
  dictating 2 to 3 is the suggestion), the Latin switch (off), his languages and
  delay. The names' field is shown (the new switch is on unless he switches it off)
  and empty: nothing was typed into it for him.
- **How it was built:** in a copy of the working tree in the scratchpad (his page
  runs from this checkout), made at 11:48; copied into the checkout at 12:27:25
  with a page on 8501 open in the Browser pane, as the entry before this one asks
  (no session was running in his app: its last one had stopped). Loaded again, his
  page drew the four tabs with no error, the names' field under its new name and
  empty, his pause of 1.5 s in its field on the Live tab, the new switch on, and no
  Mark. **Test the sound** pressed on it (12:27 to 12:28; it listens to this
  computer's devices and sends nothing): the line about opening the devices for
  about three seconds, then the two bars and "5 s" down to "1 s", then its answer
  in two lines. Nothing else was pressed there, and none of his text was read.
- **Tried, without a request to OpenAI and without his data** (a pretend connection,
  a synthetic recording played silently, this laptop's own devices listened to and
  nothing kept, scratch folders; tools and photographs in the review folder outside
  this repo, `levels-pause-names/`). **By commands** (12:05 to 12:06):
  `live --check` wrote 26 different looks into `check.json` in its five seconds
  (`left` from 4.9 down to 0.0, the microphone between −90 and −57 dBFS, the
  speakers at no signal) and then its answer, the same object as on standard
  output; a session played from the recording named `{"recording": −14.7}` and its
  like once a second; `--change-paragraph-pause 3` answered `changed` with the
  status already at 3.0, 9 was refused, and given with `--pause` it was refused as
  two things at once; paused, the status said `levels: null`; `--stop --wait`
  answered with `paragraph_pause: 3.0`; no file of the change was left behind, and
  with nothing running the answer was `not_running`. A session on the real devices
  named `{"speakers": null, "microphone": −90.3 … −68.0}`, and without the
  microphone `{"speakers": null}`. The names: `.env` alone, then what was kept,
  then none while hidden, then none once emptied. **On the page of the copy** (port
  8766, 12:07 to 12:10): the start form with the names and the pause side by side;
  **Test the sound** drew the line for two seconds, then the two bars and "5 s" down
  to "1 s", with Start and Test locked, and then the answer (the same bar nodes
  across 30 looks, the microphone's bar at 14 % once); a running pretend session
  showed Stop and Pause, one bar "Recording" between 60 % and 95 %, green, and the
  field for the pause; 2.5 typed into it while the tab was redrawing itself every
  second, and within three seconds the session's own line said "a paragraph ends
  after 2.5 s of quiet" (its answer at the end named 2.5 as well); a session on the
  real devices showed "Speakers" empty and "Microphone" a little, grey; the switch
  on Settings took the names' field off the Live tab and left the pause in its
  place. Seeing the two silent seconds, the line under the bars was changed to say
  that the devices are being opened and to ask for speech only after them. **The
  small window** (12:09, on his screen for ten seconds, nothing pressed): 400×157,
  "Them" empty and "Me" at about a third, green or grey by the moment.
- **Process slips.** A script with `\n` in it went through a Bash heredoc again
  (between 11:48 and 12:00, two strings of a test); its own check stopped it before
  it wrote anything, and the change went through Edit. A wrong first reading of two page
  tests (they looked for the start form while the tests' session was still
  "running") cost one run.
- **Tests:** 813 (were 784); ruff clean; with ffmpeg on PATH (12:25) and without it
  (12:26), no failure. **Sixty-four bugs put back one at a time** in a second copy
  (`mutate_levels_pause_names.py` in the review folder): 61 caught at the first run
  (12:21), and the three it let through were dealt with before the copy, all 64
  caught at 12:24: a piece of sound whose loudest moment is not its first had no
  test (added); that the bars are kept and only moved was not asserted at all (it
  is a browser's behaviour; the test now holds the script to the line that does
  it, and the gliding itself was seen in the browser); and the third was a line of
  the page that did nothing (the answer of the test before was cleared at the next
  click, though it is not drawn while a test listens anyway): the line is gone, and
  a test now says that the old answer is not shown meanwhile.
- **Not done:** nothing was tried with a real call, a real key or real speech into
  the bars (the room was quiet and nothing was played); **Test the sound** stays a
  button; names, languages and delay cannot be changed mid-session; the README's
  pictures (older still). §5 "Rough edges of what was built at noon of 2026-12-06".
- **What this pass showed** (the conclusions, for the next one):
  - Dictating through the live transcript works, and the pause that ends a
    paragraph is what decides how it reads: at his 1.5 s every sentence was a
    paragraph of its own. That is why the pause, of all the live settings, went to
    the tab and can be changed while a session listens; the rest are set once.
  - The bars answer "does it hear both sides?" during the session itself; the sound
    test could only answer it before one. The test is now a check before a call,
    not the only proof, which is why it could stay a plain button.
  - One setting, one place: two widgets for one value are kept in step by hand,
    and Streamlit drops the value of a widget that a run does not draw.
  - On a Streamlit page, something that moves while a job runs takes a component of
    the page's own (it keeps its nodes, so a bar glides) and a fragment that redraws
    itself only while the job runs; a button cannot change its own label while its
    click is handled, so the seconds stand beside it. Written for any app in
    `PLAYBOOK-WEB-APLIKACIJE.md`.
  - Built in a copy, tried on a pretend connection, bugs put back one at a time,
    copied with his page open: the whole pass cost no request to OpenAI, his page
    never broke, and the bugs put back found three gaps that 813 passing tests had
    left.
  - Only a real call can say whether the names help, how the bars look with
    speech on both sides, and whether Mark is pressed at all.
- **Where it stands:** not committed (the owner says when): 15 files changed, none
  new, since `ebc2e74`, which is `main`, one commit ahead of `origin/main` (not
  pushed). His page on 8501 runs it since 12:27. Nothing was left running; the
  temporary `launch.json` entry is removed. The reply of 12:30 said all of this,
  Mark's removal included, and asked whether to commit; his next message (17:32)
  did not take that up and asked for everything to be documented before his
  compact: these records were checked against the session's own record then, and
  only the conclusions above and this line were missing. Still not committed.
- **Outside this repo:** the private skill (`C:\Work\claude\skills\video-to-text\`)
  with the new command, the levels as the answer to "does it hear me", the names
  kept and hidden, Mark in the window only; `PLAYBOOK-WEB-APLIKACIJE.md` with how a
  Streamlit page shows something that moves while a job runs; the workspace journal
  (`claude\PROJECT.md` §6).

### 2026-12-06 (part 2) — Settings on a tab, the pause that ends a paragraph, Pause and Mark, a sound check that reads right

Personal laptop, 09:38 to 10:40. The owner's message of 09:38 (after his compact):
two pictures and "kreni ovo da ispravljaš i radiš … uradi i sve ostalo" (start
fixing and building this … and do all the rest), with the nine recommendations of
the morning pasted back as what "the rest" is.

- **What the two pictures said.** (1) **Test the sound**: he spoke while it listened,
  nothing was playing, and the answer was one yellow box that began "Nothing was
  heard from the speakers" and ended, after three sentences, "The microphone hears
  you": "it seems to me this does not work". The test had worked; its answer read
  wrong. (2) History: Download and Delete one under the other; he wants them side by
  side.
- **Built** (§3 Live transcript, the entries from "Settings is a tab of its own" on;
  §3 UI / flow, the first entry): the sound check answers device by device, what was
  heard first, each line in its own colour; Delete in the row with the downloads;
  **the pause that ends a paragraph** as a setting (0.5 to 5 s; Settings,
  `LIVE_PARAGRAPH_PAUSE`, `live --paragraph-pause`); **Pause / Resume** and **Mark**
  (the Live tab, the small window, `live --pause` / `--resume` / `--mark [TEXT]`),
  with their lines in the transcript; the small window's **Copy all**; **Settings as
  the fourth tab**, no sidebar, everything in the open; **Serbian in Latin script**
  as a switch there (before `SERBIAN_LATIN`); the same icon on the browser's tab as
  on the shortcut; the last session folded into one closed line when the page is
  opened anew; the line that says what a running session started with; `rename` for
  a live transcript's entry, and in both skills that Claude names a session by its
  file's name when the AI title is off. Of the nine, 2 (the quiet minutes) needed
  nothing; of 6, the unfolded window with preset questions was recommended for later
  and is not built.
- **Not changed for him:** the pause is still 1 s in his Settings (which value suits
  his speech is his to try, 1.5 or 2), and the Latin switch is off (his meetings are
  also in Macedonian, which it would rewrite).
- **How it was built:** in a copy of the working tree in the scratchpad (his page
  runs from this checkout), with the tests' own folders; copied into the checkout at
  10:22:58.
- **His page was broken for two minutes by that copy, and why.** Opened at 10:23, the
  page on 8501 showed `ImportError: cannot import name 'APP_ICON_PATH' from 'config'`.
  The server (his, started 09:34) runs `app.py` from the disk at every run but keeps
  the modules it has imported; Streamlit drops changed modules through the file
  watcher **of a browser session that is connected at the moment of the change**. No
  page was open on 8501 when the files were copied, so nothing dropped the old
  `config`, and a page opened afterwards ran the new `app.py` against it. With the
  Browser pane's own page connected, one more change to a watched file (a comment
  line added to `config.py` at 10:24:58 and taken out again at 10:25:15; the file is
  byte for byte what was copied) made the watcher drop them all; the page then drew
  the four tabs with no error, his settings as they were (`sr, en, mk`, pause 1,
  quiet 10, delay `xhigh`, Latin off), and his last session of 08:47 as a closed
  line. **The earlier copies of this session met the same thing unseen**, because
  they changed values and added functions the page did not call at once. From now
  on: a page on 8501 is open in the Browser pane before code is copied in, and the
  page is loaded again afterwards to see that it draws (§5 "Rough edges", and the
  memory note about his running app).
- **Tried, without a request to OpenAI and without his data** (a pretend connection,
  a synthetic recording played silently, scratch folders; tools and photographs in
  the review folder outside this repo, `pause-mark-settings/`): **by commands**
  (10:11): a session started apart with `--paragraph-pause 2`, `--mark "the price
  agreed"`, `--pause` (`paused`, and 13.0 s sent before and after six seconds of
  pause), `--resume`, `--stop --wait`; the transcript had the paragraph, `📌 (0:10)
  Marked: the price agreed`, `⏸️ (0:13) Paused…`, `▶️ (0:23) Listening again.` and
  the next paragraph, in that order; `rename` then gave the History entry the moved
  file's name and the last session's status followed it; a `.txt` entry to a
  recording's name was refused. **The small window** (10:12 to 10:17, three runs, on
  his screen for half a minute each, its own buttons pressed from the program):
  Mark ("Marked" for two seconds), Pause (amber, "Paused · 0:12", "Nothing is heard
  until Resume."), Resume, Stop; after the end Pause and Mark cannot be pressed and
  Copy all can. **Copy all:** pressed before the first paragraph it said "Nothing
  yet"; pressed after it, it said "Copied", and **the clipboard was empty once the
  window had closed**: Tk's clipboard goes with its process. Rewritten to put the
  text on Windows' clipboard itself (`to_clipboard`); at 10:36, pressed again after
  the first paragraph, the clipboard held the transcript's first 128 characters
  after the window had closed. (A run in between was skipped: the owner's clipboard
  held something that was not text, and the trial does not replace what it cannot
  put back.) **The page of the copy**
  (port 8766, 10:17 to 10:19): four tabs, no sidebar, the Settings tab with all its
  boxes, the start form's line ("a paragraph ends after 1 s of quiet"), a running
  pretend session with Stop, Pause and Mark in one row and the line of what it
  started with; Pause on the page (the session's status said `paused` at once),
  Mark, Resume, Stop; the last session open after Stop, and one closed line on a
  page opened anew; Test the sound on this computer's devices in a silent room (a
  blue line for the speakers, a yellow one for the microphone, the levels under
  them); no error in the console.
- **Process slips.** A script with `\n` in it went through a Bash heredoc once more
  (about 09:55, the three lines of `transcribe.py`), against the rule; what it wrote
  was compared with the checkout (three hunks, as meant) and everything after it went
  through Edit and Write. The window trials that pressed Copy all put the owner's
  clipboard text back as plain text (three times). This entry's end time was first
  written ahead of the clock (10:50) and then set to what the clock said.
- **Tests:** 784 (were 744); ruff clean; with ffmpeg on PATH (10:35) and without it
  (10:36), no failure, the names kept this time. **Forty-seven bugs put back one at a
  time** in a second copy (`mutate_pause_mark.py` in the review folder): 47 of 47
  caught at 10:33, after three tests were sharpened before the run for bugs it would
  have let through (a turn that goes on across a pause instead of ending at it; a
  mark that slips to the end when the turn before it never gets its text; a session
  started from the page that ends before the page has drawn it running).
- **Not done:** the README's three screenshots and `demo.gif` still show the sidebar
  (README says so; the tool needs a change first, §5 "Rough edges of what was built
  later on 2026-12-06"); the unfolded window with preset questions; nothing was
  tried with a real call, a real request or real Serbian speech (§5 "The first real
  use" has what to look at).
- **Where it stood at 10:40:** not committed: 24 files changed and 3 new since
  `f432a57`, which was still `main` and `origin/main`; this morning's two passes and
  the one of the night before were in the same working tree. His page on 8501 runs
  it since 10:25. Nothing was left running; the temporary `launch.json` entry is
  removed.
- **Committed on the owner's word of 10:55** ("dokumentuj, ako još nešto treba, uradi
  commit": document what is still needed, commit). **One commit for the three
  passes** since `f432a57` (the night of 2026-12-05: quiet stop, started apart, the
  small window, the sound check; 2026-12-06 morning: no languages by default, the
  title at the end, History last; later that morning: this entry), because they
  changed the same files and cannot be told apart by file. With it the research note
  of 2026-12-05 (`docs/live-features-research-2026-12-05.md`), which the earlier
  entries point at. **Not pushed:** he said commit; the push waits for his word (the
  run without ffmpeg that a push needs passed at 10:36, and no code changed after
  it). Still open after the commit: the push; the README's screenshots (§5 "Rough
  edges of what was built later on 2026-12-06"); the next real call (§5 "The first
  real use").
- **Outside this repo:** the private skill (`C:\Work\claude\skills\video-to-text\`)
  with the same commands and the rule that Claude names a live session's file when
  the AI title is off; the review folder's tools (`pause-mark-settings/`,
  `mutate_pause_mark.py`) and its README; this session's memory note on the running
  app.

*Personal laptop, 08:54 (the owner: "da uradi sve predloge", do all the proposals, with
six questions and the text of a live session he had just spoken into) to 09:28; at
09:24 he asked for whatever still needs writing down before a compaction, and this
entry is that. Nothing is committed in this repo: the working tree holds this and the night before
(17 files changed, 3 new); the owner says when.*

- **Built, the four of the five recommendations that had something to build** (reasons:
  §3 Live transcript, the last four entries; the fifth, filtering noise, was "not now"):
  - **The languages.** `DEFAULT_LIVE_LANGUAGES` is empty: the app itself names no
    language. His `sr, en, mk` were written into his own Settings (the `preferences`
    table of the real database) at 08:59, after a verified copy (`Connection.backup()`,
    integrity ok, 308 rows before and after;
    `data/transcriptions.db-backup-2026-12-06-085903-before-live-languages`). **Found
    there:** `live_languages` stored empty and `live_delay` `xhigh`, both changed by
    him that morning during his test; the empty value was replaced on his word, the
    delay was left as he set it.
  - **The title at Stop.** `cli._live_title` after the History row; `live --title` /
    `--no-title`; `titles.title_saved` shared with the button in History; `title` and
    `notices` in the answer; `live --wait` waits for the answer up to three minutes,
    and only while the session's process is there (`live.process_alive`).
  - **The sidebar.** The key is one caption line; **Title model** is drawn only with
    titles on.
  - **The tabs.** Transcribe, Live, History.
- **How it was built:** in a copy of the tracked and the new files in the session's
  scratch folder, with the tests there, then the ten changed files copied into the
  checkout at 09:11 (config, titles, live, cli, app, then five test files), because the
  owner's page runs from the checkout and reloads on every save.
- **Tried, without any request to OpenAI:** a session started apart from a synthetic
  recording with the tests' pretend socket and a made-up title that takes 5 s
  (09:09:43): `started`, and `live --wait` returned at 09:10:03 with `done`, row 1 and
  the title, and History's newest row carried it; a second session whose process was
  killed (09:10:15): the wait returned at 09:10:17 with `failed`, "ended without saying
  how". The page of the copy on port 8766: the tabs in the new order, the key line, no
  title model with titles off and the box with its cost line after "Add to the end of
  the file name", "Languages: any" on the Live tab, no error in the console. The
  owner's own page on 8501 after the copy, read through the page's structure only (no
  text of his History): no exception, the three tabs in the new order, the key line,
  `sr, en, mk` in the languages field of a newly opened page.
- **Tests:** 744 (were 732); ruff clean; with ffmpeg and without it on PATH (743 each
  at 09:13, before the last test was added; 744 without ffmpeg at 09:24 and 744 with
  it at 09:25). **One failure that was not explained:** the run with ffmpeg that
  started about 09:23, while documents were being edited and other commands ran, ended
  "1 failed, 743 passed"; the run printed only its last line, so the test's name was
  not kept. It did not come back: the run without ffmpeg right after it, a full run at
  09:25, and four more (two suites at once, twice, to load the machine) at 09:28 all
  passed 744. No test reads a document. Taken for a test that depends on timing; from
  now on a background run keeps the names (`-rf`). **Fifteen
  bugs put back one at a time** in the copy (`mutate_stop_title.py` in the review
  folder): 14 caught at first, and the one that was not (a title that fails in History
  would have wiped the name of the result still open on Transcribe, a regression of
  this pass's own refactoring) got its test; 15 of 15 at 09:17.
- **Six questions, a recommendation each, nothing built** (§5 "Waiting for the owner",
  the first item, with where each would go): a Settings tab (yes, as its own step);
  the quiet minutes in Settings (they are there); Claude naming a session it ran, even
  with the AI title off (yes, by a name at the end of the file's name; `rename` must
  learn a live transcript first); a pause button (yes); the last session still on the
  Live tab after a restart (meant, but to be folded away after the first visit); the
  small window (what it is, that it can be switched off and is left out of screen
  sharing, which controls would be worth adding). **And three from the text he pasted
  and a message sent at 09:01:** a running session does not take a change of the
  languages or the delay (say so on the tab); what ends a paragraph should be a
  setting (his 1:41 came out as 13 paragraphs); the browser tab's icon and the
  shortcut's should be the same one.
- **Not done:** the README's three screenshots and `demo.gif` still show the old tab
  order and sidebar; they are retaken after the Settings tab is decided, so that the
  images change once. No real call and no real title request was made.
- **A slip of the process, for the fourth time:** the script that changed the tests'
  expectations was written through a Bash heredoc although it carried `\n` escapes,
  against the standing rule (scripts with the Write tool, edits with Edit). Its own
  counts of replacements held, the changed lines were read back and the three files
  compared with the checkout's (8, 23 and 2 lines changed, nothing else); every later
  change went through Edit or Write.
- **Outside this repo:** the private skill (the app's own default is any language and
  his three are in his Settings; `--title`; the answer's `title`), a note in the
  Windows scripts playbook on asking whether a process still runs, and the workspace's
  journal: committed and pushed there at 09:23 (`bdfc3ee`). The review folder
  (`title_trial.sh`, the shim's made-up title, `mutate_stop_title.py`, rows in its
  README) and the prompts file (prompts 1 to 3 of the day).
- **Where it stands at 09:28.** The code of this morning and of the night before is in
  the working tree, not committed (17 files changed, 3 new; `main` equals
  `origin/main`, `f432a57`); the owner's page on 8501 already runs it. No session, no
  window and no trial process is running; the temporary entry in the workspace's
  `launch.json` is removed. **Open, all his:** the word to commit and push; his
  answers to the nine recommendations (§5 "Waiting for the owner", the first item:
  they are put to him in the answer to this message as one question, about the pause
  that ends a paragraph, the pause button and the Settings tab); the next real call
  (§5 "The first real use"). **For him to know:** his Settings now hold `sr, en, mk`
  (a page left open from before 08:59 shows the field empty until it is loaded
  again) and the delay `xhigh`, which he set during his test; his AI title is off, so
  a live session gets no title until he switches it on.

### 2026-12-05 (part 6) — A session that can be left alone: quiet stop, started apart, a window with Stop, a test of the sound

*Personal laptop, 22:10 (the owner: "start with A1 to A4") to 22:53 and, on his word to write down what is needed before a compaction, 23:01 to 23:03. Nothing here is committed.*

- **Built, the four candidates the owner chose** (reasons and what was measured: §3 Live
  transcript, the last five entries):
  - **A1:** a session ends by itself after ten minutes without speech (Settings,
    `LIVE_QUIET_STOP_MINUTES`, `--stop-after-quiet`; 0 for never). Counted from the
    last speech that became text or never got one; a noise answered with no words does
    not count; an outage's minutes are not quiet.
  - **A2:** `live --detach` (the session as a process of its own, as from the page),
    `live --wait` (returns when it is over, with its result) and `live --stop --wait`.
  - **A3:** `live_window.py`, the small window on top: dot, time, newest words, Stop;
    left out of screen capture, never taking the keyboard, staying after an end nobody
    asked for. No Windows toast (§3 says why).
  - **A4:** `live --check` and **Test the sound** on the Live tab.
  - With them: the status's `pid`, `quiet_seconds`, `quiet_stop_minutes`;
    `live.chosen_settings()` returns a dataclass; the sidebar's Live section keeps the
    languages in the open and the rest under **More live settings**; README, the
    public skill, `.env.example`.
- **How it was built:** in a copy of the tracked files in the session's scratch folder
  (no `.env`, scratch `DATA_DIR` / `TEMP_DIR` / `UPLOAD_DIR`), because the owner's page
  runs from this checkout; the code was copied here at 22:45:29, `config.py` first and
  `app.py` last, after both full runs of the tests had passed in the copy. The copy:
  `git ls-files -z | xargs -0 cp --parents -t <scratch>/video-to-text` from this folder;
  the tests there with this checkout's own interpreter (`<this folder>/.venv/Scripts/
  python.exe -m pytest -p no:cacheprovider`); documents were edited here directly.
- **Tried on this laptop, without a request to OpenAI and without cost** (the capture is
  the real one; the socket is the tests' pretend one, put in by a scratch `cli.py`):
  - 22:33 `live --check`: both devices named, both "not heard" in a quiet room;
  - 22:34 the window with a pretend session that walks through its states: listening,
    words, the connection away, the warning before the quiet stop, "ended by itself"
    (it stayed); photographed, and looked at;
  - 22:36 `live --detach --stop-after-quiet 0.5`: `started` in six seconds; `live
    --status` from another command saw it running after the first command and its
    tool call had ended; `live --wait` returned at 22:36:46 with `stopped`, 31.3 s,
    "nothing was heard in 0.5 minutes" and the wrong-device hint;
  - 22:37 the window hidden from capture: 0 % of its colour in 19 grabs, against 84 to
    89 % when it is left in;
  - 22:38 Stop pressed from the program: "Stopping…", the session ended, the window
    summed up and left after eight seconds; `live --check` while a session ran;
    `live --stop --wait` in one command;
  - 22:39 the page in the copy (port 8766, scratch folders): the sidebar with the
    expander, the Live tab, **Test the sound** with its answer on the tab;
  - 22:40 **found by trying:** the window took the keyboard when it appeared; fixed
    (given back, `WS_EX_NOACTIVATE`) and tried again: the window in front unchanged.
- **Found by the tests:** eleven page tests (History's entries, the queue) counted every
  expander on the page, and the sidebar now has one; they count the main area's.
- **Tests:** 732 pass (677 at the last commit), with ffmpeg on PATH and without, in the
  copy and here; `ruff check` and `ruff format --check` clean. New:
  `tests/test_live_window.py` (15), and 40 in the live, command-line and Live-tab files. A fixture in `conftest.py` keeps
  the window's process from being started by any test but the window's own.
- **Not tried, and said so in §3 and §5:** a real call; Claude's desktop app closed
  while a session runs; a click with a real mouse on the window's Stop; a second
  monitor; Teams' own screen sharing; no mutation run was made over the new code.
- **The owner's five other questions of the same message** (his languages only locally,
  filtering noise, a title for the meeting at Stop, a less crowded Settings, the order
  of the tabs) were questions: answered with a recommendation each, written down in §5
  "Waiting for the owner", nothing built beyond the Live section's expander.
- **Read from the real History, read-only, as counts** (22:40): two live rows, the
  first real session (4.6 minutes, 4.0 sent, 29 paragraphs, $0.068) and one of 21:18
  (0.8 minutes, 0.3 sent, 2 paragraphs); stored live settings: `live_delay` `medium`
  only. **So his three languages come from the app's default, not from his own
  Settings** (it decides how question 1 has to be done).
- **Process, said plainly:** one edit script of this pass was written through a shell
  heredoc, against the workspace's rule (text with a backslash); it held `\n` only, its
  own counts of what it replaced passed and the result was read back. Every later edit
  went through the editor.
- **Where it stands at 22:52, for whoever picks this up:** the code is in this working
  tree, uncommitted, on `main` = `origin/main` = `f432a57`: fifteen files changed and
  three new (`live_window.py`, `tests/test_live_window.py`, the research document of
  part 5). The owner's page on port 8501 has taken it (the new button and the expander
  are on it, no error). No session, no window and no trial page is left running. The
  trial's tools and four photographs of the window are in the workspace folder,
  `research_notes/Live review 2026-12-05/window-and-detach/` (its README says how each
  is run). The private skill and the playbook note about a small window were committed
  and pushed in the workspace repo at 22:51. **Open: (1) the owner's word to commit and
  push; (2) his answers to the five questions in §5 "Waiting for the owner"; (3) the
  next real call, with the list in §5 "The first real use".**
- **The answer given at 22:53**, so that it need not be rebuilt from memory: what each
  of A1 to A4 does and where it is set; that no Windows toast was made and why; what
  was tried (the tests, the session started apart on the real devices with a pretend
  connection, the window missing from a screen grab, the keyboard) and what was not (a
  real call, Teams' sharing, a real mouse click on Stop, Claude's app closed); the five
  recommendations as they stand in §5; and one closing question, whether to do what is
  recommended there. Sent with a photograph of the window. **He did not answer it:**
  his next message, at 23:01, was "document everything that is needed, then we
  compact".
- **Written down on that word, 23:01 to 23:03:** §5 "Waiting for the owner" got where
  each of the recommended changes would go in the code (one trap found on the way: a
  title asked for at Stop may take 60 s, and `live --wait` waits 20 s for the session's
  answer); §5 P5 got the rough edges of this build; the prompts file has his prompts
  (13) and (14). Nothing else changed after 22:52: the code is as the last full run of
  the tests left it (22:48, 732 passed, with ffmpeg and without).

### 2026-12-05 (part 5) — Research: which functions are worth taking; three questions answered

*Personal laptop, 20:43 to 21:07 and, on the owner's word to write everything down, 21:16 to 21:21. No code was changed; nothing here is committed.*

- **The history of this repository was rewritten at 20:42, three minutes after part 4's
  push, by another session of the owner's** (his tool `C:\Work\tools\ai-potpis-git.py`,
  run over all his repositories that evening: it takes AI signature lines out of commit
  messages; here two `Co-Authored-By` lines of 2026-11-04). The 27 newest commits have
  new hashes; trees, authors, dates and messages are the same, `main` and `origin/main`
  are both `f432a57`, and the working tree was not touched. Found from the reflog and
  from that session's record, not from memory. **The hashes this file names were
  replaced with the new ones** (13 mentions of 10 hashes, paired by position in the old
  and the new log, each new one checked to be an ancestor of `HEAD`); so part 4 now
  reads `18ff927`, `649b191`, `427e1c8` where it was written with `0d15f3e`, `3950b3c`,
  `4b3e44b`, and the commit it calls the fourth is `f432a57` (was `1372dc6`).
- **The owner's message (20:43), in his words:** if naming the languages saves no money,
  what is it for, "then let it always find out by itself"; what happens with the part
  where there is no sound, and is the time right when sound comes back after ten
  minutes; can all of this be driven through Claude without opening the app, with some
  sign that it runs and a stop at the end, by his word, by Claude, or by itself after
  two or three minutes in which nobody speaks; and research: which other functions of
  Cluely (dictated as "Claude"; both were looked at) and of well-known open tools would
  be worth implementing, and anything the session would propose itself.
- **Answered, with what each answer rests on**
  (`docs/live-features-research-2026-12-05.md` §1). *Languages:* not money, accuracy;
  his own first session, with no language named, gave 5 of 29 paragraphs outside Latin
  in a call held in English; a real call with the languages named has not been seen
  yet; OpenAI's documentation promises an improvement only for one named language and
  is silent about the list. *Silence:* not sent, not paid for, and the clock goes on;
  tried at 20:50 through a whole session with a fake connection, ten minutes of nothing
  between two stretches: `(0:00)` and `(10:06)`, 6.4 of 610 seconds sent; and at 20:58
  on this laptop's own devices for five minutes, nothing sent or kept: the session's
  clock 0.00 s behind the wall clock at every half minute (`clock_stats.py` and
  `test_gap.py`, in the workspace's `research_notes/Live review 2026-12-05/`).
  *Through Claude:* start, questions, stop and the same settings work today through the
  skill; what does not exist is a stop by itself (only four hours), a sign that it
  runs, and Claude following along unasked.
- **Research** (the same document, §2 to §4). Four researchers on Cluely's functions,
  the open assistants, the notetakers, and stopping, detection, indicators and
  languages; one on Claude Code's documentation; Reddit through ChatGPT (22 threads);
  Claude Meetings read on Anthropic's pages; a sixth reader checked fifteen claims
  against their pages (twelve stood, three corrected, the corrections are what the
  document says). Their notes are in the workspace's `research_notes/Funkcije live
  asistenata za preuzimanje/`. **Tried here at 20:59 and against a researcher's
  advice:** the registry key that would say "Teams let go of the microphone" is not
  kept up to date on this Windows build (no entry in use while the app's own capture
  ran; the newest entry of any app was of 23 September), so stopping at the end of the
  call needs another signal and a trial.
- **Recommended, not started** (§5 P5 has the list): first a session that can be left
  to Claude (stop after ten quiet minutes, the session as its own process with a
  command that waits for its end, a sign that it runs, a sound check before the call),
  then preset questions and marks, then keeping the session's sound and the outcome in
  one step. Recommended against: answers that fire by themselves, a search index, an
  MCP server for now.
- **Changed outside this repository:** the owner's private skill (the live section said
  to pass `--language sr --language en`, which since part 4 would override his Settings,
  and that speakers are not marked); the workspace's review folder (two check scripts
  and their rows); one note in the playbook about several sessions on one repository
  (hashes in documents after a rewrite).
- **The answer given at 21:07** was the four answers above, the table of candidates,
  and one question: start with A1 to A4 (stop after quiet minutes, the session as its
  own process with a command that waits for its end, a sign that it runs, a sound
  check)? **Not answered.** At 21:15 the owner asked instead for everything to be
  written down before the conversation is compacted: "all findings, all proposals, the
  next to-do, all your conclusions, everything you researched".
- **Written down on that word, 21:16 to 21:21.** In the research document: §6, notes
  for building each candidate (what the code already has, where the change goes, the
  traps found while reading it); §7, the researchers' advice that was not followed,
  with the reason for each; §8, smaller ideas (an order by voice, the time of day in
  the file, a hook that stops a session Claude started, a notification on the phone).
  In this file: the two limits of "it outlives the app" and what naming the languages
  rests on (§3 Live transcript), the free checks the research adds to the first real
  use and the order of the candidates (§5). In the spec: what OpenAI's documentation
  says about `languages` (§2). In the workspace: an index of the researchers' notes
  (`research_notes/Funkcije live asistenata za preuzimanje/README.md`: who made which
  file, which claims were corrected, what was not reached, what it took: seven agents,
  about a million of their tokens). Two things were looked up for §6 at 21:17: `tkinter`
  imports in the app's Python (Tk 8.6), and git ignores `data/live/`.
- **The conclusions, in one place.** (1) The transcript itself is as good as what the
  products sell; what they add beyond it falls into help during the call, which their
  own users find late and wrong when it fires by itself, and work after the call, which
  is what users keep. (2) This app's own advantage is that the assistant answering is
  Claude Code with the client's project open; the candidates build on that instead of
  copying an overlay. (3) What the owner asked for (leave it to Claude) needs four
  small things first, A1 to A4, because today a session neither ends by itself nor
  shows that it runs. (4) Ten quiet minutes, not two or three: silence costs nothing
  here and an early stop costs the meeting. (5) Naming the languages is for accuracy,
  and the only evidence is his own first session; it wants a real call with the list.
  (6) The time after a silence is right: tested, and measured on the real devices.
  (7) The better stop signal, the end of the call, cannot be read the cheap way on this
  laptop; it needs a trial in a real Teams call.
- **Where it stands at 21:21, for whoever picks this up.** No code was changed in this
  part, so no tests were run; ruff and the tests stood at part 4's 677. Changed in the
  working tree and **not committed** (the owner says when): this file,
  `docs/live-mode-spec.md`, and the new `docs/live-features-research-2026-12-05.md`.
  `main` and `origin/main` are both `f432a57`. Nothing is running: no live session, no
  agent, no check. Read first: the research document's §0 and §3, then §6 for the
  candidate that is chosen. **Open, in this order:** (1) the owner's answer on A1 to
  A4; when he says go, A1 first, built and tried in a copy of the tree, with the
  command line, README and both skills in the same pass; (2) the next real call, with
  the list in §5 "The first real use" and the four free checks the research added;
  (3) his word to commit these three documents.

### 2026-12-05 (part 4) — Committed; the live settings in the sidebar; who speaks

*Personal laptop, 20:07 to 20:34.*

- **Committed on the owner's word** ("commit what is there now", 20:07), not pushed, in
  three commits over `7a78800`: the 2026-11-25 notes of this file on their own (they had
  waited in the working tree since that day; `18ff927`), the live transcript as one
  `feat(live)` (code, tests, README, the skill, this file, the spec; `649b191`), and the
  research document (`427e1c8`). Before them: ruff clean and 656 tests without ffmpeg
  (20:08). What follows in this entry was committed as a fourth one and all four were
  pushed, on the owner's "yes, commit and push" (20:38; last bullet).
- **The owner's order, the same message:** a default for the languages in the app's
  settings, Serbian, English and Macedonian for every meeting, changeable there by him
  or by somebody else; his question whether the delay should go there too (answered yes
  and done with it, since it is the same place and the same mechanism; one line to take
  out if he disagrees); and "do this too": who speaks, "me" or "them", from the two
  devices, without another model.
- **Settings.** The sidebar's Settings have a "Live transcript" section: the languages
  of the meetings (`sr, en, mk` until set), the model's delay, **Mark who speaks**. Kept
  in the `preferences` table when changed; the tab shows them in one line and keeps only
  names and terms and the microphone. "The tab remembers the last start", built two
  hours earlier, is gone. The command line reads the same three now
  (`live.chosen_settings`: Settings, then `.env`, then the app's own), which reverses
  part 3's "the command line does not read them". `LIVE_LANGUAGES=any` in `.env` for no
  language named; `LIVE_WHO`; `--who` / `--no-who`; `who` in the status and the answer.
  The real database held no `live_*` preference (read read-only at 20:33), so the
  owner's page starts with `sr, en, mk`, `low` and the labels on. Reasons: §3 Live
  transcript, "What is the same from meeting to meeting…".
- **Who speaks.** `Me:`, `Them:` or `Both:` after a paragraph's time, from which device
  was loud in the turn; a turn ends where the other side takes over for 0.3 s; a short
  turn joins only a paragraph of its own side; the question box's model is told what the
  labels mean. No model, no second session, no cost. Rule, numbers and what it cannot
  do: §3 Live transcript, "Who speaks is told from which device was loud…".
- **His three questions, answered in the chat.** Does naming the language cost less: no,
  the price is $0.017 per minute of sound sent whatever is named, and a live session
  reports no tokens (spec, "Facts verified"); on the one synthetic clip tried on
  2026-12-04, naming the languages changed nothing in the text either. Should the app
  recognise the language at the start and send only that one: recommended against and
  not built (nothing to save; his meetings move between the three). Should the delay be
  `medium` when speed does not matter: recommended to try it on the next real call, in
  Settings, and keep it only if the text is visibly better; `low` stays the default
  because nothing has been measured, and a paragraph becomes final at the pause either
  way. Whether Claude can read the text while a session runs: yes, the transcript is a
  plain file that grows, and the skill reads it on request (`live --status` names it).
- **Checked.** Built and tried in a scratch copy first (no `.env`, no data), then eleven
  files brought over at once; nothing listened on 8501, so the owner's app was not
  running. 677 tests pass here with ffmpeg and without (20:33), ruff clean. 54 bugs put
  back one at a time in the copy, 54 caught (`mutate_who.py`, kept in the workspace's
  `research_notes/Live review 2026-12-05/`). The page seen in a browser on the copy,
  without a key: the section in the sidebar, an unknown code refused under the field
  and not saved, `SR; en` tidied to `sr, en`, the box unticked and the tab's line
  following at once, no error. The capture run on this laptop's own devices for eight
  seconds, nothing sent or kept (`who_stats.py`, same folder): every piece came with
  both devices' shares, and in a silent room no frame was taken for anybody (the
  microphone's loudest RMS was 8, the bar is 200).
- **Not checked, and it matters:** no label has been made from real speech. Not with a
  headset, not with loudspeakers, not in a call: the rule has run on made-up tones. No
  session has run with any of this evening's changes, and no request to OpenAI was made
  (none was asked for). What to look at first is in §5, "The first real use".
- **Where it stands at 20:39, for whoever picks this up** (the owner asked for
  everything to be written down before the conversation is compacted). The settings
  and "who speaks" are committed as `feat(live): mark who speaks and keep the live
  settings in the sidebar` and `main` is pushed with the three commits before it;
  before the push ruff was clean and 677 tests passed without ffmpeg (20:38). The
  working tree is clean after it. Nothing is running: no live session, no scratch copy
  (removed), no extra entry in the workspace's `.claude/launch.json`; nothing listened
  on 8501 at 20:30, so the owner's app shows the new Settings when he next starts it.
  **Open, in this order:** (1) the next real call, with what to look at in §5 "The
  first real use": the labels first (never heard real speech; loudspeakers may give
  stray `Me:` paragraphs), then the paragraphs, then `medium` against `low`; (2) the
  next steps he was offered and has not chosen: a button for the last N minutes, a
  summary at Stop, the accurate transcript of the recording tied to the same History
  row, Soniox if Serbian proves weak or the others must be told apart.

### 2026-12-05 (part 3) — A pause of one second, short turns joined, the tab remembers

*Personal laptop, 19:38 to 19:59.* The owner's "yes, go" to the first two of the next
steps offered after part 2 (fuller paragraphs; the language remembered and the delay on
the page).

- **Looked at his session's numbers before choosing the rule** (counts and times only,
  no words; `session_numbers.py` in the workspace's `research_notes`): of the nine
  paragraphs of one or two words, two stood within two seconds before a long one, four
  followed the paragraph before them closely, one was followed by the next within a
  second, and only one of the nine was among the five in another script. So joining
  backwards only, which was the first idea, would have put the lead-ins on the wrong
  paragraph: the rule joins both ways (§3 Live transcript, "A paragraph ends after one
  second …").
- **Done:** `LIVE_PAUSE_MS` 700 → 1000; `LIVE_JOIN_WORDS` 2 and `LIVE_JOIN_GAP_SECONDS`
  4; the pause detector's commit says when the speech ended; the transcript file gets
  its blank line ahead of a paragraph instead of after it (a file of a running session
  no longer ends with a blank line, and a finished one ends with one line end); the Live
  tab keeps the languages and the delay of the last start in `preferences` and offers
  the delay; `start_process` passes it on; the status and the command's answer carry
  `delay`. README, `.env.example` and the skill say so.
- **Checked:** built in a copy of the tree (the owner's app runs from this one), brought
  over when it passed. 656 tests (14 new; 21 older ones adapted to the file's new shape
  or given texts of three words, so that each of their turns is still a paragraph), in
  this tree with and without ffmpeg, lint clean. 27 bugs put back one at a time in the
  copy, each caught by a test (`mutate_join.py`, kept with the review's tools); a 28th
  showed a line that did nothing (the delay's key kept alive like the other fields: the
  stored value comes back anyway), and the line was removed. The form looked at in a
  browser on the copy, with scratch folders: delay to the left, microphone to the
  right, no error.
- **Not checked:** no session has run with the new rule, neither on real sound nor
  against OpenAI (a real request costs money and was not asked for). The estimate "29
  paragraphs would have been about 20" takes each speech's end as 0.4 s a word after
  its start. Nobody has compared the delay's levels.
- Not committed: still the owner's word.
- **Where it stands at 20:04, for whoever picks this up** (the owner asked for
  everything to be written down before the conversation is compacted). The whole live
  mode is in the working tree and nothing of it is committed: 25 entries in
  `git status --short` over `7a78800`, seven of them new files (`live.py`, `ask.py`,
  their three test files, the research and the spec in `docs/`). This file also still
  carries the uncommitted edits of 2026-11-25 from an earlier session: ask the owner
  whether they go into the same commit. Nothing is running: no live session (the last
  status is the stopped one of 18:18), no scratch copy of the app, no extra entry in
  the workspace's `.claude/launch.json`. The owner's app on port 8501 was not looked at
  after the files were brought over: it shows the new form after a reload, or after a
  restart if it does not. **Open, in this order:** (1) the owner's word on the commit,
  asked at 19:59, either now or after he has tried the new rule on a call (before a
  push, the run without ffmpeg again: it passed at 19:56); (2) the next real session,
  with what to look at in §5 "The first real use"; (3) the rest of the next steps he was
  offered and has not chosen: who speaks (microphone against speakers as "me" and
  "them"), a button for the last N minutes, a summary at Stop, the accurate transcript
  of the recording tied to the same History row, Soniox if Serbian proves weak.

### 2026-12-05 (part 2) — The first real session, and "Copy all" over the live text

*Personal laptop, 18:25 to 18:38.*

- **The owner used the live transcript on a real call for the first time** (18:18, 4:35,
  from the page) and sent two pictures of the tab: "it looks like it works OK". What the
  session's files show, as counts only, is in §5 ("Begun 2026-12-05 18:18"): no language
  was set and five paragraphs came out partly in other scripts; nine of 29 paragraphs
  are one or two words.
- **He asked for the copy button to be in reach wherever the box is scrolled to.** Done:
  "Copy all" over the box, on the running session and on the last one (§3 Live
  transcript, the bullet about `st.code`). Built and tried in a copy of the working tree
  first, because his app was running from this checkout on port 8501; brought over when
  it worked. Tried in a browser against a pretend session (the lock held, a file that
  grows, no network): eight clicks while the text grew, seven copies equal to the text
  in the box at that instant and one that differed from it (a click in the middle of a
  redraw; which of the two was a paragraph ahead was not looked at). The clipboard call
  was replaced by one that records, so the owner's clipboard was not touched and the
  real clipboard was not exercised. The box still follows the newest text, the
  button's size and corners those of Stop; after Stop the same button over the last
  session's text. Tests: 642 pass (one new, three older ones extended; three bugs put
  back in the copy, each caught), in this tree with and without ffmpeg, lint clean.
- **He asked whether a longer delay would give more complete sentences.** Answered, no
  change made: the model's `delay` (`LIVE_DELAY`, `--delay`; `low` here) is about how
  long it waits before it writes a word, fewer wrong words against later text; where a
  paragraph ends is this app's pause rule (`LIVE_PAUSE_MS`), not the model's. Only `low`
  has been run; nobody has compared the levels. Neither is on the page.
- Not committed: still the owner's word.

### 2026-12-05 — The live transcript reviewed: two independent readers, their findings fixed

*Personal laptop. The night's work stopped at 00:00 on the usage limit, with the review
started and nothing returned; the owner said at 10:28 to go on and finish. Done at 11:15.*

- **Two reviewers who had not written the code** read it against the plan: one the
  engine, the command and the locks, the other the Live tab, `ask.py`, the settings and
  every statement of README, the skill and this file against the code. About 25 findings
  in the code and 15 sentences in the documents that did not match it. Each was re-read
  in the code before anything was changed; one was left as a documented limit (a changed
  default output device is not noticed). The list, with what was done about each, is
  `docs/live-mode-spec.md` §5; the reasons are in §3 → Live transcript.
- **What would have hurt on a real call, and is fixed:** the two devices were mixed piece
  by piece as their sound came, which put silence into the middle of sentences and
  stretched time (the path that was never run with real sound); a steady noise above the
  fixed level would have been sent for ever at the full price, and quiet speech raised
  the bar against itself; a connection away for more than about 15 seconds ended the
  transcript, and so did one failed connection at the renewal before the 60-minute cap;
  an exception in whoever listened to the paragraphs ended the thread that reads the
  session, with sound still sent and nothing written again; at Stop, finished text behind
  a turn without text was lost; an emptied "Languages spoken" field fell back to `.env`;
  a key typed into the sidebar did not reach the session when `.env` had an empty
  `OPENAI_API_KEY=` line; a new session showed the previous one's status for its first
  seconds; "Clean temporary files" ran into a running session's files; a paid answer
  could be lost to a click, and the answers to one unreadable status.
- **Tests:** 641 pass (595 before), `make check` and the run without ffmpeg. Each of 40
  bugs was put back, one at a time, in a copy of the code: its test failed every time
  (the script is in the workspace, outside the repo: `research_notes/Live review
  2026-12-05/mutate.py`).
- **Real requests** (scratch data folders, synthetic speech, about $0.03): §3, "After
  the review's fixes". With last night's that is about $0.08 for the whole build.
- **Still open, and only the owner can close it** (§5, "The first real use"): sound
  really played while somebody speaks, a real call, real Serbian speech. The new mixing
  of the two devices in particular has only been fed made-up deliveries.
- Nothing is committed: the owner says when. He was asked in the report that closed
  the work (after 11:16) and has not answered yet. For the commit: this file also carries edits of an earlier session dated
  2026-11-25 that were never committed (ask whether they go in with it); a split that
  fits and what is kept outside the repo (the mutation script, the synthetic clips, the
  helper scripts) are in `docs/live-mode-spec.md`, log entry of 12:06.

### 2026-12-04 (part 2) — The live transcript is built: engine, command, tab, questions, History

*Personal laptop, 23:14 to 23:51, the owner asleep.* After the research (the entry
below) the owner said to build it and not to stop until it was done, to test freely and
to write everything down as it happened. The plan, the specification and a log of the
night with the clock times are in `docs/live-mode-spec.md`; the decisions and their
reasons are in §3 → Live transcript. In short:

- **The probe first** (about $0.004): `gpt-live-transcribe` takes Serbian, Macedonian,
  Croatian and Bosnian; the events and their timing were read off the real API before
  the code was written against them.
- **Built:** `live.py` (pause detector, capture of speakers and microphone, a recording
  as a source, the session over a WebSocket, the transcript writer, lock, status and
  stop files, the History row), `ask.py`, the `live` command in `cli.py`, the Live tab in
  `app.py`; constants and four `LIVE_*` settings in `config.py`; `websockets` as a
  dependency and the `live` extra (PyAudioWPatch) with `make sync-live`; README, the
  repo's Claude skill, `.env.example`, `.gitignore` (`data/live/`).
- **Tests:** 67 new ones (`test_live.py`, `test_ask.py`, `test_app_live.py`, and the
  `live` part of `test_cli.py`), none needing network, ffmpeg or a sound card; `make
  check` green.
- **Real requests,** all with scratch data folders and synthetic English speech, about
  $0.03 in all: the command on a clip, the capture on the silent laptop, start, status
  and stop across processes, and the tab in a browser (§3, "Checked live").
- **Serbian, on synthetic speech (23:58):** a 24 s clip from OpenAI's speech synthesis
  came back in Latin script with every Serbian word right; the one error was at a switch
  from English back to Serbian inside one stretch (§3, "Checked live").
- **Not checked, and said so everywhere:** sound played aloud, a voice at the
  microphone, a real call, real Serbian speech. The house was asleep. §5 lists the
  owner's first try.
- **Where it stopped (2026-12-05 00:00, the usage limit):** the independent review of
  the new code was started and stopped before it returned anything; it is the one step
  of the plan still open (`docs/live-mode-spec.md`, Status, M5). The last `make check`
  and the run without ffmpeg were green (595 tests, 23:55). Nothing is committed.
- **Two things an existing test and a rule caught:** the tab must not exist on a copy of
  the app that others can open (it would listen to the server); and a Bash heredoc
  halved the backslashes of a test's `\\n` and broke the file, exactly as the owner's
  rules warn: edit scripts were written as files from then on.
- **Nothing is committed.** The working tree also still holds the 2026-11-25 changes to
  this file.

### 2026-12-04 — A live transcript mode: the market, four measurements, a recommendation

*Personal laptop, 22:16–22:45.* The owner asked whether a free, cheaper or open-source
Cluely exists, whether Cluely is the best, and whether this app should get a live mode (a
transcript during the meeting to select and copy, an optional chat over it), with Streamlit
against React, a desktop app and a rewrite in question. While the research ran he added:
only the sound matters, not the screen, and OpenAI's live model is fine even at its price.
**Research only: no code, no dependency, no request to any speech service, nothing
committed.** Everything is in `docs/live-assistant-research-2026-12-04.md`; the raw notes
are outside the repo, in `..\research_notes\Cluely alternative i live transkript\`.

- **How.** Six research agents, a second pass for the commercial tools (the first stopped
  half-way), three skeptics over the primary sources (Cluely 27 claims, 5 corrected and 1
  refuted; open source 30, 10 corrected; speech-to-text 50, 17 corrected and 1 refuted),
  Reddit through ChatGPT (23 threads). The session re-read in a browser what decides most:
  Cluely's price with the monthly tab ($39.99; the $24.99 everyone quotes is annual
  billing), its Terms (training on Free and Pro users' data, against its own privacy
  policy), and Criminal Code Art. 143 on paragraf.rs.
- **Found.** Half of the "open-source Cluely clones" closed their licence during 2026
  (Pluely, Natively, screenpipe; Glass is gone). No product covers Serbian, the Teams
  desktop app, copy and ask at once; the Soniox app, Tactiq and Teams' own transcript come
  nearest. For a build: `gpt-live-transcribe` ($1.02/h, no published language list, the app
  must detect pauses itself, not reachable through the pinned `openai==1.75.0` but through
  a plain WebSocket), Soniox ($0.12/h, lists Serbian and Macedonian), pieces through
  `gpt-transcribe` ($0.27/h). Nobody has measured Serbian independently.
- **Measured here** (scratch files only): ffmpeg reads a Matroska file that is still being
  written, 1 to 2.6 s behind (written by ffmpeg, not yet by OBS); in Streamlit 1.56 a
  selection survives a fragment redrawn every 2 s in `st.code` and `st.text`, not in
  `st.text_area`, and `st.chat_input` keeps a half-typed question; a Tk window leaves a
  screen grab after one `SetWindowDisplayAffinity` call from `ctypes`; the laptop has an
  NVIDIA RTX 500 Ada with 4 GB, which `large-v3-turbo` fits by others' measurements (speed
  untested). The scratch Streamlit page ran from a temporary entry in the workspace
  `launch.json`, removed afterwards.
- **Recommended** (the owner decides; §5 → Waiting for the owner): no Cluely, no rewrite, no
  desktop shell; a UI-free `live.py` with a `cli.py live` command writing the text to a
  file, then a "Live" page in Streamlit; the engine chosen on his own audio first.
- **Open:** the tests T1 to T7 in the document's §14. The uncommitted 2026-11-25 changes to
  this file are still in the working tree, now with today's.
- **Go-ahead given, work stopped by the session's usage limit (after 23:02).** The owner
  said to start: first the probe whether `gpt-live-transcribe` accepts Serbian (about a
  cent), then the module. Done before the stop: OpenAI's realtime transcription guide read
  in a browser (`session.update` with `type: "transcription"`, 24 kHz mono PCM16 in
  `input_audio_buffer.append`, `input_audio_buffer.commit` per turn, text in
  `conversation.item.input_audio_transcription.delta` / `.completed`, matched by `item_id`;
  options `prompt`, `keywords`, `languages`, `delay`); `cli.py`, `config.py` and
  `exceptions.py` read for the pattern. **Not done: no request was sent and nothing was
  spent; no code, no dependency, no test.** Where the next session starts:
  1. The probe: a scratch script (`uv run --no-project --with websockets`), the key read
     in-process, `languages` `["sr"]`, `["mk"]`, `["sr", "en"]` and one invalid code as a
     control, then a few seconds of synthetic speech and a commit.
  2. `live.py`, UI-free: `websockets` (not in the environment; tornado is, but only through
     Streamlit) as a plain dependency, its sync client; sources `capture` (PyAudioWPatch as
     an optional extra: loopback plus microphone, mixed by the clock, zeros while nothing
     plays) and `file` (a recording played at real speed through ffmpeg, for tests and the
     engine comparison); pause detection on the app's side (loudness per 200 ms, a short
     pre-roll, commit after about 0.7 s of quiet or at a longest turn, silence not sent);
     final lines written in commit order as `(M:SS) text` to a file under `data/live/`.
  3. `cli.py live` (runs until `live --stop`; `live --status`; one JSON object at the end
     with the path, the minutes sent and the cost at $0.017 a minute), tests with a fake
     socket, README, SKILL.md.
  The owner's app was not running at 23:02 (nothing listened on 8501).
- **Continued the same night (from 23:14).** The probe ran against the real API (about
  $0.004): **`gpt-live-transcribe` accepts Serbian** (`sr`), Macedonian, Croatian and
  Bosnian, 58 language codes in all; words come back 0.4 to 0.8 s after they are spoken;
  the whole turn 0.6 s after the commit. The owner then widened the order before going to
  sleep: document everything, write a plan and a specification, build the mode and do not
  stop until it is done, test freely, agents allowed. **From here the state of the build is
  kept in `docs/live-mode-spec.md` ("Status" and its log)**, updated after every step.

### 2026-11-25 — whisper-1 hears the halves gpt-4o-transcribe leaves empty

*Personal laptop, the same session.* The owner asked whether a half that stays thin should
go to `whisper-1` before local Whisper, and chose to test first. `whisper-1` through the
command line over four real stretches, scratch `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR` (no History
row), $0.06 in all:

| stretch (History row) | `gpt-4o-transcribe` | local `medium` | `whisper-1` |
|---|---|---|---|
| 25:05–27:34 (240, 241) | 6 words, four times | 264 added (`--verify`, 241) | 269 words, 9.8 s |
| 20:00–22:29 (240) | 16 | — (241 answered the part whole: 538 in 5:05) | 294, 7.5 s |
| 5:07–7:37 (244) | 3 | 149 heard | 138, 6.1 s |
| 0:00–2:30 (230), 7.8 s of speech | 8 (one sentence) | — | 48: that sentence six times |

The last is a control: `whisper-1` repeats the last phrase over silence. The proposal and
the guard it needs are in §5 P1. Also brought §3's "Not covered" line in line with the
three-quarter bar. On the owner's word the same session merged the second pass of
50:00–55:10 into the 2026-11-24 meeting's transcript (the second file went to the Recycle
Bin); History row 254 still holds the first pass.

### 2026-11-24 — The thin bar is three quarters of the typical rate

*Personal laptop, a session started from another one.* The owner asked for the bar to go
up after a second part that had lost speech passed under the half (row 254, 50:04–55:06,
88 words/min against 156; the first was row 241's 40:03, 108 against 159). Replayed the
guard read-only over History (numbers only) and `app.log`; the figures and the choice are
in §3, "The thin bar is three quarters…". `THIN_CHUNK_SHARE` 0.5 → 0.75, with its reason
in `config.py`; a test sends a part at 0.57 and 0.70 of the rest again (in the middle and
as the first part) and leaves one at 0.90 alone — four of its six cases fail at 0.5.
README (features, `SEGMENT_DURATION_MINUTES`) and the repo's skill (step 4, third case)
say three quarters. Committed and pushed on the owner's word; the personal skill's rules
that said "two thirds" now say three quarters too.

### 2026-11-20 — Parts still incomplete are filled from local Whisper by themselves

*Personal laptop, in a session of its own (worktree `verify-thin-parts-c5a798`).* The
owner asked why a local check has to be started by hand when the app already knows which
parts are missing, and agreed to the change. That morning a 48-minute meeting had come back
with two halves still thin (row 240), and the personal skill reran the whole recording with
`--verify medium` (row 241, 35:39 of CPU).

Built (§3 Transcription, "Parts still incomplete are filled…"): `_fill_flagged` in
`transcribe.py` runs local Whisper over the parts still thin, looped or capped, each
aligned with its own answer; `runs.fill_model` decides for the page and the command line
alike (`LOCAL_FILL`, `LOCAL_FILL_MODEL`, the backend, not with `--verify`); `local_check` on
each checked part's record and `filled` in the summary feed the notice, History, the cost
caption and the transcript's first line; a filled part's `⚠️` becomes a `🔍` line, in
`--verify` runs too; a caption on the page says the check exists. README, `.env.example`
and the repo's skill (step 4) describe it.

Looked at read-only in History (flags, times and word counts only): row 241's `⚠️` for
20:00–22:29 had not disappeared — OpenAI answered that part whole the second time — and of
the 461 words its check added, 197 were in a part the guard never flagged (108 words/min
against about 155; §5 P1, the owner decides).

(No longer so since 2027-01-02: §3, Configuration.)
A trap for live checks from a worktree: `config`'s `load_dotenv(override=True)` looks for
`.env` from `config.py`'s folder upwards, and a worktree under `.claude/worktrees/` finds the
main clone's — its key, and any `DATA_DIR` in it would override a scratch one. So the code
was copied to a scratch folder with no `.env` above it and run from there (the tests are
safe: `conftest.py` sets the environment after that load and turns `env_file` off).

Checked live with the real `medium` model, scratch folders, no request to OpenAI: a 9:06
recording of synthetic speech (Windows TTS, 60 numbered sentences), 3-minute parts, a fake
OpenAI on localhost that answered part 2 and its halves with three words and part 3 and its
halves with one sentence twenty times. A first run, before the loop fix, showed the looped
halves heard (195 words) and nothing added; with `without_repeats` all four halves were
filled: 195 + 194 + 194 + 206 words, each at its sentence's own time, 5:02 for 6:05 of
audio (with the test suite running beside it), one info notice, no warning. Seen there and
left as it is: the 🧩 text of a looped part sits among the loop's repeats, which keep their
estimated times. Gate: 522 tests pass (also without ffmpeg), ruff clean; three mutations
(a filled part keeping its `⚠️`, the warning naming a filled part, the loop branch removed)
each failed the new tests. Committed and pushed to `main` the same day on the owner's word
("Da, commit i push", relayed by the session that started this one). CI then failed one
test on Linux: it expected ", in M:SS" in the notice, but the fake local pass there took
under 0.05 s, which rounds to no time, and the notice then names none (as `--verify`'s
does). The test was wrong, not the code; fixed the same day. Open: the owner's personal
skill, in another repo, still says to rerun with `--verify medium` when speech is missing.

### 2026-11-19 — Looped answers are sent again; two more OpenAI models

A 19-minute call came back from `gpt-4o-transcribe` with one sentence ten times
(8:10–10:00) and no notice: the part had 219 words/min, so the thin guard saw nothing.
The owner's personal skill then reran it with `--verify medium`, which brought the lost
stretch back. The owner asked whether Whisper avoids this; research through ChatGPT
(Reddit, OpenAI forum, GitHub; saved as `docs/petlje-ponavljanja-istrazivanje-2026-11-19.md`)
says no: `whisper-1` and local Whisper loop too, and the most cited fix is to detect a
looped answer and send it again.

Built: `repeat_share()` and `is_looped()` (share of eight-word windows seen earlier in
the answer, from 50 words), the `looped` and `repeat_share` fields in every part's
record, the `looped (N% of it repeats)` log flag, the split and resend in halves like a
thin part, a `⚠️` line and a warning for a half that still loops. Calibrated read-only
on the 298 saved parts of 51 runs (§3). Also offered in the dropdown and `--model`:
`gpt-transcribe` and `gpt-4o-mini-transcribe` (the owner asked for the mini model; the
account also lists `gpt-4o-mini-transcribe-2025-12-15`, the diarize model and real-time
models).

Checked live, scratch folders, $0.033 in all: a synthetic 1:36 recording with its text
read twice, through `gpt-transcribe` ($0.015) and `gpt-4o-mini-transcribe` ($0.005):
both answers were judged looped (48 %), split, and the halves came back with 118 words
each and no marker. The call's 4:58–10:00 stretch sent again through
`gpt-4o-transcribe` came back without a loop (570 words, 147 words/min). Gate: 503
tests pass, ruff clean. Committed and pushed on 2026-11-20, on the owner's word.

### 2026-11-17 — History follows a recording's new name

*Personal laptop.* The owner: after a run his skill renames the recording and its
transcript (`… - <description>`), but History kept the bare name, so the list said
little. New commands `history` and `rename <old> <new>` (§3, "History follows a
recording's new name"); `db.transcriptions_named` and `db.rename_transcriptions`. Tests
491 → 499 (a moved audio file keeps its path in the row, a video row keeps its WAV path,
several runs of one name, `--id`, `--dry-run`, `not_found`, the refusals, `history`'s
filter), all on a scratch History; ruff clean. Docs: README (command line), the skill's
command table and its rule on renaming. The owner's own skill moves the pair with
`par.py`, which now calls `rename` itself and has a step `istorija` for the old bare
rows; tried on a scratch History, then as a dry run on the real one: 5 names (7 rows)
would get their description from a Meeting folder, 96 names have no described file there,
none had two candidates. Applied on the owner's yes, after a copy of the database
(`data/transcriptions.db-backup-2026-11-17-025012-before-rename`, 228 rows, integrity ok):
rows 211, 212, 226 and 228–231 now carry the described names; a second dry run finds
nothing left. Committed and pushed on the owner's word, together with `par.py` in his
skill repo.

### 2026-11-16 (part 3) — A thin part leaves its first answer and its silence behind

*Personal laptop.* Asked from another session after row 230 (a 78-minute meeting): a half
of its first part was marked "Speech may be missing" though it was 143 s of silence in
150, and part 5:01–10:02 came back with 11 words whose text was kept nowhere. Changed
(§3, "Thin is judged over speech"): `sound_profile` per part, words per minute over
speech, no judgement under 30 s of speech; `first_answer` in the split marker and the
chunk's saved parts, with its first and last 120 characters in the log; `request` in
every record and log line; `THIN_RETRY_AUTO_CHUNKING`, off. The log line per part is
longer: `… N words/min of speech; sound: S s speech, Q s silence, mean M dBFS; sent
model=…, response_format=…, language=-, prompt=-, chunking_strategy=-; request <id>`, and
the `⚠️` marker says "a minute of speech". `scripts/dev/fake_openai.py` can now record the
form fields of each request, and a test sends through the real SDK to it to see
`chunking_strategy` on the wire. Tests 479 → 491, all on synthetic audio; ruff clean.
Docs: README (features, usage, log, configuration, command line), the skill's step 4.
Committed as `63ef3fb` and pushed (only this work's hunks of this file; another
session's edits to it were left in the working tree).

*Checked live the same day against the real OpenAI API* (scratch `DATA_DIR`, `TEMP_DIR`,
`UPLOAD_DIR`; a 3:00 recording made from Windows TTS: a minute of speech, a minute with
"Short break" and silence, a minute of speech; `SEGMENT_DURATION_MINUTES=1`; about $0.03
for three runs):
- the command line, as is: three parts, 129, 3 and 123 words; part 001 had 3.1 s of
  speech and 57.0 s of silence (mean −34.0 dBFS against −20.9 for speech), so it was
  not judged — the old count (3 words a minute against a floor of about 63) would have
  split it. Every log line carried the request id, the sound figures and
  `model=gpt-4o-transcribe, response_format=json, language=-, prompt=-,
  chunking_strategy=-`. No notices.
- a script that cut only the first answer of part 000 to 6 words (all other requests
  real), with `THIN_RETRY_AUTO_CHUNKING=true`: the part was found thin once the others
  were back (7 against a floor of 71), sent whole with `chunking_strategy="auto"`, which
  the API accepted, 134 words came back and were kept; 4 requests. Its answer had one
  glitch: "failed twice last短 break" where the recording says "Short break" (§5 P1).
- the same with the setting off: the part was split, the real halves had 69 and 66
  words, no `⚠️`, and `chunk_000.json` held `first_answer` with the 6 words and the
  request id; 5 requests.
Not seen live: a real thin answer from OpenAI (it cannot be provoked on purpose).

### 2026-11-16 (part 2) — The app's part of the Claude skill moves into the repo

*Work laptop.* The owner asked whether a public skill, kept in the repo for others, would
be of use. Answer given and accepted: yes, as a split and not a copy. New:
`.claude/skills/video-to-text/SKILL.md` (the calls through `${CLAUDE_SKILL_DIR}`, the
statuses, the flow from finding a recording to the report, the check for lost speech, the
rules), written from README "Command line" and from the general half of the owner's
skill, with nothing of the owner's folders, projects or names in it. The owner's skill
(outside this repo) was cut down to those and now names this file for the commands.
Docs: README "From Claude Code", CLAUDE.md (a change to the command line lands in the
skill in the same commit), §2 (the folder), §3 Command line (the decision), §4. Checked:
the skill was linked into `~/.claude/skills` under another name for a moment and an open
session listed it with its description; the link was removed. Not checked: a session
opened in the clone by someone who has no personal skill of the same name.

### 2026-11-16 — Work laptop: the command line pulled; a new OpenAI key, checked live

*Work laptop.* The 2026-11-12 entry, left uncommitted here, was committed on the owner's
word and put on top of the three command-line commits (`pull --rebase`; the journal was
the only conflict). 479 tests pass on the pulled code, `scripts\v2t.bat --help` answers,
and the Claude skill is linked on this machine too.

The owner then put a new OpenAI key into this machine's `.env`, which closes the open
item of 2026-11-12 (`429 insufficient_quota`). *Checked live (scratch `DATA_DIR`,
`TEMP_DIR` and `UPLOAD_DIR`; the real History and log untouched, same size and time):* a
9 s synthetic English clip (a Windows SAPI voice) through `cli.py transcribe` with
`gpt-4o-transcribe` came back `done` in 3.4 s, one part answered in 2.6 s (`200 OK`,
179 words/min), no notices, $0.0006. The text was what was said; only a name came back
spelled the English way and "nine thirty" as `9:30`.

### 2026-11-15 (part 6) — The first chunk is judged too

*Personal laptop.* On "Da, popravi", after the stand-up of part 5 lost its first 4:50.
Asked first what the owner's history says (read-only, numbers only): the first chunk
was far under the rest in 5 of 30 multi-chunk runs, never in a quiet stretch — so the
gap was costing real transcripts their opening minutes, not once. The fix
(`_judge_unjudged`, `_send_again_in_halves`, `_holds_sound` in `transcribe.py`, two
constants in `config.py`; §3 Transcription) judges such chunks at the end of the run and
re-sends the ones that hold sound. Written and tested in a copy, copied over when
green. **Tests: 479** (eight new in `tests/test_pipeline.py`: the first chunk, a
two-chunk recording, a slow start of several chunks, halves that stay thin, a silent
start left alone, a half that fails, a resumed re-send, the sound measure), ruff clean,
also without ffmpeg. Live on the stand-up's first ten minutes: both halves came back in
full. The owner asked why OpenAI had not returned that stretch: no error and no cap —
the model ended its answer after the first sentence of the 4:50 chunk, and transcribed
the same audio in full when it came as two halves. Open: the earlier transcripts that
lost their start (§5 P1). Committed as `6185931` and pushed the same day; CI green.

### 2026-11-15 (part 5) — The Claude skill; no nightly run

*Personal laptop.* The owner named the sources (Viber voice messages in
`Documents\ViberDownloads\PTT`, OBS recordings in `Videos`) and where recordings go (the
`Meeting` folder of the project they belong to), told Claude to add to the skill as it
learns more, and dropped the nightly run. The skill was written outside this repo
(`C:\Work\claude\skills\video-to-text\`: `SKILL.md` and `par.py`, which moves a recording
and its transcript together and refuses to overwrite). Here only the docs changed: §3
Command line (last bullet), §5 P5 (the skill ticked, the nightly item removed). Tried:
`latest`, `pending` and `estimate` on the real folders (read-only), `par.py` on a made-up
pair. Then, on the owner's word, two real recordings through the whole flow: a 7 s Viber
voice message (copied, transcribed, left in the working folder as nobody knows whose it
is) and a 15:26 stand-up, moved with its transcript to its project's `Meeting` folder.
**The stand-up exposed a real loss** (§5 P1, first item): its first part came back
with 5 words and no notice, because the first part has no thin-chunk guard; a second
run with `--verify medium` filled the 460 missing words. Three rows in the real History
(221–223; 222 is the incomplete first run of the stand-up). The owner also asked for
the best model always — the default already is. Committed with part 6.

### 2026-11-15 (part 4) — The time left counts down on the page

*Personal laptop.* The owner: "dodaj odbrojavanje uživo na stranici… komituj ovo do
sada". Parts 1–3 went in as one commit first (`1a60437`). Then the
countdown (§3 UI / flow, second bullet): a script on the page, the pattern in
`config.py`. The first version wrote the counted figure into the message and did
nothing — Streamlit's markdown had split "about 0:25 left" into three text nodes; the
second shows the counted text over the message and leaves Streamlit's text alone.
Written and tested in a copy, as the owner's app was running from this checkout, then
copied over. Seen in a browser against a stand-in API on localhost
(`scripts/dev/fake_openai.py`, new: any OpenAI run on the page without the real key or
credit, with a chosen answer time), dark and light, with the page's own Stop pressed
mid-count — the button the part 3 check had missed. **Tests: 471** (four new), ruff
clean, also without ffmpeg. Committed and pushed on "komituj i odbrojavanje pa push".

### 2026-11-15 (part 3) — The command line and the page checked live, with real requests

*Personal laptop.* The owner: "proveri sve ovo slobodno uživo… nema veze što troši".
Every path left unverified in part 1 was run against the real API on synthetic
recordings (a 9 s call, a 2:09 planning call, a 23 s video of three slides), with the
scratch folders and the real key: the default run, the cost limit, a run killed after
its first part and resumed by the same command, `--verify`, `--srt` with whisper-1,
`--screens` with a title, and the marker seen from a second process — all as designed,
$0.023 in total. Then the page itself in a browser, in an isolated copy on port 8598:
History shows the command line's rows, a run shows the time left, the toolbar's Stop
ends a local run and unlocks the page. Details in §3 Command line.

**Found on the way** (§5 P1, first item): the 13-second last part of the planning call
came back without its final sentence, and neither the thin-chunk guard nor the
cross-check's 25-word minimum would report a loss that small. One observation; to be
measured on real recordings before anything is changed.

Asked meanwhile: a time left that counts down on the page between parts (built in part 4).
Nothing changed in the code in this part; nothing committed.

### 2026-11-15 (part 2) — About how much time is left

*Personal laptop.* Looking at a run on the page, the owner asked whether Stop should be
red like Delete, and whether a part always comes back in the same time, so that a bar
could show how far a part is. Answered from the history (read-only, aggregates): Stop
stays neutral, and the answer time is steady enough for an estimate of the whole run,
not worth a bar inside one 11-second part (§3 UI / flow, first bullet). On "dodaj":
`transcribe.estimate_remaining` and `format_remaining`, the time left in each "part N of
M" message, `_is_saved` shared with `_reusable_chunks`, two constants in `config.py`.
Made in a copy of the working tree and copied over when green, as the owner's app was
transcribing from this checkout at the time. **Tests: 467** (three new in
`tests/test_pipeline.py`), ruff clean. Not seen on the live page — the owner's next run
shows it. Not committed.

### 2026-11-15 — A command line for Claude Code, and the run moved out of the page

*Personal laptop.* The owner asked how to make the app usable from Claude Code ("uzmi
najnoviji snimak, pošalji na transkripciju, prati, stavi transkript pored snimka,
pročitaj ga i reci mi šta je sledeće"), whether that takes an API or an MCP server, and
where it could be hosted. Advice given and accepted: a command line plus a Claude skill;
no hosting and no Next.js rewrite (a browser tab through Cloudflare Tunnel + Access only
if the page itself is wanted from a phone; Claude Code's Remote Control already covers
"transcribe the new recording while I am out"). Then "kreni sa prvim korakom: izdvajanje
toka iz app.py i komandna linija".

Done, all of it in a separate git worktree first, because the owner's own app was
running from this checkout (three Streamlit processes) and would have hot-reloaded a
half-moved `app.py`:

- **`runs.py`** (new): the run that was `app.run_transcription`, Streamlit-free, with a
  request, a results sink and hooks (§3 Command line and the shared run). `app.py` lost
  about 540 lines; `_describe_cost`, `_describe_verified`, `_format_length` and
  `_safe_stem` are now names for the functions in `runs.py`.
- **`cli.py`** (new): `transcribe`, `estimate`, `latest`, `pending`; launchers
  `scripts/v2t.bat` and `v2t.sh`; `CommandError` in `exceptions.py`; the command line's
  constants in `config.py` (`CLI_ENGINES`, `TRANSCRIPT_PREFIX`, `CLI_MAX_COST_USD`,
  `CLI_LATEST_COUNT`).
- **`checkpoints.py`**: a locked marker file per run, so "Clean temporary files" and the
  age-based clean-ups also wait for a run in another process; `cli-*` joins the scratch
  folders pruned after a day. The page's message now says "possibly in another tab, or
  started from the command line".
- **Tests: 464** (was 428): `tests/test_runs.py` (12), `tests/test_cli.py` (21, one
  parametrised over five refusals), three in `tests/test_checkpoints.py` with a second
  real process. Ruff clean; the suite also passes with ffmpeg off the PATH, as on CI.

Two things went wrong on the way and are worth knowing: the first version passed the
title setting in with the request, so it was read before the run — a page test of a
failed run on an empty database caught it (now a hook, asked after the transcript is
written); and the first test of a killed run used `Popen.kill()`, which in a Windows
venv ends only the launcher (the test now has the process end itself with `os._exit`).

Not committed — the owner says when. Left open: the Claude skill that uses the command
(where recordings come from, the cost threshold, the description added to the end of
both file names, next steps from the transcript), a first real OpenAI run through the
command, and the decisions in §5 P5.

### 2026-11-12 — Work laptop: the repo moved into the workspace folder; OpenAI says "credit exhausted"

*Work laptop.* The owner moved the repo here by hand from `C:\Work\video-to-text` to
`C:\Work\Video-to-text-doc\video-to-text` (as on the personal laptop on 2026-10-30, part 2)
and asked to fix the taskbar shortcut and to find "the right OpenAI key". Fixed as then:
`uv sync --frozen --reinstall --extra local` (the `.venv\Scripts\*.exe` launchers held the
old python path), the old path replaced in the five `activate*` scripts,
`create-shortcut.ps1` run again, and the pinned taskbar copy pointed at the new folder and
icon (both `.lnk` read back). The workspace's own `CLAUDE.md` (`@video-to-text/CLAUDE.md`)
and `.claude\launch.json` (`uv --directory video-to-text run ...`) are in no repo, so they
were written again on this machine; Claude's memory was copied to the workspace's key.
Checked: no old path left in the venv; 428 tests from the moved `.venv`; the app on port
8599 with scratch folders answered `/_stcore/health`.

The API: `data/logs/app.log` shows that the failing run (18:19) got `429
insufficient_quota` ("OpenAI credit exhausted"), not a 401. The key in `.env` (a
`sk-proj-` key, file unchanged since 2026-09-25, the day of the key swap) is valid:
`GET /v1/models` answers 200, checked by a script that prints only length, prefix and a
hash. So the organization behind that key has no credit left. A key changed on the
personal laptop does not travel: `.env` and `C:\Work\.secrets` are in no repo, and
`.secrets` is empty here. Other projects' `.env` files were not searched (auto mode
refused it as credential exploration, and those are work keys). The OpenAI dashboard was
not checked: Chrome on this machine is not logged in to platform.openai.com.
Open (owner): add credit to that key's organization, or bring the personal laptop's key
into this `.env`.

### 2026-11-04 (part 5) — The accent becomes blue

*Personal laptop.* The three commits from the work laptop (8e9729c, 7e52346, 86361f5) were
pulled here as a fast-forward (428 tests, ruff). The owner then found the accent
"tirkizna", not the blue they remembered, and asked for that blue back. The theme had
never changed: the repo's history holds only the indigo of 2026-10-30, and the owner's
screenshot measured #5348E9, the same #4F46E5 as drawn. The tinted downloads and the
coloured queue from the work laptop only put more of it on the page. Shown three
swatches, the owner chose "Da, plava #2563EB". `config.toml`, the download tint in
`app.py`, `waveform.py` and its test, README and §3 (UI, the theme bullet) changed: #2563EB
light, #2F6FED dark (white text 4.55:1, 4.08:1 on the dark background, like the
indigo's 4.47 and 4.16), links #1D4ED8 / #93C5FD. A scratch instance in the dark
theme (port 8599, scratch folders) computed the active tab as rgb(47, 111, 237).

The README screenshots (from 2026-10-30, before the queue and the new download labels)
were retaken, and the run first failed at the Local run: `shoot.mjs` waited for
"Transcript (.txt)", which 7e52346 renamed to **Download transcript (.txt)** (the search
is case-sensitive), until puppeteer's 180-second protocol timeout. Both waits were
updated. `%TEMP%\video-to-text-screenshots` holds an older run (28–29 October) without
the script's marker, so the script refused it; it was left alone and the run used
`-Out` in the session's scratchpad. 428 tests, ruff. Not committed.

### 2026-11-04 (part 4) — Download buttons in the accent colour

The owner asked for the download button in colour too. Downloads now carry a light
indigo tint, the counterpart of the red one on deletes (§3 UI, the delete bullet: why
not a filled primary button). Checked live on scratch folders after a 25-second Local
run: the result's **Download transcript (.txt)** computed #4f46e5 on the light theme and
#a5b4fc on the dark one. 428 tests with and without ffmpeg; no test change (the colour
is CSS, which AppTest does not render).

### 2026-11-04 (part 3) — Download labels, a coloured queue with a count, deletes that ask once; committed and pushed

The owner asked whether the download button should say "download", for the queue's marks
in colour (green done, yellow while transcribing, grey waiting, "or a better
suggestion"), for a "3/5" count somewhere, for destructive buttons in a light red that
ask once before deleting, and to commit and push everything so far.

- **Committed and pushed first.** `main` was 5 commits behind GitHub (another session's
  ffmpeg check, Python 3.13 pin and notes). The day's work went in as one commit, rebased
  onto them; the only conflict was this file (the test count, and both sides' new
  journal entries, kept newest first). 425 tests passed with and without ffmpeg after
  the rebase; pushed as `8e9729c`. The `.venv` was already on 3.13, so the pin changes
  nothing here.
- **Downloads:** **Download transcript (.txt)** / **Download subtitles (.srt)**, in the
  result and in History.
- **Queue:** Streamlit badges rather than coloured icons — the colour follows the theme
  and the name stays plain; *next* takes the primary colour, a better fit than grey for
  the file Start sends first. **2 / 5 done** heads the list, **File 3 of 5** stands under
  Start (§3 UI / flow, the queue bullet).
- **Deletes:** History's Delete and Clean temporary files are tinted red and ask once,
  Cancel first (§3, new bullet).
- Checked: ruff; 428 tests (3 new: each question, and the count after a failed file)
  with and without ffmpeg; live on scratch folders (port 8598) with three 25-second
  clips on the Local engine: 0 / 3 → 2 / 3 → 3 / 3 done, yellow *transcribing* then green
  *done*, "File 3 of 3. The last one in the queue." under Start, the delete question in the dark theme, a confirmed
  delete removing the row; the computed red switched from #c92a2a to #ff8a8a with the
  theme. `.claude/launch.json` was changed for the check and restored.

### 2026-11-04 (part 2) — The on-screen option first, and batched local decoding as a box

The owner asked for "Describe what's on screen" above "Include timestamps & generate
subtitles (.srt)", and for batched decoding as a third option, off by default.
`render_engine_options` now draws only the engine and the model; `render_output_options`
draws the subtitle box or the cross-check, then the new box, and is called after
`render_visual_options`, so on a video the screen option comes first (a test fails with
the old order).

Batched decoding was measured again first, with the app's own settings (`base`, int8,
default threads, `vad_filter=True`), on the 1:47 synthetic clip and on a 14:17 clip made
of it eight times:

| mode | 1:47 | 14:17 | words | segments |
|---|---|---|---|---|
| plain (as before) | 6.3 s | 62.4 s | all | sentences, up to 6 s |
| batched, no timestamps | 4.6 s | — | all | whole pieces, up to 39 s |
| batched, timestamps kept | 5.1 s | 39.5 s | 197 of 203; 1,551 of 1,624 | up to 11 s |
| batched, word times | 5.1 s | 36.8 s | all, each timed | split by the app |

The 1.5× of 2026-11-03 compared batched decoding with a plain run *without* the silence
filter; with it, the short clip gains only 1.24× (its four pieces do not fill one batch
of 8) and the long one 1.70×. Keeping the pieces' own timestamps left out a whole
sentence at a piece's end ("I can take the history page", at 1:10.8), so the box uses
word times and splits the pieces itself (§3 Offline engine). Code: `LOCAL_BATCH_SIZE` in
`config.py`; `_batched_pipeline`, `_split_by_words` and a `batched` flag on
`transcribe_local` and `_local_entries` (`verify_batched` on `transcribe_openai`) in
`transcribe.py`; `run_transcription` and `_run_pipeline` pass it on and record
`local_batched` in the row's usage. 8 new tests (418, also without ffmpeg); README
(features, usage step 2, offline mode). Not measured: Serbian speech, real meetings,
other models — hence off by default. For the owner's own try, three synthetic test
videos (English speech by two Windows voices, slides, a diagram and code; 1:44, 2:34
and 11:12) were put in `C:\Users\MarkoA\Videos\video-to-text-probe\`. On the first,
`base` wrote "Dragana Petrovik" twice in a plain run, and "Petrovik" then "Petrovic" in
a batched one: the trade-off the box's help names.

### 2026-11-04 — The theme choice is back in the menu

The owner asked why the page offered no light theme. `client.toolbarMode = "minimal"`,
set on 2026-10-30 to drop the Deploy button, hides the whole menu at the top right when
nothing else adds an item to it (Streamlit 1.56's own description of the option), so the
System / Light / Dark choice went with it, although §3 said it kept working. The page
followed whatever the browser reported, with no way to change it from the app.
`"viewer"` hides only the developer items (Deploy, Rerun, Clear cache) and keeps the
menu. Tried on a scratch instance (port 8598, scratch `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR`):
the menu showed System / Light / Dark, Print and Record screen, no Deploy, and Light
switched the page to the light theme with its indigo accent. `config.toml` changed and
commented, §3 and §4 corrected, and a test fails if the mode goes back to `"minimal"`
(410 tests). A running app picks the change up only after a restart, since Streamlit
reads `config.toml` when it starts.

### 2026-11-03 — Python pinned to 3.13; a missing ffmpeg is named, and the README gives one command for it

The owner asked which Python the app uses (3.12 or newer; 3.13.7 on this computer, an
interpreter uv downloaded, not the system 3.12; nothing pinned it) and whether the README
lets an AI install ffmpeg on Windows by itself. Not quite: the Windows steps were clicks
through a download page and the Environment Variables dialog, with no command, and a
missing ffmpeg showed only "[WinError 2] The system cannot find the file specified"
(reproduced with ffmpeg taken off PATH). On "Da, uradi": `.python-version` pins 3.13; the
page names missing programs at the top with the winget command and the restart; the
README puts `winget install --id Gyan.FFmpeg.Essentials -e` first, checks `ffprobe` too
and says to restart the app; troubleshooting quotes the new message (§3 Distribution /
running, both 2026-11-03 bullets). The owner's app was running from this checkout, so the
change was made and tested in a copy and moved in when finished. Checked: ruff; 372 tests
(7 new) with and without ffmpeg on PATH; the new tests fail with `to_wav` calling
`ffmpeg.run` directly and with the page warning removed; UV_PYTHON overriding the pin;
what `uv run` and `uv run --no-sync` do with a `.venv` on 3.12. The owner then asked
whether the pin forces everyone onto 3.13: only uv users, as a default (uv downloads it
if missing; pip ignores the file; `--python 3.12` or `uv python pin` overrides it). The
alternative offered, no pin and `requires-python = ">=3.12,<3.14"`, was declined: "Zadrži
i komituj". Committed in three parts (feat, build, docs); not pushed.

### 2026-11-03 (part 3) — How fast local Whisper can go on the owner's laptop

Asked how local Whisper works, whether its speed comes from the GPU or the CPU, how slow
the biggest models would be here, and whether running several processes over the cores
would help. Measured rather than guessed where it was cheap:

- **The laptop:** Intel Core 7 150U (2 performance + 8 efficient cores, 12 threads, a
  15 W part), 32 GB RAM, Intel integrated graphics only — no NVIDIA, so no CUDA
  (`ctranslate2.get_cuda_device_count()` is 0); CTranslate2 cannot use an Intel iGPU.
  Every local run is CPU, `int8`, and the app leaves `cpu_threads` at faster-whisper's
  default of 4.
- **How it works:** log-mel spectrogram → 30 s windows → the encoder reads a window once
  (fixed cost) → the decoder writes token by token, each depending on the last (the
  bulk of the time, inherently serial); faster-whisper is the same model run by
  CTranslate2 with 8-bit weights and silence skipped.
- **Threads:** `base` on the 1:47 synthetic clip — 4 threads 10.3 s (10.4× real time),
  10 threads 10.0 s (10.7×), 12 threads 11.0 s (9.8×). The matmuls are already
  multi-threaded; the limit is memory bandwidth and the chip's power budget, not cores.
  Several processes over pieces of a file hit the same limit, load the model N times
  and lose the previous window's context, so that was advised against.
- **Batched decoding:** `BatchedInferencePipeline(batch_size=8)` with 10 threads — 6.8 s
  (15.8×), the same 203 words. The one real speed-up available; offered as a P2 item.
- **Estimates for a 52-minute recording** (anchored on the measured `small` 3.9× and
  `base` 8–10×, scaled by model size — a rough order): tiny 3–4 min, base 5–7, small 13
  (measured), medium 35–50, large-v3-turbo 20–35, large-v3 75–100; turbo is the biggest
  model worth running here (large-v3's encoder with a 4-layer decoder, close to its
  quality). An NVIDIA GPU would make even large-v3 5–20× real time.

Nothing changed in the code; the benchmark script and clip live in the session's
scratchpad. Documented at the owner's request before a context compaction.

### 2026-11-03 (part 2) — Several uploads, one after another

The owner asked whether several videos could be uploaded and transcribed in a queue,
one by one — "parallel is too much, one at a time is enough, what do you think?". Agreed,
for the reasons in §3 (one script per session, Stop ends it, per-file checkpoints and
cost, no gain from two API or CPU runs at once), and built in `app.py` only: the
uploader takes several files; the page works on the first not yet transcribed and lists
the rest with where each stands; the job that finishes a file requests the next file's
job before its rerun, so each file gets the same locked page, run, notices and History
row as a single upload — the settings are read from the locked widgets each time. A
failed file stops the queue with its error and a note of what still waits; Start retries
it and goes on; a stop reports the waiting files too; the files got through are reported
once the queue ends; "Clean temporary files" forgets the queue with the uploader. Five
AppTest tests (three in order and saved, a failure stops and Start resumes, a file added
later is next, a stopped queue names what waits, clean-up forgets it); 409 tests pass
with and without ffmpeg; ruff clean. README: a feature bullet and the queue in usage
steps 1 and 3. Checked live too, on scratch folders (`DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR`
under the session's scratchpad, port 8599) with the Local engine (`base`) and three
short WAVs cut from the synthetic speech: the list under the uploader showed "this one
next / waiting", then "transcribing now", then three "done, in History"; one Start gave
three runs (19 s, 5 s, 3 s), three History rows with the right texts, the last file's
result on the page and the "Transcribed before this file" note; `app.log` has one
"Local pass" line per file. Left uncommitted with the rest of the day's work (§5). Not done: a
multi-pick for the folder source, and the same-name case (two uploads named alike in one
queue overwrite each other's working copy — each is transcribed from its own bytes in
turn, and History keeps each text, so only the `uploads/` copy is lost).

### 2026-11-03 — A silently incomplete chunk made visible, and a local cross-check

Two paid gpt-4o-transcribe runs over a 52:10 presentation each came back incomplete with
no error: run 1 lost nearly all of chunk 08, both lost 2:16 inside chunk 09, and the
`(~M:SS)` stamps bent by up to a minute around the hole. A local faster-whisper pass and
a words-per-minute comparison per chunk found it, and the owner's hackathon script merged
the API text with the local pass's times; the app's own traces could not have (console
logging, checkpoints discarded on success, run totals only). Implemented in one pass, as
asked, and left uncommitted for review:

1. **Log file** — `logger.enable_file_log()`: `data/logs/app.log`, 5 MB × 5, `LOG_DIR`
   in `.env`; keys blanked by the formatter. Enabled in `main()`, never on import.
2. **One line per answered part** in `_transcribe_span` (bounds, MP3 size, request
   seconds and id, tokens, chars, words, words/min, flags), the chunk plan once per run,
   reused parts, and the local engine's pass. The request id is `result._request_id`
   (SDK 1.75 sets it from `x-request-id`).
3. **Thin-chunk guard** beside the cap guard: under 50 % of the running median → split
   once through the same path; a thin half is kept and marked `⚠️`. Silent below a
   40 words/min median and for the first chunk. Constants in `config.py` with the
   measured numbers.
4. **Per-chunk records** in `usage_json["transcription"]["chunks"]` (no migration) and a
   warning under the result and in History (`transcribe.describe_flagged`); the raw
   answers copied to `data/runs/<row id>/` before the discard (`checkpoints.keep_run`),
   deleted with the row. Keeping the checkpoints instead was rejected: the resume logic
   would reuse them silently and count their cost twice (§3).
5. **Verify with local Whisper** — `align.py` (the hackathon `merge.py` ported, with
   `\w` instead of `[a-z0-9']`, regions instead of raw opcodes for gaps, the paragraph's
   first trustworthy match instead of its longest, and no filler trimming or name
   fixes), `transcribe.build_verified_transcript`, `_local_entries` shared with the
   local engine, a checkbox for gpt-4o-transcribe runs when the backend is installed,
   `base` by default; the figures in the transcript header, under the result, in the
   cost caption and in History; a failed pass only warns. README notes that whisper-1
   returns exact segment times natively.

Checked: ruff, 404 tests with and without ffmpeg (39 new: the guard, the records, the
log lines and file, the kept parts, the alignment on synthetic transcripts, the History
warning, the checkbox and the pass-through to the pipeline), and the cross-check live
with the real `base` model on 1:47 of synthetic speech (§3: every paragraph re-timed to
the spoken line, the missing 39-word line added at the right place, 13 s). Two things
the synthetic check taught: a chance match of common words inside a missing stretch
split it below the 25-word threshold until gaps were computed over whole regions
between long matches, and `base` punctuates nothing on this audio, so added paragraphs
also break at a segment that starts with a capital. Not checked: a real OpenAI run
(costs money, the owner's call — §5). Asked afterwards whether the log should be JSON
for a possible OpenTelemetry later: no, kept as text (§3, the log-file decision). The
pinned taskbar and Desktop shortcuts were checked to point at `C:\Work\video-to-text`
(`uv.exe run streamlit run app.py`), and no app instance was running, so the next
start from the icon runs the new code; no new dependency, no database migration.

### 2026-10-30 (part 4) — A card per step

Asked whether red becoming blue was the only difference, the answer was no, but that the
theme leaves the page's structure as it was; the owner then said to go ahead with the
layout ("okej kreni sada to sledeće"). `render_transcribe_tab` now draws three bordered
cards on the left (Recording, Audio, Transcription — Start and Stop in one row, the
progress under them) and the result in a card on the right, at 5:6 instead of 2:3
(§3 UI / flow). The first screenshots showed the two downloads wrapping onto two rows in
the result card, so they became **Transcript (.txt)** and **Subtitles (.srt)** (also in
History, `shoot.mjs` and the README). `_render_retitle` lost its message to
`_render_retitle_message`, so History's row of buttons holds only buttons. Checked: ruff,
365 tests (also without ffmpeg), screenshots of the demo instance in the light and the dark
theme; the README screenshots and the demo GIF were retaken. Left uncommitted that evening,
so the owner's other computer still showed red after a pull; committed with part 3 on
2026-11-03 on "komituj i pušuj" (a `feat(ui)` commit for the code, tests and screenshot
tool, a `docs` commit for README, screenshots and this file), after ruff and 365 tests
without ffmpeg passed again. The README's last emoji label (🧹 Working files) went with it.

### 2026-10-30 (part 3) — A calmer look: a theme and Material icons

The owner found the Streamlit UI "a bit ugly" and asked whether React was worth it, given
two services and two ports. Answer given: no two ports in use (FastAPI can serve the built
React bundle), but a rewrite of the whole UI; first a theme, and NiceGUI before React if
that is not enough. On "Probaj temu": `.streamlit/config.toml` got a theme (§3 UI / flow)
and `toolbarMode = "minimal"`; `app.py`'s headings, tabs, captions and buttons swapped their
emoji for Material icons; the waveform's kept stretch went from Streamlit red to the
indigo; the Browse column went from 2:1 to 5:3, because "Browse…" with its icon wrapped
onto two lines; the History timer went back into the label after the first screenshots
showed the expander's `icon=` replacing its arrow. Tests that read labels (`Load it again`,
`Make a title`, `Delete`, the cost and title captions) and the waveform colour follow the
new text. Checked: ruff, 365 tests (also without ffmpeg, as CI runs them), and
screenshots of a demo instance (`run.ps1`, scratch folders) in the light and the dark
theme. The README screenshots and the demo GIF were retaken with the new look. Committed
with part 4 (see there).

### 2026-10-30 (part 2) — The repo moved into the owner's workspace folder

The owner keeps each project as a workspace folder with the repo inside and opens Claude
sessions from the workspace, so the repo moved from `C:\Work\video-to-text` to
`C:\Work\Video-to-text-doc\video-to-text`, next to the owner's notes. A one-off script
outside the repo renamed the folder (same disk, so all or nothing), then: reinstalled the
locked packages from uv's cache (`uv sync --frozen --reinstall --extra local`), because the
`.venv\Scripts\*.exe` launchers hold the old python path; fixed the path in the `activate`
scripts; ran `create-shortcut.ps1` again; and pointed the pinned taskbar copy (its own
`.lnk`, which Windows does not update) at the new folder and icon. The first try was
refused and moved nothing: an idle shell in the previous Claude session's terminal panel
still had its current folder in the old repo (found by reading each process's current
folder); it went through once that shell was closed. Checked after the move: no old path
in tracked files or the venv's text scripts; ruff clean; 365 tests without ffmpeg; the app,
started from the moved `.venv` on a test port with scratch `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR`,
rendered with no exception. Unchanged: history rows keep the old `audio_path` (the column
is never read), and interrupted runs still resume (`checkpoint_dir` is keyed by the
recording's SHA-256 and the model; `temp/` moved with the repo). Claude's memory for the
project is keyed by folder, so it was copied to the workspace's key; sessions started in
the old folder cannot be resumed. Committed and pushed the same day (docs only).

### 2026-10-30 — The Desktop shortcut can be pinned to the taskbar; Streamlit 1.66 assessed

The owner could pin a shortcut to a Python script (its target is `python.exe`) but not
the app's: its target was `scripts\run.bat`, and Windows hides *Pin to taskbar* for
shortcuts to batch files. `create-shortcut.ps1` now points the shortcut at `uv.exe` with
`run streamlit run app.py` (the command `run.bat` runs), same icon, minimised console;
the owner's shortcut was made again with it and read back (target, arguments, folder,
icon), and the command checked with `uv run --no-sync streamlit --version` without
starting a second app. The old shortcut also carried a leftover argument
(`"…\run.vbs"`, ignored by `run.bat`); gone with the new one. Reasons for `uv.exe` over
`cmd /c run.bat`: §3 Distribution. Pinning itself is the owner's click (Windows 11 has
no supported way to pin from a script). Committed as 828a7c1 (`fix(scripts)`) after
18d50e1 (the screenshots, 2026-10-21 entry) and pushed on the owner's "komituj i
pušuj"; CI run 41048965096 green (3.12, 3.13, offline engine), 365 tests locally with
and without ffmpeg.

**Streamlit 1.65 (2026-10-02) and 1.66 (2026-10-14) assessed** (asked by the owner, from
the release notes; the app was not run on them). Nothing the app calls was removed or
changed behaviour in a way that hurts it. Of use: Ctrl+C / SIGTERM stop a server whose
script is stuck (1.65); `on_change="ignore"` for checkbox, radio, text_area and
file_uploader (1.65; small — controls are locked during a run anyway); a keyed widget that
first appears after a Session State write shows the stored value (1.65 — what the trim
slider already relies on); AppTest for forms and progress (1.66). To watch: 1.66 adds
`<main>`/`<nav>` landmarks (CSS like `section[data-testid="stMain"]` must drop the tag;
ours and the screenshot tool use attribute selectors only), the sidebar's buttons expose
`aria-expanded` (state in `data-collapsed`), and `httptools` is optional. The real reason
to move is still tornado's CVEs (gone since 1.57); the September costs stand (~0.5 s
slower first load, smaller widget fonts, `wrap=True`). Verdict: no urgency; when done, go
straight to 1.66 — §5 P4.

### 2026-10-21 — README screenshots retaken, and the tool that takes them

The owner asked whether the README needed updating after the recent work. Its text did
not (every feature since the last check was already described); the three screenshots
did — unchanged since 2026-05-31, they showed none of the folder source, the trim slider
and picture of the sound, the cost and run time, the AI titles or the working-files
sidebar. Retaken on the owner's "uradi".

**How.** No real recording could be shown (client meetings), so everything is made up:
Windows text-to-speech (Zira and David) reads a 1:36 sprint-planning dialogue, room
noise runs on to 9:25 under a "Meeting ended" slide, and four files of silence give the
folder list lengths and dates. A copy of the app's tracked files (no `.env`, so no key)
ran on port 8597 with its own data, temp and upload folders and OpenAI pointed nowhere;
puppeteer opened the recording list, moved the slider's right end to 1:40 and ran the
**Local `base`** engine (11–26 s), and the history got four made-up older rows (OpenAI
and local, with titles and costs) next to that real run. The folder field shows
`C:\Users\you\Videos` — a label drawn over the field's text, since the demo folder is a
long temp path; the README says the content is made up.

**Kept as a tool**, since the screenshots go stale with every UI change:
`scripts/dev/readme-screenshots/` — `run.ps1` (one command; ~100 s for the screenshots
alone, verified from an empty folder), `demo.py` (recordings, app copy, preferences, history rows, crop;
refuses a data folder inside the repo), `shoot.mjs` and a README. Findings on the way,
all handled in the scripts: the folder list dates a recording by its **creation** time
(`st_birthtime`), not the save time; the first select box on the page is the sidebar's
title model, not the recording list; a Page Down can be lost while the page reruns, so
the slider is read back and corrected; Streamlit scrolls inside its own container, so
the page is captured by making the window as tall as the content; Windows PowerShell 5.1
turns a program's stderr into a terminating error when output is captured.

**Seen in the new screenshot:** the trim caption says "1:40 of 9:26" while the player
and the list say 9:25 — §5 P4.

**Then a demo GIF** (the owner asked about HyperFrames for a video turned into a GIF;
recommendation taken: a real run first, HyperFrames maybe later — §3 Code and process).
`shoot.mjs video` repeats the transcribe flow with the real mouse in a 1200×760 window
with the sidebar folded, draws a pointer and a click ring (headless Chrome has none) and
saves screenshots about every 0.1 s with their times; `demo.py gif` joins them 1.6×
faster, squeezes the waits (preparing the recording, redraws, the 10–24 s run) and keeps
the pauses to read at real speed: `docs/screenshots/demo.gif`, 960 px, 12 fps, ~27 s,
~1 MB, at the top of the README with a line saying it is made up and sped up. Found on
the way: puppeteer's `page.screencast` froze at the first frame after Start (Chrome
stopped sending frames; the recorder repeated the last one, so the file ran 70 s for 60
s of work); the page jumps to the top when Start is pressed, so the script scrolls to the
progress; React writes the real folder path back on every rerun, so the short path is a
label drawn over the field, not a replaced value. `run.ps1` gained `-NoVideo` and `-Keep`
and stops a demo instance it left running; a full run from an empty folder: 159 s.

Committed as 18d50e1 (`docs`, with the tool) and pushed on the owner's "komituj i
pušuj", 2026-10-30; CI green.

### 2026-10-20 (part 2) — A picture of the sound, and a slider to leave part of it out

The owner's request, from the Audio step: show the sound, and let the start or the end
of a recording be left out of what goes to OpenAI — a recording left running for two
hours after the meeting costs tokens for nothing. A prototype in the scratchpad settled
the design first (a 75-minute synthetic WAV: pydub reads it in 0.1 s and 2,000 RMS
buckets take 0.13 s; a time slider formatted `H:mm:ss`; `st.audio(start_time,
end_time)`), the owner saw it and said "kreni". Decision and reasons in §3 (UI / flow).

- **`waveform.py`** (new): `loudness(path, buckets)` — the app's own WAV read as it
  is, anything else through one ffmpeg conversion — and `picture(levels, kept)`.
- **`transcribe.py`**: `span` on both engines; chunk boundaries inside the stretch,
  with the pause search stopping at its end; the checkpoint folder per stretch, with
  parts of the whole recording or another stretch borrowed when their boundaries match
  (`_saved_elsewhere`); the first line `⏭️ Transcribed 10:00–1:00:07 of the recording;
  the rest was left out.`; `audio_seconds` of the stretch, also for a partial run. The
  local engine cuts the stretch out with `audio.to_wav(start, duration)` and offsets
  the segments.
- **`frames.clip_scan`**: the frames and length of the stretch, for the caption and
  the run alike (the whole video is still scanned once).
- **`app.py`**: `render_audio` — the slider (its key carries the recording's id), the
  picture, the player playing the stretch, the caption ("**0:00 – 1:06:40** is sent:
  1:06:40 of 1:15:00; 8:20 left out — not sent, not paid for"), "Whole recording"; the
  ceiling and the stored-scan count over the stretch; the resume hint per stretch;
  `span` in the job's params and in the run's cost (and so in the history row); Start
  held back while less than a second is left.
- **Review** (one agent over the diff, with probes outside the repo): five findings,
  all taken. The regression test for the bounded pause search passed with the bug put
  back — the tail merge already absorbed a cut past the end, so the bound is a
  refinement, and the test now checks what it really changes (a pause inside the
  stretch wins over silence just past it); saved parts were kept apart from a stretch
  starting at the same place, so a run stopped at part 9 and restarted with the tail
  left out would have paid for 45 minutes again (now borrowed, see §3); a one-second
  stretch at the rounded-up end could hold less than a second of audio (Start is held
  back); a recording a hair under a day long raised `ValueError` from `time(24, 0, 0)`
  (no slider from a day up); and the texts put the picture under the player (it is under
  the slider).
- **Tests: see §4** — the picture and its colours, the loudness of a square-wave WAV
  written without ffmpeg (a `wav_file` fixture in conftest), a stretch's chunks and the
  pause search that stops at its end, parts borrowed across stretches (and not across
  different starts), the empty stretch, the partial stretch, the local cut and offset,
  the clipped scan, the ceiling and the stored scan over a stretch, and the page: the
  slider over the whole length, the run getting `span=(1, 4)` and the history row
  recording it, the reset button, a new recording starting whole, ends together and a
  fraction of a second holding Start back, a day-long recording getting no slider, an
  unreadable recording getting no slider, the hint for parts that fit a stretch.
- **Live**, on the isolated instance (port 8597, scratch folders, `OPENAI_BASE_URL`
  pointing nowhere): the 75-minute WAV from the folder list draws its picture (an hour
  of speech, a quiet quarter hour) at once; Page Down moves an end ten seconds a press;
  the caption and "Whole recording" follow. Local `base` on 0:45–2:00 of a two-minute
  Windows text-to-speech recording (sentences at 0:00, 1:00 and 1:30) finished in 3 s:
  the transcript starts with the note and `(0:59) The second sentence…`, the first
  sentence is absent, the cut WAV is gone from `temp/`, and the history row holds
  `"span": [45, 120]`. In the browser pane the slider's thumbs could not be dragged by
  coordinates (the pane scales the viewport); clicking a thumb and using the keys works.
- Committed as 7f1ce76 (`feat`) plus a `docs` commit, and pushed on the owner's
  "komituj i pušuj"; CI result in the next entry if it is not green.

### 2026-10-20 — Status: cleanup works, credit topped up, daily use

Checked as totals only (read-only history, file counts and sizes): the app has been in
daily use since 2026-10-05 — 41 OpenAI runs to 2026-10-20 for $2.41, none with an AI
title (the setting is off). On 2026-10-14 a run stopped with "OpenAI credit exhausted";
after the owner topped up, runs went through again from 2026-10-14/15. The one-day
cleanup works: no working copy older than 2026-10-19 15:15 was left, and `uploads/`
was down from 2.67 GB to 894 MB. Uploads are still in use alongside the folder source
(six recent files in `uploads/`, which the folder source never writes to). The live
checks in §5 remain the owner's.

### 2026-10-03 (part 4) — CI red after the push: no ffprobe there

CI failed on `9b4e622` (both test jobs): three tests raised `FileNotFoundError:
'ffprobe'`. `frames.video_duration` caught only `ffmpeg.Error`, not the `OSError` of a
missing program. Until today the caption without a scan was reached only when a scan
had failed or a job ran; now it is drawn as soon as on-screen context is ticked, and
asks for the video's length. Locally ffprobe is on PATH and returns an error for the
test's fake video, so all tests passed here — and a machine without ffmpeg would
have shown the same exception on the page.

Fixed: `video_duration` returns 0.0 when ffprobe cannot run (as the new
`video_frame_size` and `recordings.duration` already did), with a test that fails when
the fix is undone. Reproduced and checked by running the suite with ffmpeg removed
from PATH: 3 failed before, 335 passed after (and 335 with ffmpeg). Committed and pushed
on 2026-10-09, when the owner said so (a fix commit and a docs commit).

**Lesson:** CI has no ffmpeg, this machine does, so a missing-program branch is only
exercised by CI. Before pushing, run the tests once without ffmpeg on PATH (command in
`CLAUDE.md`).

### 2026-10-03 (part 3) — No wait for the screenshot slider

The owner disliked the spinner after ticking "Describe what's on screen" (the scan,
about a minute and a half per hour of video, before the slider appeared) and asked why
the rough estimate was so far off. Explained: the run describes distinct screens, not
one per interval (231 estimated vs 10 described on a static 115-minute meeting). Two
proposals followed — a quick count from keyframes only (measured on a synthetic
5-minute 1080p MKV: 0.9 s against 8.5 s for the full scan), and, after the owner
noted that a maximum is always known, simply showing that maximum. The owner chose the
second ("uradi ovako"), and asked what the slider really sets (how often the screen
is looked at; repeats are not sent).

- Ticking the box no longer scans; the run does (its spinner now says how long that
  takes). The caption: at most one per look, plus what faster changes can add up to
  the cap, "usually far fewer", the exact number during the run. A binding cap is
  stated with the number one look per interval would give.
- The tick-time scan's failure memory (`scan_failures`, "untick and tick to try
  again") went with it: a failed scan is now a warning of the run.
- Live, two prices in one caption lost their `$` (Markdown read the text between as a
  formula); now escaped, with a test.

Verified: 327 tests (the scan-on-tick tests became "no scan on tick" and "the run never
describes more than the ceiling"; a stored scan still gives the exact count during a
job); 6 of 6 changes undone in a copy of the repo were caught. Isolated instance with a
synthetic 1:01:40 video in headless Chrome: the slider appeared 0.4 s after the tick
(it used to take the scan), no scan folder was created, and the caption read "At most
**124** screenshots (up to $0.07) … up to 300 (up to $0.18) …".

Then, at the owner's request, the sidebar's caption was cut to the size alone
("**24.6 MB** in use."); what the button deletes and the one-day rule moved into its
help.

Before the commit a reviewer subagent read the whole diff (isolated, in a copy). It
found one real bug and four smaller ones, all fixed, each with a test that fails when
its fix is undone (5 of 5, in a copy of the repo):
- A recording picked from a list drawn before its length appeared lost the choice on
  the next click (Start): only the chosen entry's text was remembered. Now every
  entry drawn is.
- "Up to $X" assumed Full HD frames; frames are described at full size, so a 4K screen
  costs about 3.4 times that. The caption now uses the video's own frame size.
- A folder of over 1,024 recordings defeated the length cache and re-read every file
  on each click (about 25 s for 1,500); only the newest 200 get a length now.
- A prepared video that states no length was told its count "appears once it has
  been prepared"; it now says the file does not say how long it is.
- The sidebar's size was one click behind (drawn before the page prepared a WAV); it
  is drawn after the page now.
The docs said a failed scan was remembered until the box is unticked (that went with
the scan on tick) and quoted the owner's cap of 300 as the README example; both
corrected. 334 tests. Committed and pushed: one feat and one docs commit.

### 2026-10-03 (part 2) — Recording lengths in the folder list; clean-up in the sidebar

The owner asked for each recording's length in the folder list, and for "Clean temporary
files" to move to the sidebar (the proposal of 2026-09-30).

- **Length first in each entry** (`47:12 · name · creation time`), read by ffprobe,
  eight files at once, each once per version. Measured: 0.13 s a file; an MKV still
  being recorded gives `N/A`, so its length appears when the recorder finishes it.
- That makes the chosen entry change once, and §3 said a changed entry loses the choice.
  An AppTest probe kept it, so it was checked in a real browser: the browser keeps the
  old text, the first click still works, the second loses the choice. Fixed by sending
  the value again when the chosen entry's text changes; the test sends the held text
  itself, since AppTest re-sends values in their new wording.
- **🧹 Working files** at the bottom of the sidebar: the space `temp/` and `uploads/`
  take (what the button would delete) and the button, renamed "Clean temporary files"
  without the broom, which the section title now carries. Its message shows there too.

Verified: 326 tests (9 new); 8 of 8 changes undone in a copy of the repo were caught
(choice not sent again, length at the end or missing, button left out, length read on
every click, `N/A` taken as a length, history counted, a folder named twice counted
twice). Isolated instance (port 8597, scratch folders, synthetic recordings) in headless
Chrome: lengths `0:47`, `1:01:40`, `2:00` and none for a recording in progress; that
recording chosen, finished with `q`, then three reruns — entry `0:09 · …`, still chosen,
with the existing "changed on disk" warning; the sidebar said 25.0 MB, then "Empty"
after the button, and the pick was cleared. No page errors.

Also asked: why ticking "Describe what's on screen" spins before the slider appears.
Answered (the one-pass scan, about 1.5 min per hour of video, reused by the run) with
a proposal in §5; nothing changed yet.

### 2026-10-03 — Last review, two fixes, commit

Status first: 314 tests passed and ruff was clean on the uncommitted work; the owner's
app was not running, and its last run (2026-09-30 16:32) predates the cleanup, so
`uploads/` still held 2.67 GB and `temp/` 880 MB.

On "komituj i pušuj", the parts no review had seen yet — Stop, Browse… and the cleanup —
went to one reviewer subagent first (isolated, no real data, no file window). No serious
bug; three low-probability ones, two fixed before the commit:
- A Browse click handled in the same moment as Start opened the file window in the
  job's own run, blocking the job; and one overtaken by a switch to Upload came back
  later. The pending click is now dropped on every run and acted on only while nothing
  runs.
- An upload is saved a little before its WAV, so the one-day cleanup can delete the
  video and keep the WAV; the page did not prepare it again (on-screen context would
  then fail with a warning). `prepare_audio` now also checks the video's copy.
- Left, recorded in §5 P4: a Stop in the milliseconds right after the history row is
  saved gives a misleading "start from the beginning" notice.

317 tests (3 new); the three new tests each failed with their fix undone (in a copy of
the repo). Committed as one feat and one docs commit — see §5.

Done on 2026-09-29/30, in order (details in the entries below and in §3): the AI
title keeps to the transcript's script and can be (re)made from History; recordings
can be picked from a folder on this computer (no upload, no memory copy), with an
adversarial review whose nine findings were fixed; a visible ⏹ Stop button; 📂 Browse…
in Windows' own file window; working copies older than a day deleted when the page is
opened (transcripts kept for now).

### 2026-09-30 (part 3) — Working copies clear themselves after a day

The owner found `uploads/` full of recordings back to 2026-09-14 and asked for automatic
deletion. Two options were proposed — delete the previous file's copies when a new one
is chosen, and delete copies over a day old when the page is opened; the owner chose
the second alone, without transcripts ("uradi tako, samo nemoj i za .txt, to ćemo
kasnije, zapiši to kao odluku"). My first wording said the existing cleanup "already
works this way", which the owner rightly questioned: it only ever covered scratch
folders (24 h) and saved parts (14 days), never `uploads/` or the WAVs. Decision and
safety rules in §3 Data; the transcripts are an open item in §5.

Verified: 314 tests (6 new: what is deleted and kept, a run in progress, the history
sharing the uploads folder, a file held open, once per opened page, a page that
outlived its copy preparing it again and transcribing); 9 of 9 bugs put back were
caught, in a copy of the repo; two extractions of the same video gave the same
checkpoint digest (so resuming after a cleanup pays nothing again). Sizes on the
owner's machine were read only as totals: the first page opened will free about 1.9 GB.
The owner's app (two instances, started 15:22 and 16:24) runs from this checkout and
picks the change up on its next rerun.

### 2026-09-30 (part 2) — 📂 Browse… for recordings in any folder

The owner keeps recordings in different folders and did not want to paste paths
("kreni, slažem se sa predlogom"). The button opens Windows' own *Open* window from a
child process; decisions in §3 UI.

Verified:
- 308 tests: the page (a chosen file is picked and its folder kept, the next window
  opens there, cancel changes nothing, an error or a busy window says why, a non-media
  file is refused) and the helper against a fake `subprocess.run` (arguments, UTF-8,
  a failed or timed-out window, one window at a time).
- 12 of 12 bugs put back were caught, in a copy of the repo (`scratchpad/mutcopy`).
- The real window, without sending a keystroke: opened from a script, found by its
  title — shown after 0.7 s, 960×540, topmost, not foreground — and closed with
  `WM_CLOSE` (what Cancel does), which returned "nothing chosen". End to end: headless
  Chrome clicked Browse… on an isolated instance, the page showed "Choose the recording
  in the window that opened…", the server's window appeared, was closed the same way,
  and the page came back without a warning. Choosing a real file is left to the owner.
- Pitfall: stopping the isolated instance with `CommandLine -match '8597'` also killed
  one of the owner's Edge processes, whose arguments happened to contain those digits
  (one tab or extension will have crashed; a reload brings it back). Test servers are
  now stopped by process name (python/uv/streamlit) and the exact `--server.port 8597`.

### 2026-09-30 — A visible Stop button

The owner asked for it after the proposal of 2026-09-29 ("uradi sada dugme stop").
"⏹ Stop" under Start, enabled only while this run owns the job, with a caption; the
decision and both rerun paths are in §3 UI.

Before writing it, Streamlit 1.56 was read for how a click during a run is handled:
`ScriptControlException` is a `BaseException` (so the app's `except Exception` around
the job does not swallow it), every forward message and **every session-state access**
is a stop point, and a rerun without fast reruns loops in the same thread. That last
point would have restarted the job, hence `stop_requested` in `_settle_job`. The live
check then showed that the default `runner.fastReruns` takes the other path (a new
thread, the existing watchdog).

Verified:
- 299 tests. The main one presses Stop from inside a fake pipeline the way a browser's
  click arrives — a rerun request with the page's widget states and the Stop trigger
  (Streamlit internals, since AppTest cannot click during a run) — and checks that the
  job ran once. Others cover the button being the only enabled control, a click after
  the run changing nothing, the fast-reruns path, a Stop during the title (parts kept,
  the next Start saves one row), and a Stop between the row and the discard.
- The mutation check ran in a **copy** of the repo (`scratchpad/mutcopy`, the main
  venv's Python), not in the owner's checkout (lesson of 2026-09-29): 9 of 9 bugs
  caught. The first run missed one — the simulated click re-sent the Start button's
  trigger from the same run, which a browser never does, so the job was re-requested
  and the restart bug hidden; the helper now drops earlier triggers.
- Live, on an isolated instance with a fake OpenAI server that takes 4 s per part and a
  16-minute synthetic call (4 parts). Stop clicked during part 3 → part 3 finished
  and was saved, nothing more was sent, "3 part(s) are saved"; Start then sent only
  part 4 and the Result counted all four requests. Stop clicked during part 1 of a new
  run → "Stopping — waiting for the request in progress to finish…" within 1.5 s →
  "The last run was stopped before it finished. 1 part(s) are saved", again nothing
  sent after the part in flight. No errors in the log. The real history is unchanged (115 old rows by hash,
  plus the owner's own row of 2026-09-29 17:06).

### 2026-09-29 (part 3) — Titles keep to the transcript's script; recordings from a folder

The owner asked three things after their first long run (53:12, $0.17): how the
`(~M:SS)` times come about with gpt-4o-transcribe (answered: chunk start + the
paragraph's share of the chunk's characters, §2), why the AI title was Chinese, and
what the red upload error was. Both causes were measured before anything was changed:
the transcript held 30,375 letters, all Latin (a count by script, read-only), so nano
had simply switched language; the upload died in Tornado's multipart parser with
`MemoryError` while the machine had 1.1 GB of commit free (§3 UI). The owner said
"kreni" for both fixes; a visible Stop button was proposed too and waits (§5 P2).

- **Title:** the script is counted, named after the transcript, and a foreign-script
  title goes back once (§3 AI title). `make_title` now returns a list of usage records;
  `TitleError.usage_records` replaces `usage_record`. History got 🏷️ Make a title /
  New title, whose cost joins the row (`usage.add_to_cost`, `db.set_title`).
- **Folder source:** `recordings.py`, a source radio and a folder field kept in
  `preferences`, a list keyed by path with labels that do not change as a file grows,
  `prepare_audio(name, is_audio, obtain)` so both sources share one path, clean-up
  clears the pick, `ALLOW_LOCAL_FILES` to turn it off (§3 UI).

**Review.** An adversarial reviewer (a subagent, isolated folders, no network) read
the diff before any commit and confirmed nine findings by probes; all but the two-tab
race on one row's cost were fixed the same day (§3 AI title, §3 UI):
1. A new title closed the History entry and its message was never seen — Streamlit
   1.56 identifies an expander by its label too. The AppTest passed only because it
   opened the entry through `session_state`; the tests now send the expander state the
   way a browser does.
2. A folder recording still being written got a new identity on every click, wiping
   the finished transcript — now identified by its path, a change is reported with
   "↻ Load it again", and the checkpoint digests are taken when the run starts.
3. One hallucinated Chinese line in a transcript let a Chinese title through — the
   title's main script now needs a tenth of the transcript's letters.
4. `º`, `ª`, `µ`, `ＡＩ`, `ʼ` counted as scripts of their own — NFKC, and no Lm.
5. The title request ran in a callback: no progress, a page frozen for up to minutes
   (the 5-minute timeout), a double click paid twice — now a spinner in the list, a
   60 s timeout, a 2 s guard.
6. A chosen file that vanished was forgotten silently (a Start then did nothing).
7. A relative path or a bare `C:` listed the app's own folder; a path in another letter
   case lost the pick; an unreadable folder read as empty.
8. The folder source stayed on with `--server.address=0.0.0.0` — now loopback only.
9. Minor: the Result kept the old title after a new one for the same row (fixed); two
   tabs titling one row at once can lose one cost update (left as it is).

Verified: 293 tests (50 new today); each of 51 bugs put back made a test fail — the
first build's 30 (no retry, reminder missing, foreign script accepted, first answer's
cost lost, cost not added or invented for old rows, button while off or without a key,
newest file chosen at once, a folder file copied to `uploads/`, pick kept after
clean-up, pasted quotes kept, size in the label, mtime ordering, …) and the review
fixes' 21 (entry closed after a title, double click paid twice, changed recording wipes
the result, stray line accepted, NFKC dropped, relative path or app folder accepted,
digest taken after the run, network address still lists folders, …). Isolated
instances (port 8597, scratch `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR`) in the browser:
- OpenAI at a dead address: a quoted file path chose the file and its folder; the list
  held the MKV and the M4A but not a `.txt`, newest first; the MKV's audio was
  extracted with `uploads/` staying empty; a Local run finished (an empty transcript →
  "No AI title: the transcript is empty", no request); 🏷️ New title on a seeded row
  with the Chinese title warned "Cannot reach OpenAI" and left title and cost as they
  were; clean-up emptied `temp/` and left the recordings.
- OpenAI replaced by a local fake chat server (first answer Chinese, the corrected one
  English, request headers never read): "Writing a title…" showed in the entry's place,
  the entry stayed open under "… - Deployment automation and TIS subscriptions" with its
  message, the row's title part grew by 2 requests, and a JS double click sent one pair
  of requests, not two.

The real history was hashed before and after: the 115 rows are unchanged; a 116th
appeared at 17:06 — the owner's own OpenAI run (video, 75 s, $0.076) in their app on
port 8501.

Pitfalls:
- **The owner's app runs from this working tree** (started 13:41, still running), and
  Streamlit reloads changed modules on its next rerun — so the owner's 17:06 run used
  this uncommitted code, and the mutation checks, which rewrite `app.py` / `titles.py`
  for seconds at a time, could have served a planted bug to them. Mutation checks
  belong in a `git worktree`, not in the owner's checkout.
- A keyed `st.selectbox` in Streamlit 1.56 stores its value as the formatted label
  (`value_type="string_value"`), so a label that changes loses the choice (precisely:
  on the second click after the change — measured 2026-10-03, see §3); a keyed
  `st.expander` is identified by its label as well.
- `st.rerun(scope="fragment")` raises when the fragment runs as part of a full run, so
  work that changes a fragment's labels goes before they are drawn.
- A Bash heredoc mangled backslashes in Python edit scripts three times today (a `\n`
  escape became a real newline, a Windows path became a `\U` escape) — edits with
  backslashes go through the Edit or Write tool (the machine-wide lesson).

### 2026-09-29 (part 2) — Model dropdowns explain their options

The owner asked which model the Local sizes are, and for a note on the two OpenAI
models (which is newer, which costs more). The recorded costs of their 4 runs so far
(read-only aggregate) put gpt-4o-transcribe at $0.0027–0.0033 per minute — cheaper
than whisper-1's $0.006 — so the dropdown now reads "2025, more accurate · ~$0.004/min"
against "2023, exact timestamps & .srt · $0.006/min"; the local list is labelled
"Local Whisper model" with a help line. Hints were measured to fit the dropdown at
the owner's window width (§3 UI). 243 tests pass.

### 2026-09-29 — AI title for transcripts

The owner asked for a setting, chosen once, that has AI name each transcript from its
content, replacing the file name or added after it, with a choice of model, the same
key, and an Off option; after the proposal, "kreni", adding that Local runs may be
titled too. Built as `titles.py` (request, cleaning, display), a `title` column and a
`preferences` table in the history database, a sidebar section, the title's tokens in
the run cost, and History labels and download names per mode (decisions in §3 "AI
title"). 32 new tests (242 in total); 18 of 18 bugs put back were caught. Checked by
eye on an isolated instance (seeded rows, OpenAI pointed at a dead address): the
sidebar setting, the append and replace labels and the original name in the entry's
caption; the mode change was stored. The real database was not touched (hash
unchanged). The owner then ran it live and approved it (§5 "Waiting for the owner":
an English meeting got a fitting title for 1,146 → 9 tokens); at the owner's request
the title under the result is labelled "AI title:".

### 2026-09-27 (part 2) — S1, S2, S4 fixed; S3 studied and left as it is

**S1:** a frame whose JPEG the scan shares is now taken from the video again at its own
time just before it is described (`frames.pictures`); on real ffmpeg the extracted
JPEG was byte-identical to what the scan had written (80/80 frames, two synthetic
videos), 0.2–0.3 s each. **S2:** the scan selection no longer widens the interval to
fit the cap; the cap spreads the frames and the caption says so with both numbers.
**S4:** `extract_keyframes` deleted; a scan records its threshold and grid. Each fix
has a regression test that fails when its bug is put back (9 of 9). 192 tests pass.

**Second review, then fixes.** Four lenses (scan, UI, cost, docs) with a skeptic
per finding, each agent on its own copy of the code with no `.env` and a dead
`OPENAI_BASE_URL`: 26 findings confirmed, 1 refuted. The four medium ones: MPEG-TS/PS
seeks land late (C0), a Start clicked during a scan ran without screenshots (C4),
reruns during a scan started parallel scans (C5), and a Stop during a scan locked the
page (C6). All 26 are fixed or corrected in the docs; 17 regression tests, each shown
to fail with its bug put back. 210 tests pass.

**S3:** a study with 9 agents (synthetic corpus with exact ground truth, three rule
families, two judges, cross-validation) produced two rules that were near-perfect on
synthetic video. Measured on the owner's five real recordings (counts only, in an
isolated folder, derivatives deleted afterwards; real folders verified unchanged),
then — with the owner's explicit OK — 13 disputed frame pairs viewed: 12 were Teams
UI changes, not content. Not shipped; reasons in §3, follow-up in §5 P3. The laptop
slept for six hours in the middle of the study (Modern Standby), which is why it took
most of the day.

### 2026-09-27 — Scan review: two regressions found, commit held

The adversarial review of the uncommitted scan work ran partly (the session ended
mid-run; journal `wf_6030706f-ea1`). The scan lens found, and a skeptic per finding
reproduced on synthetic videos, one high and one medium regression plus two smaller
items — listed with the corrected fixes in §5 (Done 2026-09-27). The main one: sharing one JPEG
across near-identical frames made the describer see an earlier screen than the time on
the note (same-template slides collide at dhash distance 0–1). The UI lens did not
finish. Nothing is committed yet; the owner's approval to commit and push stands.

### 2026-09-25 (part 2) — The owner's table: P0 plus the chosen P1–P3 items

**Asked:** "do the whole table" — the ten user-visible problems from the review (three
P0, three P1, three P2, one P3), on top of the already approved P0. All of it is
implemented; what each fix is and why is in §3, the statuses in §5.

**How:** code first, then `make check`, then live checks on an isolated instance
(`DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR` in the scratchpad, port 8599, synthetic fixtures,
puppeteer), then four adversarial reviewers with separate lenses (pipeline, UI flow,
errors/security, build/tests). They reported 32 findings, all reproduced; every one is
fixed except the low leftovers in §5 → P4. Every regression test was then checked by
putting its bug back and watching it fail: 21 of 22 did; the 22nd pointed at an
`except` that could never trigger, which was removed. The real history, uploads and
temp folders were snapshotted before and after all live checks — byte-identical.

**Measured, not assumed:**
- *Bind address:* `netstat` shows 127.0.0.1 and ::1 only.
- *Empty balance:* one request and one sentence, against the live API — before: up to 9
  requests per chunk and 3 per frame, raw JSON twice.
- *Reruns with a 90-minute recording:* audio block 329 → 25 ms (MP3 preview 5.2 s once,
  LAME's fastest mode; the default took 9.1 s and Opus 63 s).
- *History with 104 rows:* 281 → 14 ms per rerun, no transcript sent until opened.
- *AMR:* the player now reports 56.4 s and plays (before: `NaN`, silent).
- *Clicks during a run:* a History entry opened 5 s into a 33 s local run did not stop
  it; Stop unlocks the page once the request in flight has returned.
- *Resume:* a run stopped during its last chunk resumed with zero requests.

**Found by the review that I had got wrong:**
1. The watchdog treated a stopped run as gone. Streamlit's Stop only acts at the
   thread's next Streamlit call, so the page unlocked while the paid request was still
   running — Start then sent the same chunk again in parallel, and a thread stopped in
   its last chunk deleted the checkpoints. Fixed with a thread-aware job (§3).
2. Two tabs shared `temp/segments` and `temp/frames`; with the new caches that meant one
   video's screens stored under another's hash. Each run now has its own folder.
3. A failure in the second half of a split chunk threw away the paid first half, and a
   looping answer could be split down to 4× the cost. Halves are checkpointed; one split.
4. A 403 from the vision model would have cancelled a transcription that works.
5. Smaller: the retry hook could crash on a non-standard 429 body and report "no
   connection"; an empty answer raised `IndexError`; `make clean-venv` could not delete
   the venv it was running from on Windows; `make help` broke under sh; tests read the
   developer's `.env`; Windows upload names like `x/D:evil.mp4` resolved outside
   `uploads/`.

**Also mine, caught before the review:** the first R19 fix still handed large playable
uploads (a 150 MB WAV) to the player; the watchdog's first version cancelled every job
because a fragment's body also runs inline when it is drawn (AppTest showed it at once);
a heredoc turned `[\\/]` into `[\/]` in the upload-name regex.

**Not verified live, because the key has no credit:** the OpenAI API answered
`429 credit_balance_exhausted` after the owner's purchase (06:18 and again 07:10). So the
gpt-4o path — `usage.output_tokens` in real answers, `(~M:SS)` with notes, resume after a
real failure — is covered by fake-client tests only. §5 → "Waiting for the owner".

**Second review round, before the commit** (ultracode: 3 reviewers on the fixes made
after the first review, a skeptic per finding reproducing it; no real OpenAI calls,
isolated folders). 7 findings confirmed, none refuted: a second tab's clean-up deleted
a live run's checkpoints (and the notice then promised they were saved); paid
screenshot descriptions were dropped when the vision step stopped early; a resumed
vision step could trip over old bad frames; scratch folders of a killed process were
never removed; a failed retry hid the "Partial" banner; Clean closed open History
entries; Clean could delete a history folder placed inside TEMP_DIR. All fixed, each
with a regression test that fails when the bug is put back (9 of 9), and the two-tab
case checked in a browser. 152 tests.

**Evening — costs, billing, script, screenshots.** Asked by the owner:
- *Record real tokens and cost per run* — built (§3), reviewed by 2 reviewers + a
  skeptic per finding (4 confirmed: a kept screenshot cache counted twice after a
  saved run, a partial run's spend invisible, the audio length doubled on a split,
  pre-change checkpoints counted as free / History dropping `≈`; all fixed with tests).
- *Why "no credit" with $5 on the dashboard* — the key in `.env` belonged to a different
  OpenAI login; read-only look at the dashboard (API keys, projects, organizations,
  billing history). The owner swapped the key.
- *Test with a small video* — a 30 s synthetic clip through the real API: $0.0023, all
  paths working (§5). Three more one-frame requests measured image tokens ($0.003).
- *Keep the original script, restore the old records* — `SERBIAN_LATIN` now defaults to
  off; the 10 converted rows were restored from the pre-conversion copy after another
  verified backup (only rows untouched since, 10 of 10; the other 92 identical).
- *Is the screenshot estimate right, and are frames cut right?* — cutting: every kept
  frame matches the slide on screen at its time; but the burst rule could stamp a new
  slide a whole interval late (fixed, §3). The estimate counts only interval samples:
  on the owner's longest real video (115 min, mostly static after minute 10) it said
  29 at 245 s and 116 at 60 s while 10 were kept either way, because identical frames
  are dropped; on a busy screen, scene changes add frames the estimate never counted.

**Exact screenshot count** (approved by the owner after the measurements above). The
video is scanned once when on-screen context is ticked; the caption's count comes
from the scan and the run describes exactly those frames (checked in a browser with a
fake client: 4 shown, 4 described). On the real recordings the scan-based counts match
the old extraction within one frame (115 min: 11 vs 10; 16 min: 28 vs 28 at 245 s,
45 vs 46 at 30 s), and the scan takes about what the extraction took.

**Later the same day:** the owner approved the Serbian backfill — 10 records converted
after a verified backup, the other 92 byte-identical — and the commit. The owner's own
test on a 1:55 video hit the empty balance as well; a scan of every transcript of this
session (main and all agents) found no successful paid request, so the missing credit
is a billing question, not spending by the tests. From now on agents never use the
owner's key for tests (fake clients only). The cause, found afterwards in the
dashboard: the key in `.env` belongs to a different OpenAI account than the one the
owner topped up (§5 → "Waiting for the owner").

**Conclusions worth keeping:**
- In Streamlit, "Stop" and every widget change stop a script only at its next Streamlit
  call. Anything that pays per request must assume the stopped thread finishes that
  request — keep the job locked to its thread and save every paid result immediately.
- A fragment body runs inline when drawn and later only when no full run is active; that
  second property is what makes a watchdog possible, the first is what breaks a naive one.
- The adversarial review again changed the outcome: one high-severity bug (double
  billing after Stop) existed only because of the new design, and only a reviewer
  reproducing it in a real browser, not the AppTest suite, found it.

### 2026-09-25 — Full review of code, UI and real usage; Streamlit 1.64 assessed

**Backup first:** `data/transcriptions.db-backup-2026-09-25`, made with SQLite's backup API
(not a file copy) and verified — 104 rows, integrity ok, identical content hash.

**Method.** Nine independent reviewers, each with one lens (pipeline, on-screen context,
a live UI walkthrough with Playwright, UI robustness, security, dependencies/CI,
OpenAI API options, docs, real usage from DB aggregates), all read-only against the
repo, with isolated app instances and synthetic fixtures (TTS speech, a slide video,
an AMR call). 95 findings → 58 after merging duplicates → each checked by 2–3 skeptics
told to refute it → a completeness critic added 4. None was refuted outright, but 77 of
112 votes were "partially": most severities came down (a local single-user app mostly
loses time and cents, not data) and many proposals were corrected. §5 holds the
corrected versions. Private data stayed private: the DB was opened read-only with
aggregates only, real recordings were analysed locally and never sent anywhere, and
afterwards the DB matched the backup and git was untouched.

**Situation found, beyond the code:**
- **Nothing can transcribe today.** The OpenAI account is out of credit (429
  `credit_balance_exhausted`; every reviewer call was rejected, so the review cost $0),
  and the offline engine is not installed.
- **OpenAI retires every model this app uses on 2027-02-26**, and the replacement
  `gpt-transcribe` returns no timestamps (§3).

**Measured, not inferred:**
- *Truncated transcripts.* gpt-4o-transcribe stops at ~2,048 output tokens per request.
  Transcribing three 10-minute boundaries of real recordings locally and matching 30-s
  windows against the saved text: a Serbian chunk dropped to 12% overlap in its last
  30–45 s, then recovered to 71–83% in the next chunk; the other Serbian boundary and an
  English one stayed at 55–74% and 88–100%. So the loss is real but density-dependent,
  not "the end of every chunk" — an early estimate of 20–30% per meeting was wrong.
- *Every click is slow with a long recording loaded:* ~0.5 s per rerun just re-reading a
  152 MB WAV for the player and download button, plus 0.8–2.9 s rendering the hidden
  History tab with 104 transcripts.
- *The progress placeholder cached in `session_state` misrenders* from the second run in
  a session (AppTest): the completion message disappears, and after a layout change the
  progress box replaces a widget.
- *Real usage:* ~2,400 audio minutes over 5 months (~$14); 23 runs with on-screen
  context produced 1,174 notes, **all** appended after the transcript because the default
  model has no timestamps; all 28 phone calls are .amr, which the browser player cannot
  play.

**My own earlier mistakes this review surfaced:**
1. The `uv sync` I ran on 2026-07-20 after adding Pillow almost certainly removed the
   optional faster-whisper backend — its output listed faster-whisper's dependencies
   (tokenizers, typer, …) among the removals — and the Makefile's `sync` and `reset` do
   the same. The Local engine has been hidden since; the hint that would have
   said so had just been removed from the UI.
2. History rows 48 and 49 (2026-07-28 14:27 and 14:30, "tiny", 0.006 s, test file names)
   were written into the real DB by a verification agent that called `run_transcription`
   without an isolated `DATA_DIR`. Deleted later the same day with the owner's approval
   (see below). This review's agents were given isolated directories and the DB was
   proven unchanged.
3. Adding the 2026-07-28 journal entry deleted the heading of the 2026-07-20 (part 2)
   entry, so the on-screen work read as 07-28. Restored today, and the cap-fix paragraphs
   moved to their own 07-28 entry to match the commit dates.

**Streamlit 1.64.0** (asked by the owner). Assessed with release notes 1.57–1.64, a live
side-by-side run of 1.56 and 1.64, and a skeptic. Nothing the app calls was removed and
all 68 tests pass. Gains are modest: ~25–30% faster reruns with big media (partial
hashing), security options (`server.allowedHosts`), AppTest support for download
buttons, and tornado — with its open CVEs — is gone (the server became Starlette/Uvicorn
in 1.57, not 1.64). Costs: ~0.5 s slower first page load (reproduced with a hello-world
app, so it is Streamlit core), smaller widget fonts, and checkbox/button labels directly
in `st.columns` now ellipsize at laptop widths unless `wrap=True`. It fixes none of the
app's own bugs (placeholder, click-abort, AMR, default all-interfaces bind, telemetry).
Verdict: upgrade with those fixes, as the first step of the fix series; no urgency.

**Later the same day — P0 approved and started.** The owner approved the P0 group and
the deletion of rows 48–49, and topped up an OpenAI account ($5, bought by the owner — to a different account than the key's, as it later turned out;
not by the agent). Done so far:
- Rows 48 and 49 deleted by a script that refused to act unless both rows still matched
  every test-artefact trait (2026-07-28 14:2x/14:3x, Local, `tiny`, < 0.01 s, 29 chars,
  a test file name): 104 → 102 rows, integrity ok. The morning backup still holds them.
- Offline engine reinstalled with `uv sync --extra local` (faster-whisper 1.2.1,
  ctranslate2 4.7.2).

No application code has changed yet; the resume point, with the approach decided for each
P0 item, is §5 → P0.

**Conclusions worth keeping:**
- The app's biggest risks were operational and silent, not code bugs: an uninstalled
  engine, an empty balance, a LAN-exposed history, a truncation nobody could see. Each
  was found only by measuring against real data — keep verifying on the owner's real
  recordings (locally), not only on fixtures.
- Adversarial verification changed the result more than the finding did: 77 of 112 votes
  corrected severity or proposal. Report the corrected versions, never the first claims.
- The OpenAI deprecation reorders everything: build P1 on `gpt-transcribe`, and treat the
  local engine as the long-term source of timestamps rather than an optional extra.

### 2026-07-28 — Report how long a run took

The wait had no feedback beyond a spinner, and with on-screen context a run can
take minutes. Each run now reports its wall-clock time next to the transcript
(`⏱️ Finished in 2:34`) and in the history list.

Measured in `app.py` around the whole click rather than inside the pipeline, so
frame extraction and captioning are included — that is the wait the user
experiences. Persisted in a new `elapsed_seconds` column; the existing
`duration_minutes` column was left alone because it means the audio's length, not
the processing time, and conflating them would have been a silent lie in the data.

While here, replaced the two progress messages that printed a raw
`datetime.now()` — "Transcription completed at 2026-07-28 11:16:08.813456" —
with "Transcription completed in 0:03". The timestamp was noise; the duration is
the useful part. That removed the last use of `datetime` in `transcribe.py`.

**Migration verified on the real database, not just a fixture:** a copy of the
owner's 45-record history was migrated first (all records intact, old rows get
`None`, new rows accept the column), then backed up before the app touched the
original. A regression test now recreates the pre-`provider` schema, migrates it,
and asserts the existing rows survive — the previous migration path had no test
at all.

**Two defects found while reviewing the change:**

1. **A failed run kept the previous run's time.** `run_transcription` assigned
   `elapsed_seconds` only on success, so the no-API-key early return and the
   `except AppError` path left the old figure in place — and the result panel
   then claimed "Finished in 2:34" next to a red error, about a run that never
   finished. Worse, a partial failure rewrites the `.txt` before the `.srt`, so a
   *new* transcript could be shown stamped with an *old* duration. Fixed by
   clearing it before the timer starts. The regression test was checked by
   removing the fix and confirming it fails.
2. **`init_session_state()` had drifted out of sync.** It listed four keys while
   the two reset paths listed six; `video_path` and `elapsed_seconds` were never
   initialised and only existed by accident, because the new-upload reset happens
   to run first. Three hand-maintained copies of one list is the actual bug, so
   they now derive from a single `_RUN_STATE_KEYS` tuple, with a test asserting
   every key is initialised.

Tests: 68 (was 61).

### 2026-07-28 — Screenshot cap fix and a configurable cap

The on-screen context caption gained the expected screenshot count next to the
cost — and that count is what exposed the real bug. On an 83-minute meeting the caption
read "About 40 screenshots… never more than 40" and did not move as the slider was
dragged: at 40 frames the cap bound at every position below ~125 s, so the control
did nothing on exactly the long recordings it was meant for. Two things were wrong
at once — a cap set for a cost that turned out to be trivial, and a message that
reported the clamp as if it were an estimate. The cap is now 200 and is applied by
widening the interval before extraction, and when it does bind the caption states
the interval that will really be used. Also corrected the cost estimate, which
omitted output tokens and so read about half the true figure.

**Then made the cap configurable** (`FRAME_MAX_COUNT` in `.env`, owner runs 300).
Chose an env setting over a second UI control deliberately: interval and frame
count both determine the same outcome, so a second widget would give two knobs
where one always silently wins — the exact confusion just fixed. The env route
keeps one control on screen and puts the budget where it is set once and
forgotten. Making it work needed more than a Settings field: every call site took
the cap as a default argument, which is evaluated at import and would have
ignored `.env` entirely.

### 2026-07-20 (part 2) — On-screen context from video

**Goal:** a meeting recording's slides and shared screens should reach the transcript,
not just the speech — without paying to look at 360 near-identical frames.

**Built:** `frames.py` (ffmpeg key-frame selection + dHash dedup) and `vision.py`
(captioning + cost estimates), interleaved into the transcript by `build_transcript`.
UI: a video-only checkbox with a model/detail choice and a pre-run cost ceiling.

**Four assumptions that measurement overturned** — each would have shipped a silent bug:

1. **"Scene threshold 0.3 catches slide changes."** It does not. A measured
   full-screen navy→dark-red change scored **0.077**. Fix: treat scene detection as a
   candidate generator at 0.1 and guarantee coverage with time sampling instead.
2. **"A 30 s sampling floor is enough."** On a 25 s test clip it never fired, so a
   whole slide went missing. Fix: the interval tightens to spread ~8 samples over
   short videos.
3. **"A bigger 256-bit hash separates slides better."** My own measurement said yes —
   but it compared two *identically rendered PNGs*, with no JPEG noise. On a realistic
   corpus the bigger hash is **worse**: slides are mostly flat, so extra bits sample
   ties and become coin-flips. Fix: 64-bit dHash, threshold 2 (was 16-bit/10).
4. **"Newer models need the Responses API."** They accept Chat Completions, which is
   what the pinned `openai==1.75.0` actually supports — the newer API rejects its
   reasoning/detail values on that version.

**Also fixed before it bit:** the `pts_time` parser was matching an unrelated ffmpeg
log line, which would have shifted every frame's timestamp. Now anchored on
`Parsed_showinfo`, with a regression test.

**Verified end-to-end**, not just by unit test: a generated four-slide video produced
5 candidates → dedup → exactly the 3 distinct slides, and a real vision call read them
back correctly (`The slide displays "Q3 Revenue" and "4.2M (+18% YoY)"`). Confirmed
`gpt-5.4-nano`/`gpt-5.4-mini` are reachable before defaulting to them.

**Tests: 48** (was 18), including headless Streamlit `AppTest` checks of the new
controls — the browser cannot drive a native file picker, so the upload-gated UI is
covered there instead. The cap shipped at 40 frames; see the correction below.

**Follow-ups the same day:** removed the "install offline Whisper" hint from the UI
(it belongs in the README, not in front of users), and exposed the screenshot
interval as a slider — which surfaced that the short-video tightening was
overriding any value the user picked.

### 2026-07-20 — Readable transcript + documentation

**Problem:** the transcript was one wall of text (plus `--- Segment 1 ---` noise and
`Transcription started/completed` lines), unlike TurboScribe, which shows `(0:14)` markers
and paragraphs.

**Root cause (found in the code):** `_transcribe_all` wrote the flat `result.text` into the
`.txt` and used segments **only** for the `.srt`. On top of that, `gpt-4o-transcribe`
returns no segments at all.

**Changes:**
- `build_transcript()` — renders `(M:SS)` markers and paragraphs from segments
- `split_into_paragraphs()` — fallback sentence grouping (used for `gpt-4o-transcribe`)
- `_write_outputs()` — one shared writer for both engines
- `whisper-1` now **always** requests `verbose_json` (segments are free); the SRT file stays optional
- the local engine **always** collects segments
- removed the noise from `.txt` (header/footer and chunk markers)
- +5 tests (**14** total), ruff and format clean
- **Verified live** with the local `base` model: `(0:00) Hello, and welcome... (0:04) This tool...`

**Also:** created `docs/PROJECT.md` (this file) so the decisions and their reasons outlive
the session.

### Earlier in the same cycle (condensed)

- **Offline engine** (faster-whisper) as an optional extra plus model-size selection in the
  UI; `device=cpu` became the default after the CUDA `cublas64_12.dll` failure.
- **Hybrid API key** (`.env` or sidebar) — the app no longer crashes without a key.
- **SQLite history** and a History tab; it survives "Clean temporary files".
- **Large refactor** (modularisation, Pydantic Settings, type hints, docstrings, logging,
  domain exceptions, pathlib) — ruff went from 74 errors to 0.
- **pytest + CI + Makefile**; **Docker**; **launchers** moved into `scripts/`.
- **Git history cleanup** before the repo went public; `Co-authored-by` removed from every
  commit.
- **Fixes along the way:** broken `.venv` trampolines after renaming the project folder
  (`rm -rf .venv && uv sync`); Streamlit 1.40 → 1.56; the uploader-label CSS hack
  (`<span>`, not `<small>`); download buttons moved out of the click handler; per-chunk
  timestamp offsets.
