---
name: video-to-text
description: Transcribe a recording (video or audio) with this repository's video-to-text app, from its command line - find the newest recording in a folder, say what it will cost, run the transcription, check that no speech was lost, read the transcript and report what was said. Use when the user asks to transcribe a recording, wants the text or subtitles of a meeting, a call or a voice message, or asks what was said in a recording that has no transcript yet. Also for a live transcript of a meeting that is happening now - start it, read what was just said, answer a question from it, stop it.
---

# video-to-text from Claude Code

This skill drives the app through its command line; the page (Streamlit) does not have to
be running. It knows the app only. All options are in the repository's `README.md`,
section "Command line": read it when a request needs an option that is not below.

## The command

| From | Call |
|---|---|
| Bash | `"${CLAUDE_SKILL_DIR}/../../../scripts/v2t.sh" <command> "<path>"` |
| PowerShell | `& "${CLAUDE_SKILL_DIR}\..\..\..\scripts\v2t.bat" <command> "<path>"` |

The path goes from this folder (`.claude/skills/video-to-text`) to the root of the clone.
If the skill was copied somewhere else, put the clone's path in its place. The app must be
installed as the README says (its own `.venv`, ffmpeg); the OpenAI engine reads the key
from the clone's `.env`. Never print that key.

The answer is one JSON object on standard output; progress goes to standard error.

| Command | What it does |
|---|---|
| `latest <folder> [--count N]` | The folder's newest recordings, each with `duration_seconds` and `transcript` (null when it has none). |
| `pending <folder>` | The recordings with no `transcript_….txt` beside them. |
| `estimate <recording>` | Length and cost of the run asked for. Starts nothing, needs no key. |
| `transcribe <recording>` | What Start does on the page; leaves `transcript_<recording name>.txt` beside the recording. |
| `history [--name TEXT]` | The app's History entries, newest first (`row_id`, `recording`, `title`), without their text. |
| `rename <old> <new>` | After you renamed or moved a recording, gives its History entries the new name (`--dry-run` first if unsure). |
| `live` | A live transcript: listens to this computer's sound and writes out what is said until `live --stop` (see "A live transcript" below). |

| `status` | Exit code | What to do |
|---|---|---|
| `done` | 0 | Read the file named in `transcript`; pass every line of `notices` on to the user. |
| `failed` | 1 | Nothing was saved. Pass `message` on. |
| `partial` | 3 | Stopped part-way (no credit, no connection). The same command again sends only the rest. |
| `exists` | 4 | The recording already has a transcript: read that one, do not run again (`--overwrite` only when the user asks for a new one). |
| `needs_confirmation` | 4 | The estimate is above the limit ($1 by default), or the recording does not say its length. Tell the user the amount, and repeat with `--yes` only after their yes. |

## Flow

1. **Find the recording.** A path or a name from the user is that recording. For "the
   newest", `latest <folder> --count 5` and take the newest one whose `transcript` is null;
   say which one you took (name, length, when it was recorded). If several new ones have no
   transcript and it is not clear which is meant, list them and ask. For "everything that
   waits", show the `pending` list and ask which: do not run them one after another.
2. **Estimate.** `estimate "<recording>"`, then one sentence to the user: length and cost.
   Below the limit the run goes ahead without a question, because the user asked for it.
   Never pass `--yes` or `--max-cost` on your own.
3. **Transcribe.** `transcribe "<recording>" 2><a file for standard error>`, with the default
   model and no other options unless the user asked for them. Fifteen minutes of recording
   take about 40 seconds, an hour about two and a half minutes, plus about 0.7× the length
   of any part that local Whisper fills (step 4; its first use downloads `medium`, ~1.5 GB);
   start anything longer than half an hour in the background and report when it ends. Options, when they are asked for:
   `--from` and `--to` for a part of the recording, `--screens` when what was on the screen
   matters (it costs more, `estimate` says how much), `--srt` for subtitles (`whisper-1` or
   the local engine), `--engine local` for a run with no key and no internet.
4. **Check that no speech was lost.** OpenAI sometimes returns a part with most of its
   speech missing and no error. The app measures words per minute of speech for every part
   (silence is measured and left out, so a quiet stretch is not flagged), sends a thin part
   again in two halves, and does the same with a part whose answer repeats itself (a loop:
   one sentence over and over where the rest should be; `looped (N% of it repeats)` in the
   part's line). A part still thin or looped after that is then transcribed by local Whisper
   on this computer — that part only, `medium` by default, free — and the words the OpenAI
   answer lacked are added where they were spoken: paragraphs marked `🧩`, and the part's
   line marked `🔍` instead of `⚠️`. This happens by itself when the offline backend is
   installed (README, "Parts still incomplete"); `notices` says what was filled ("Local
   Whisper (medium) filled 2 of 2 part(s) …"). Look at the
   `Part 00N … words/min of speech; sound: … s speech, … s silence …` lines in the standard
   error file and at `notices`; a `Part 00N is thin … its answer: "…"` warning quotes what
   OpenAI first returned for a part it sent again (kept in full as `first_answer` in the
   run's saved parts). Tell the user which parts were filled. Three cases are left to you:
   - `notices` still says "Speech may be missing…": with "local Whisper (…) heard N words
     there, nothing more", the local model heard no more than OpenAI did (often a stretch
     with little speech: say so, the user can listen to it); without it, the local check
     could not run (a warning says why) or the backend is not installed;
   - the recording is shorter than five minutes, so it is one part with nothing to compare
     it with, and the words are few for its length;
   - a part's words per minute are well below the others' without being flagged. The
     guard sends a part again under three quarters of the median of the parts before
     it (the first part: of all the others); it used to take half, and let through two
     parts that had lost speech — 108 against 159 (197 words, found 2026-11-20 only by
     a check of the whole recording) and 88 against 156 (2026-11-24, about 270). A part
     the guard passed can still have lost some (one at 0.86 of the others was 85 words
     short), so a part clearly slower than the rest of the meeting is worth naming.

   Then say so, and offer to repeat with `--verify medium --overwrite`: a local Whisper
   pass over the whole recording adds what the OpenAI answer lacks anywhere (paragraphs
   marked `🧩`) and gives the paragraphs their real times. It costs no money, only time
   (`medium` on a CPU took about eleven minutes for a fifteen-minute recording), so it goes
   in the background. The repeated run adds another row to the app's History; the old row
   stays. The same option is worth offering up front when the user says the meeting matters.
5. **Read the transcript and report.** What the conversation was about in three to five
   sentences, what was agreed, and the next steps (who, what, by when, if it was said). Do
   not fill in what the transcript does not say. End with where the transcript is and what
   the run cost (`cost_usd`).

## A live transcript

For a meeting that is happening now. `live` listens to what this computer's speakers play
(the call) and to its microphone, sends the speech to OpenAI's live model, and appends each
finished stretch of speech to a text file, a second or two after it was said. It needs the
`live` extra (README, "Live transcript"), Windows, and the key in `.env`.

1. **Start it when the user asks**, in the background, because it runs until it is stopped:
   `live 2><a file for standard error>`. Without options it takes the languages, the
   model's delay and the labels for who speaks that the user set in Settings on the page
   (kept in the app's database), else `.env`, else the app's own: `sr, en, mk`, `low`, on.
   Give `--language <code>` (repeated) only for a meeting in other languages, and
   `--any-language` to let the model recognise the language for one session; `--no-who`
   leaves the labels out. `--keyword "<name>"`, repeated, for names and terms of the meeting if the user
   gave any. Tell the user in one sentence that it is listening, where the text goes
   (`live --status` → `session.transcript`), that it costs about $1 per hour of speech and
   nothing in silence, and that the other side should be told.
2. **While it runs**, `live --status` answers `running` with `session`: `state` (`starting`
   for the first seconds, while it connects: no text yet), `transcript` (the file), `last`
   (the last paragraph written), `tail` (the words of the stretch still being spoken),
   `languages`, `delay` and `who` (what it was started with), `seconds_sent` and `cost_usd`. `connected: false` means the connection to OpenAI is away
   and being opened again: tell the user, because what is said meanwhile is not
   transcribed. A `⚠️` line in the file marks speech that is missing there (a lost
   connection, a stretch that got no text): say so when an answer may depend on it. To answer "what did they just say" or "what do I
   answer to that", read the transcript file: it is plain text, paragraphs parted by a blank line, each
   with the time it began, and the newest is at the end (a stretch ends after a second
   of quiet; a remark of one or two words within four seconds of its neighbour is added
   to that paragraph instead of standing alone, so the last paragraph can still grow). After its
   time a paragraph may say who spoke: `Me:` is the user (only the microphone was loud),
   `Them:` everybody else in the call (the speakers were loud; they are not told apart),
   `Both:` the two in turns too quick to separate; a paragraph also ends where the other
   side takes over. The labels come from loudness alone and can be wrong (with
   loudspeakers the microphone hears the others too), and there are none without the
   microphone, from a recording, or when they are switched off: then say "they" only when
   the content shows who spoke. Answer from the file and from what you know of the user's
   project. Read the file again for every question: it grows.
3. **Stop it when the user says so** (or the meeting is over): `live --stop`, then wait for
   the background command to end and read its JSON: `stopped`, the `transcript` file,
   `languages`, `delay`, `who`, `seconds_sent`, `cost_usd` (an estimate) and the `row_id` of its
   History entry. Report
   those. `transcript` is null when nothing was said.
4. The live text is a draft. If the meeting was also recorded, offer the usual
   transcription of the recording afterwards: that one has the checks for lost speech.

| `status` | Exit code | What it means |
|---|---|---|
| `stopped`, `done` | 0 | The session ended (`done`: a `--from-file` recording played to its end). |
| `running`, `idle` | 0 | `live --status`: a session is running, or none is (`session` then describes the last one). |
| `stop_requested` | 0 | `live --stop` reached the running session; it finishes its last sentence and ends within seconds. |
| `already_running`, `not_running` | 4 | A session is already running (one at a time: use it, or stop it first); nothing to stop. |
| `failed` | 1 | `message` says why; `transcript` still holds what was written before. |

Never start a live transcript on your own, and never leave one running after the user said
the meeting is over: it listens to the room. `live --from-file <recording>` plays a
recording at real speed instead of listening; that is for trying the engine, not for
transcribing a recording (`transcribe` does that better and cheaper).

## Rules

- A transcription starts only when the user asks for one. No scheduled or automatic pass
  over a folder: a folder of recordings holds many that nobody wants transcribed, and each
  run is paid.
- Recordings are usually confidential conversations. Their content goes nowhere except
  what the app itself sends to OpenAI. Do not paste a transcript into another repository,
  a ticket or a message unless the user asks for exactly that.
- Recordings and transcripts are not deleted, renamed or moved unless the user asks. When
  you do rename or move a recording on the user's word, rename its transcript with it
  (`transcript_<new recording name>.txt`) and then run `rename "<old path>" "<new path>"`,
  so the app's History shows the new name too; `not_found` only means the recording was
  never transcribed by this app. History entries named before this step existed can be
  renamed the same way, one name at a time (`history` lists them).
- In real use the command writes to the app's real History, log and saved parts, and that
  is intended. A trial is not real use: synthetic sound, and `DATA_DIR`, `TEMP_DIR` and
  `UPLOAD_DIR` set to a scratch folder (the repository's `CLAUDE.md`).
  `scripts/dev/fake_openai.py` stands in for OpenAI when the point is not to check the key.
- A fault in the command is reported to the user with the JSON answer and the standard
  error file. Do not work around it by editing the result.

## Your own folders belong in your own skill

Where your recordings appear, which folder each one goes to afterwards and how you name
them is not something this repository can know. Keep that in a personal skill
(`~/.claude/skills/<name>/SKILL.md`) that sends Claude here for the commands and adds your
folders and your steps before and after. A personal skill with the same name as this one
takes its place in your own sessions.
