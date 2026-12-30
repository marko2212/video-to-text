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
| `rename <old> <new>` | After you renamed or moved a recording, gives its History entries the new name (`--dry-run` first if unsure). Also for a live transcript, whose entry is named after its own `.txt` file: from that name to another `.txt` name. |
| `live` | A live transcript: listens to this computer's sound and writes out what is said until it is stopped or the meeting is over (see "A live transcript" below). |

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
   - the recording is one part (shorter than five minutes), or its other parts are nearly
     silent, so there is nothing to compare a part with. The app then holds that part
     against slow speech instead (80 words a minute; under three quarters of it, 60, the
     part is sent again in two halves, and `notices` says so: "Part 0:00–2:12 had no other
     part to compare with and came back with 17 words (10 a minute of speech, where even
     slow speech has about 80), so it was sent again in two halves, which came back with N
     words."). What it cannot see: a part with under 30 s of speech (a short voice message)
     is never judged, so few words there are yours to name; and an answer that lost a
     quarter to a half of its speech can still come back at 64–108 words a minute, where
     whole answers are too — a part near the bar, or slower than the speaker plainly
     talks, is worth naming;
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

1. **Start it when the user asks**: `live --detach`. It answers `started` within seconds
   and returns; the session then runs as a process of its own, so it does not end with your
   command, a compaction or your session. Then run **`live --wait` in the background**: it
   returns when the session has ended, however that came about, with the session's result,
   and that return is what tells you the meeting is over (step 4). Without options the
   session takes what the user set in the Settings box of the page's Live tab (kept in
   the app's database),
   else `.env`, else the app's own: any language (the model recognises it), the model's
   delay `low`, the labels for who speaks on, a paragraph that ends after a pause of one
   second, a stop after 10 minutes without speech, the
   small window on, an AI title at the end only if that setting is on. Give
   `--language <code>` (repeated) only for a meeting in other languages than the ones
   set, and `--any-language` to let the model recognise the language for one session;
   `--no-who` leaves the labels out; `--paragraph-pause <seconds>` (0.5 to 5) when the
   user says sentences are cut into paragraphs of their own (raise it) or run together
   (lower it); `--stop-after-quiet <minutes>` changes when it ends
   by itself (0: never); `--title` asks for an AI title when the session ends although
   the setting is off (a fraction of a cent), `--no-title` leaves one session unnamed.
   `--keyword "<name>"`, repeated, for names and terms of the meeting if the user gave
   any; without it the session takes the names kept in the Live tab's Settings box on
   the page, else `LIVE_KEYWORDS`; `--keyword` replaces that list for the one session, and
   `--no-keywords` gives none. Tell the user in a sentence or two that it is listening and where the
   text goes (`session.transcript`), that a small window on their screen shows it: one
   short row with two thin bars for how loud the two sides are, Copy all (and Mark,
   only when they switched it on), an arrow (the whole transcript drops down under
   the row, as wide as the row; to read back, select with the mouse and copy; open,
   the window is pulled larger or smaller by any side or corner, and the next time it
   comes up as wide as its row again),
   a pause sign and a soft red square to stop, and a menu at the three dots at the
   row's left end
   or at a click with the right button on the row (out of screenshots or not, the Mark
   button, hide, size and place), that the
   window is left out of screenshots and screen sharing and is hidden and shown again
   with a shortcut (`Ctrl+Shift+Space` unless they set another; **Show the small window**
   on the page's Live tab brings a hidden or closed one back too; where the app
   was started, the same window may already stand there with a green Start in the
   red square's place: the session is shown in that one, and after its end the
   window goes back to the row with Start, where its arrow lists the last
   sessions), that it ends by itself after `session.quiet_stop_minutes` minutes
   without speech, that it costs about $1 per hour of speech and nothing in silence, and
   that the other side should be told.

   If the user wants to be sure it will hear the call, or a session heard nothing:
   `live --check` listens for five seconds and answers `checked`, with `speakers` and
   `microphone` (each: `device`, `heard`, `peak_dbfs`), and `parts`: one entry a device,
   what was heard first, each with a `level` (`ok`: it gave sound; `note`: the speakers
   played nothing, which is no fault by itself; `problem`: the microphone gave nothing or
   is missing) and a `message` that says what to do. Pass the parts on in that order, and
   do not call a `note` a failure. Ask the user to let the call or a video play and to say
   something meanwhile: nothing arrives from the speakers while nothing plays. It
   sends nothing, needs no key, and can run while a session does.
2. **While it runs**, `live --status` answers `running` with `session`: `state` (`starting`
   for the first seconds, while it connects: no text yet), `transcript` (the file), `last`
   (the last paragraph written), `tail` (the words of the stretch still being spoken),
   `languages`, `delay` and `who` (what it was started with; a change in
   Settings holds from the next start, not for the session that runs), `paragraph_pause`
   (the one setting that can be changed while it runs, see below), `seconds_sent` and `cost_usd`,
   `quiet_seconds` (how long nothing has been said) and `quiet_stop_minutes`, `paused`
   (true while it was asked to hear nothing), and `levels`: how loud each device was at its
   loudest in the last second, in dBFS, under `speakers` (the call) and `microphone` (the
   user); null for a device is no sound at all, about -44 and above counts as speech, and
   the whole of it is null while the session does not listen (connecting, paused, over).
   That answers "does it hear me" and "does it hear them" without a check: look twice, a
   few seconds apart, while that side is talking; `speakers` that stays null then means the
   call plays through another output device. `connected: false` means the connection to OpenAI is away
   and being opened again: tell the user, because what is said meanwhile is not
   transcribed. A `⚠️` line in the file marks speech that is missing there (a lost
   connection, a stretch that got no text): say so when an answer may depend on it. A `📌`
   line is a moment the user marked (with their words beside it, if they gave any): what
   was said just before it is what they wanted to find again. `⏸️` and `▶️` lines say where
   the session was paused and where it went on: nothing between them was transcribed, on
   purpose. To answer "what did they just say" or "what do I
   answer to that", read the transcript file: it is plain text, paragraphs parted by a blank line, each
   with the time it began, and the newest is at the end (a paragraph ends after the pause
   that was set, a second of quiet by default, or where the other side takes over; somebody
   who speaks on without such a pause stays in one paragraph, which then ends where a
   sentence does once it is 30 seconds long, so the last paragraph can grow for a while and
   may end in the middle of a sentence that is still being said; a remark of one or two
   words within four seconds of its neighbour is added to that paragraph instead of
   standing alone). After its
   time a paragraph may say who spoke: `Me:` is the user (only the microphone was loud),
   `Them:` everybody else in the call (the speakers were loud; they are not told apart),
   `Both:` the two in turns too quick to separate; a paragraph also ends where the other
   side takes over. The labels come from loudness alone and can be wrong (with
   loudspeakers the microphone hears the others too), and there are none without the
   microphone, from a recording, or when they are switched off: then say "they" only when
   the content shows who spoke. Answer from the file and from what you know of the user's
   project. Read the file again for every question: it grows.

   **Pause and mark, when the user asks.** `live --pause` makes the session hear nothing
   until `live --resume` (a break, or a part that is not to be written down); each answers
   `paused` / `resumed` once the session says so. Nothing is sent or paid for meanwhile,
   and the pause counts as quiet: a session left paused ends by itself after its quiet
   minutes, so say that when the user pauses for long. `live --mark "<a few words>"`
   (or `live --mark` alone) puts a `📌` line into the transcript at this moment, for "mark
   this" or "remember this point"; it answers `marked`. All three answer `not_running`
   when no session runs.

   **The paragraphs, while it runs.** When the user says that every sentence comes out as
   a paragraph of its own (somebody who stops to think, or the user dictating), or that
   everything runs together: `live --change-paragraph-pause <seconds>` (0.5 to 5; 2 to 3
   for dictating) makes the running session end its paragraphs after that long a pause
   from then on. It answers `changed` with the new `paragraph_pause` (`not_running`
   without a session) and changes that one session only: what the next one starts with is
   the field on the page's Live tab, or `--paragraph-pause`.
3. **Stop it when the user says so** (or says the meeting is over): `live --stop --wait`
   asks the session to finish and returns its result in one step: `stopped`, the
   `transcript` file, `languages`, `delay`, `who`, `seconds_sent`, `cost_usd` (an
   estimate), the `row_id` of its History entry and its `title` (null unless an AI title
   was asked for and made; `notices` then says why there is none). Report those.
   `transcript` is null when nothing was said. With the AI title on, the answer comes a
   few seconds later than the stop, because the title is asked for first. The
   `live --wait` you left in the background ends with the same answer.

   **A name for it.** The session's History entry carries the name of its file,
   `live <date> <time>.txt`. When `title` is null (the AI title is off) and the user wants
   the session named, or keeps their meetings under names that say what they were about:
   read the transcript, give the `.txt` file a name with a short description at its end
   (`live 2026-12-06 09-00-00 - budget review.txt`, renamed where it is or moved to where
   the user keeps such files), then `rename "<old name>.txt" "<the new path>"`, so History
   shows the new name and the page's Live tab still finds the text. That costs nothing and
   sends nothing.
4. **When the background `live --wait` returns and you did not stop the session**, it ended
   another way; `message` says which, and the user may not know yet:
   - the user pressed Stop in the small window or on the page (`stopped`, no `message`):
     report as in step 3;
   - "Stopped by itself: nothing was said for N minutes": the meeting is over and nobody
     stopped it. Say so, report as in step 3 and offer what follows a meeting;
   - "nothing was heard in N minutes": it never heard a word, most likely because the call
     played through another output device. Say so plainly and offer `live --check`;
   - `failed`: pass `message` on (no credit, no connection for ten minutes, the session's
     process was closed from outside); `transcript` still holds the text up to there.
5. The live text is a draft. If the meeting was also recorded, offer the usual
   transcription of the recording afterwards: that one has the checks for lost speech.

| `status` | Exit code | What it means |
|---|---|---|
| `started` | 0 | `live --detach`: the session runs as a process of its own; `session` describes it. |
| `stopped`, `done` | 0 | The session ended (`done`: a `--from-file` recording played to its end). From the session's own command, and from `live --wait`. With `row_id`, `title` and `notices`. |
| `running`, `idle` | 0 | `live --status`: a session is running, or none is (`session` then describes the last one). |
| `stop_requested` | 0 | `live --stop` without `--wait` reached the running session; it finishes its last sentence and ends within seconds. |
| `checked` | 0 | `live --check`: what the speakers and the microphone gave in five seconds (`parts`: device by device, in words). |
| `paused`, `resumed`, `marked`, `changed` | 0 | `live --pause`, `live --resume`, `live --mark`, `live --change-paragraph-pause`: the running session was told; `session` describes it. A `message` on all but `marked` says the session has not confirmed it yet (`live --status` will show `paused`, or the new `paragraph_pause`). |
| `already_running`, `not_running` | 4 | A session is already running (one at a time: use it, or stop it first); nothing to stop, pause, resume, mark or change. `idle` with this code: `live --wait` when no session has ever run. |
| `failed` | 1 | `message` says why; `transcript` still holds what was written before. |

Never start a live transcript on your own, and never leave one running after the user said
the meeting is over: it listens to the room. The stop after quiet minutes is a net for a
session that was forgotten, not a way to end one: until those minutes have passed it still
listens. A session started without `--detach` runs inside your own command and ends with
it; use that only when the user asks for it. `live --from-file <recording>` plays a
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
