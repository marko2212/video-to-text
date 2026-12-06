# Live transcript: which functions of Cluely, of Claude and of open tools are worth taking

*2026-12-05, personal laptop, 20:43 to 21:06; §6 to §8 added 21:16 to 21:21. Asked by the owner the evening the live
transcript was first used on a real call. The first research
([live-assistant-research-2026-12-04.md](live-assistant-research-2026-12-04.md)) was about
products, prices and licences; this one is about functions. Nothing here was built when
it was written: §3 is a list of candidates for the owner to choose from.*

***Since then (2026-12-05, 22:10 to 22:45):** the owner chose A1 to A4, and they are built,
with the skill's text (A5): PROJECT.md §3 "Live transcript", the last five entries, says
how and why, and where the building differed from the notes in §6 below (speech is
counted from turns that became text or got none, not from every kept turn; no Windows
toast; the window was found to take the keyboard, and no longer does). §1.3 and §3 A
describe the state before that.*

**How it was made.** Four researchers read vendors' documentation, repositories, issue
trackers and reviews (more than 200 pages opened), one read Claude Code's documentation, Reddit
was read through ChatGPT (22 threads opened), and a sixth, told to distrust the others,
opened the pages behind fifteen claims this document leans on: twelve stood, three were
corrected, and the corrections are what is written here. Three things were tried on this
laptop (marked *[tried here]*). The researchers' full notes, with a URL beside every claim,
are outside the repository: `research_notes/Funkcije live asistenata za preuzimanje/` in the
workspace folder (`cluely-features.md`, `open-overlays.md`, `notetakers.md`,
`detection-autostop-language.md`, `claude-code-flow.md`, `claude-meetings.md`,
`reddit-chatgpt.md`, `provera.md`). The owner's "Claude" in the question was read as
"Cluely" (he dictates), and Claude's own functions were looked at as well (§2.4).

---

## 0. In one page

- **The pattern in what users say** (Reddit, Hacker News, reviews): a transcript pays off
  when it feeds the work that follows (who promised what, the next call, context for the
  coding assistant). Evidence that people keep using live answer suggestions is thin, and
  the same complaints come back everywhere: the answer arrives after the talk has moved
  on, capture that fails without saying so, recording that goes on after the call, and
  nobody told apart inside "them".
- **What this app already has that the others sell:** a live transcript without a bot,
  `Me:` / `Them:`, a question box, a copy button, History, and the part most of them lack:
  an assistant that answers with the client's code and documents at hand (Claude Code
  through the command line and the skill).
- **What is worth taking, in this order** (§3): (A) a session that can be left to Claude:
  it stops by itself, shows that it runs, survives the app that started it, and can be
  tested before the call; (B) questions in one click and marks in the transcript; (C) what
  comes after the meeting: the session's own sound kept for the accurate transcript, the
  outcome in one step, a living file per client.
- **What is not worth taking** (§4): answers that fire by themselves, reading the screen,
  hiding the window, a search index over meetings, an MCP server (for now).

---

## 1. The owner's three questions

### 1.1 If naming the languages saves no money, why name them

The price is the same either way ($0.017 per minute of sound sent; the live session
reports no tokens). What naming changes is which languages the model chooses between
for each stretch of speech.

- **His own first session is the evidence** (2026-12-05 18:18, a call in English, the
  languages field left empty): 5 of the 29 paragraphs came back with letters outside
  Latin, Cyrillic and Devanagari (PROJECT.md §5, read from the session's file as counts).
  The model judges each committed stretch by itself, and a stretch of one or two words is
  the hardest to place. With `sr, en, mk` named it has three to choose from.
- **Not yet seen:** a real call with the languages named. On the one synthetic Serbian
  clip of 2026-12-04, naming changed nothing in the text.
- **What OpenAI documents:** the sentence that naming "will improve accuracy and latency"
  stands beside the single `language` field of the older models; for the list `languages`
  (which `gpt-live-transcribe` takes) the documentation promises nothing, says nothing
  about what happens when no language is named, and the live model returns no detected
  language. Other vendors describe a named language as a bias, not a filter (Soniox:
  restriction only in a strict mode, and best effort; it "may still choose the 'wrong'
  language and transcribe using the wrong script"; AssemblyAI: one named language is the
  most reliable, several can still give the wrong one).
- **So:** keep the list, and keep it as short as the meetings are. Each language added is
  one more to confuse with its neighbours (Macedonian beside Serbian is already an open
  check, PROJECT.md §5). "Let it find out by itself" stays one click away: an emptied
  field in Settings, or `--any-language` for one session.

### 1.2 What happens in silence, and is the time right afterwards

Silence is not sent and costs nothing. The session's clock goes on through it, and a
paragraph's time is the time since the session started, so a paragraph after ten quiet
minutes is stamped ten minutes later.

- *[tried here, 20:50]* Ten minutes and six seconds of silence between two stretches of
  speech, through a whole session with a fake connection and throwaway folders: the file
  reads `(0:00) Before the break.` and `(10:06) After the break.`, and 6.4 of 610 seconds
  were sent.
- *[tried here, 20:58]* The capture on this laptop's own speakers and microphone, five
  minutes, nothing sent or kept (`clock_stats.py` in the workspace's review folder):
  the first sound came 1.0 s after the start (the two devices opening), and from there
  the session's clock was 0.00 s behind the wall clock at every half minute, 300.10 s
  counted in 300.16 s. The room was not silent (31 stretches of sound began), so this
  shows the clock with the microphone delivering all the time, which is the usual case.
  Ten real minutes in which no device delivers anything rest on the test above and on
  the aligner's own tests, not on a real ten minutes.
- Where it comes from in the code: while no device delivers, `live._Aligner` hands on
  silence for the time that passed; `PauseDetector.heard_ms` counts every frame, loud or
  not; while the connection is away the sound still moves the clock (`skip`).
- **What the time is not:** the time of day. `(10:06)` means ten minutes into the session;
  the file's name carries the start. A line at the top of the file with the start, or the
  time of day beside each paragraph, would be a small change if he wants it.

### 1.3 Can all of it be driven from Claude, without opening the page

Yes, today, and with the same settings.

| He says | What happens now |
|---|---|
| "my meeting starts, start the live transcript" | the skill runs `live` in the background; languages, delay and labels come from Settings (the page's database), then `.env`, then the app's own; an option overrides one of them for that session |
| "what did they just ask", "what do I answer" | Claude reads the transcript file (it grows) and answers from it and from the project |
| "stop" | `live --stop`; the answer names the file, the minutes sent, the cost and the History row |

Three things he asks for are **not** there:

1. **It does not stop by itself**, except after four hours (`--max-minutes`).
2. **Nothing shows that it runs** unless he asks (`live --status`), looks at the page, or
   opens the Background tasks panel of Claude's desktop app.
3. **Claude does not follow along.** It reads when asked. It is woken when a background
   command ends, so a session that stops by itself would bring Claude back with the
   result; today nothing ends it.

And one thing is not known: whether a command that Claude's desktop app runs in the
background survives the app being closed (the documentation does not say). The page
starts the session as a process of its own for exactly that reason; the command line
does not yet. All four are candidates A1 to A3 in §3.

---

## 2. What the others do

### 2.1 Cluely

Its documentation stops at December 2025 (changelog v1.90.1); the site says "v2" and shows
no dated notes for 2026.

| Function | What it is | For this app |
|---|---|---|
| Five one-click actions | "What should I say next", "Follow up questions", "Fact check", "Who am I talking to", "Recap", beside an Ask box | **take** as preset questions (B1): the question box exists |
| Dynamic Insights | questions and terms found in the transcript, shown as chips to click; the only thing that appears by itself | **take as a flag**, not as an answer (B3) |
| Modes | a saved system prompt plus files, switched per meeting ("Cluely for Sales") | **take** as a profile per client (C4); with Claude Code the project folder is the file set |
| Pre-call brief, "what you last talked about" | from Google Calendar attendees and earlier meetings | **take** the second half, from the Meeting folders (C3) |
| After the call | notes, next steps, a follow-up email draft, a public link | **take** as one step (C2); no public link |
| Automatic end | at the calendar event's end, or when the microphone changes | see §2.5 |
| Audio test | microphone level meter and a transcript preview before the call (2025-12-18) | **take** (A4) |
| Output language apart from the meeting's language | two settings | already so: the question box answers in the language asked |
| Reading the screen, invisibility, coaching scorecards, CRM | | not wanted |

What it stores: the transcript only, no audio. Where it is weak, by its own users
(Trustpilot 1.7 from 25 reviews, most about billing; journalists' tests): 5 to 10 seconds
per suggestion, generic or invented answers, wrong speakers, transcription that stops.

### 2.2 Open "Cluely-like" assistants

Natively (the most complete), Pluely, Project Raven, OpenCluely, Cheating Daddy, and nine
smaller ones. Licences rule most of them out as code (first research, §4); these are ideas.

- **Answering by itself is the hard part, by their own account.** Natively keeps "Auto
  Answer" off by default. Its test log lists 70 documented failures (56 fixed, 12 open):
  answers to "can you share your screen", to agenda items, to greetings; verdicts that
  were stale because somebody had spoken again; the other side's voice leaking into the
  microphone and taken for the user's. Pluely's default is to answer only "when a question
  is asked", with pace presets (wait about 0.8, 1.5 or 2.5 s after speech; at least 5, 15
  or 40 s between answers). OpenOats removed live suggestions in its 2.0 and transcribes
  after Stop.
- **Echo gate** (Raven): the microphone's sound is compared with what the speakers just
  played, and the leftover of the others' voice is dropped before the "You" stream is
  transcribed. This is the failure this app's `Me:` label can have with loudspeakers.
- **Context for an answer** (Raven, Natively): the opening of the meeting, a compressed
  memory of the middle, the last turns word for word; Natively's recap reads the last ten
  minutes.
- **After the call** (Raven): title, summary, action items with owner and deadline, a
  follow-up email, the share of talk by word count, "ask about all meetings".
- **Starting** (Raven, OpenOats 2.1): the app sees a Teams, Zoom or Meet window and offers
  to start ("Record this meeting?"); settings off, prompt, automatic.
- **Crash safety** (OpenOats): the sound is written to disk every couple of seconds.
- **What their users ask for most** (issue trackers; a weak signal, the fetch showed no
  reaction counts): the others told apart inside "Them"; control of language and
  vocabulary; their own system prompt; start by calendar or meeting detection. **What
  breaks most:** capturing system sound on Windows (two default devices, Bluetooth
  headsets switching to call mode), global shortcuts, models retired by the vendor.

### 2.3 Notetakers

Granola, Fireflies, Otter, Fathom, tl;dv, Krisp, Jamie, Tactiq, Teams Copilot, Zoom, Meet;
open: Meetily, anarlog (was Hyprnote), screenpipe, Speakr, OpenOats.

| Function | Who | For this app |
|---|---|---|
| "Catch me up" chips | Fireflies (Follow Up, Catch Up for the last minute, Summarize So Far, Action Items), anarlog (recap the last five minutes, what to ask next, action items so far), Tactiq, Teams, Zoom, Meet | **take** (B1) |
| The user's own notes lead the summary | Granola (typed notes merged with the transcript, each line traceable to quotes), anarlog (memo plus transcript) | **take** as marks (B2) |
| Bookmarks with a kind | Fireflies (action, important, concern; also by voice) | **take** (B2) |
| Templates per kind of meeting | Meetily publishes its files: sections with an instruction each, and an action table with owner, task, due date and **the transcript segment and its time**; Granola, Fathom, Fireflies have libraries | **take** the shape (C2), and add what none of them has: a rule for an owner or date nobody stated |
| Decisions, actions and open questions as separate lists | Meetily, Granola's recap pattern, Fathom's "questions to revisit" | **take** (C2) |
| A list of the questions asked in the meeting; a live alert on one's name | found in no mainstream tool (Teams marks name mentions after the meeting) | cheap here (B3, B4) |
| MCP servers | Granola, Fireflies, Otter, Fathom, Krisp, tl;dv, Read, Jamie, anarlog: list or search, get a meeting, get its transcript in pages; anarlog's edits are only proposals a person applies | not needed while the command line and the skill do it (§4) |
| Calendar for title and filing | Granola, anarlog, OpenOats | later, if ever |
| Speakers by name, renamed once | screenpipe, Speakr; the loudest complaint about every tool that lacks it | needs another engine (PROJECT.md §5 P5) |

### 2.4 Claude itself

- **Claude Meetings** (Anthropic, beta of 2026-11-12): Claude joins a **Google Meet** call
  as a visible participant, answers in the chat when somebody says "Claude", makes
  documents during the call, and leaves a meeting page with transcript, notes and action
  items. Team and Enterprise plans only; no Teams, no Zoom. Not usable for the owner's
  calls (a bot, the wrong platform, the wrong plan). The idea worth keeping: giving the
  assistant an order by voice during the call; with `Me:` this app knows an order came
  from his own microphone. A desktop recorder without a bot is only reported from
  reverse-engineered code ("Parka", Mac) and not confirmed by Anthropic.
- **Claude Code's own tools that fit this flow** (documentation, and this session's own
  tools): a background command has no time limit in a local session, is listed in the
  desktop app's Background tasks panel, where it can be stopped, and its end wakes Claude;
  `Monitor` wakes Claude on each line a command prints, for 30 minutes at most, then has
  to be armed again; `PushNotification` reaches the desktop, and the phone when Remote
  Control is connected; a `SessionEnd` hook could stop a session that Claude started; the
  status line can show an outside process, in the terminal (whether the desktop app shows
  it is not documented). Not documented: whether a background command survives the app
  being closed.

### 2.5 Starting, stopping, and showing that it runs

**No desktop tool documents a stop after two or three minutes of silence.** What they do:

| Tool | Rule |
|---|---|
| Granola | 15 minutes with no new audio; for a call without a calendar event it relies on the call app letting go of the microphone; asks "still there?" (Reddit: after 10 minutes) |
| Jamie | three signals at once: the meeting app no longer uses the microphone, the calendar event is in its last quarter, and silence (30 s by default, up to 5 min); without a calendar event a failsafe of 10 minutes; by default it only notifies |
| Pluely | 5 minutes of complete silence; every hour "Still transcribing?" with ten seconds to answer |
| Circleback, Wispr Flow | when the microphone is no longer in use; Wispr also a longest length of 2 hours |
| Teams' own recording | when everybody has left; four-hour pieces if somebody stays |
| Bots, for comparison | Nylas 5 minutes of silence, Clari 10, Recall.ai 60 |

- **Both failures are real.** Stopped too early: Granola after four to five minutes
  (partly a bug since fixed). Went on after the call: Otter (2024, hours of talk after a
  call mailed to every invitee; class actions followed), Fathom "till the next morning",
  and on Reddit a Granola user who answered "still there?" and then forgot it, so the next
  meeting went into the same note. A user of another tool: forgotten sessions that
  captured what was not meant to be captured were "the biggest frustration".
- **The settled design is two layers:** the end of the call (the meeting app lets go of
  the microphone) as the signal, silence only as the fallback, and a warning before
  stopping.
- **The end-of-call signal on this laptop** *[tried here, 20:59]*: the registry key that
  developers poll for it (`CapabilityAccessManager\ConsentStore\microphone`,
  `LastUsedTimeStop` zero while in use) is not kept up to date on this Windows build
  (10.0.26300): while a Python process of the app was capturing the microphone, no entry
  was in use, and the newest recorded use of any app was OBS on 23 September. What is left
  is listing the microphone's capture sessions per process through the Windows audio
  session interfaces; not tried. (`pycaw`'s ready-made listing covers playback only.)
- **Showing that it runs:** Jamie, a small floating window with Stop; Granola, a message
  in the call's chat; others, a tray icon. On Windows 11 a new tray icon lands in the
  hidden overflow until the user pins it (known behaviour, not checked today), so by
  itself it shows little. For a Python
  process without a console: `pystray` (LGPLv3, last release September 2023), toasts
  through `win11toast` (MIT) or `windows-toasts` (Apache-2.0), or a small always-on-top
  Tk window, which needs no new dependency (the first research measured that a Tk window
  can be left out of screen capture, §9).

### 2.6 What users say (Reddit through ChatGPT, 22 threads of 2026; reviews)

Ranked by how specific and how independent the reports are, not a poll:

1. decisions and actions with the right owner, moved into a task list;
2. asking across the history of calls (commitments, what changed);
3. a living file of context per client for Claude (a consultant with six to nine
   projects: a folder per project in git, a briefing that separates **confirmed facts,
   proposals and open questions**);
4. capture that does not depend on the host;
5. speakers told apart, also across meetings;
6. the transcript reachable by the assistant without copying (MCP, or plain files);
7. the follow-up email, reviewed by a person;
8. short notes steered by the project's context and the user's own jottings;
9. plain Markdown files in a folder;
10. help during the call when asked for, from the user's own documents (one clear case: a
    reply to a fee objection).

Called useless or annoying: long or wrong summaries (actions nobody agreed to, the reason
for a decision lost); capture that failed silently or lost the part before a crash; a
single "them"; suggestions that answer the previous question; an indicator in the way;
capture after the call. Two builders left automatic summaries out on purpose, because a
summary without the project's context is shallow.

---

## 3. Candidates, in the order recommended

Sizes: **S** up to half a day, **M** a day or two, with tests and documents. Each says
what exists and what is missing. None is started.

### A. A session that can be left to Claude (what the owner asked for)

- **A1. Stop by itself after N minutes without speech. S.** A setting in the sidebar's
  Live section, 10 by default, 0 for never; `--stop-after-quiet`; the status and the
  final answer say why it ended. The detector already knows when speech was last heard.
  *Why 10 and not 2 or 3:* silence costs nothing here (it is not sent), so waiting is
  free, while a stop in the middle of a meeting loses the rest (somebody shares a screen
  and everybody reads; a break; waiting for the others to join). Nothing documented for a
  desktop tool is shorter than 5 minutes (Pluely); Granola uses 15, Jamie 10. What the
  rule cannot catch: a video or music with words played after the call keeps it alive;
  that is what the four-hour limit and A3 are for, and what A6 would solve.
- **A2. `live --detach` and `live --wait`. S.** The command line starts the session as a
  process of its own, as the page does (`live.start_process`), so it outlives Claude's
  app, a compaction or a closed session; `--wait` ends when the session ends and prints
  its result, which is what wakes Claude. The skill then says: start detached, run the
  wait in the background, and when it returns report and offer the record of the meeting.
- **A3. A sign that it runs. S to M.** A Windows notification at start and at the end
  (with the reason), and a small always-on-top window while a session runs: a red dot,
  the minutes, the last words, a Stop button; left out of screen sharing; switched off in
  Settings for whoever finds it in the way. It belongs to the session's process, so it is
  there whether the page or Claude started it. This is also the "small window" of the
  first research's step 5.
- **A4. `live --check` and a "Test the sound" button. S.** Five seconds of listening that
  say, for the speakers and for the microphone, whether sound arrives and how loud. The
  commonest failure in every tool looked at is silent: the wrong output device, a
  headset that switched mode.
- **A5. The skill's text** for all of the above (in the same commit as the command line),
  and optionally a `SessionEnd` hook that stops a session Claude started.
- **A6. Stop when the call has ended. M, after a trial.** The better signal, and what the
  market settled on, but the cheap way to read it does not work on this laptop (§2.5).
  Needs half an hour in a real Teams call to see whether the capture sessions show Teams
  holding the microphone, also while muted. Until then A1 stands alone.

### B. Help during the call

- **B1. Preset questions. S.** Buttons over the question box, and the same words in the
  skill: what did they just ask, and what do I answer; catch me up on the last five
  minutes; what have we agreed so far; who owes what. One more only through Claude:
  check that claim (against the project's code and documents), which no product above
  can do.
- **B2. Marks. S.** `live --mark "text"`, a button and a field on the tab: a line with
  the time and a star in the transcript, written by the session itself (it stays the
  file's only writer). Through Claude: "mark this". The record afterwards treats marks
  as the strongest signal of what mattered.
- **B3. "A question for me", as a flag. M, off by default.** A `Them:` paragraph that ends
  in a question becomes an event: a chip on the tab, and a line a Claude session can
  watch (`Monitor`, armed again every half hour) to prepare an answer unasked. Never an
  answer that fires by itself: that is the part every tool gets wrong (§2.2), and the
  labels have not heard real speech yet.
- **B4. A word that calls him. S.** A notification when a chosen word (his name) is said
  by the other side; for long calls he half listens to.

### C. After the meeting

- **C1. Keep the session's sound. M.** The two sides as two channels in a file beside the
  transcript, written as it comes. It makes the accurate transcript possible without OBS
  (the live text is a draft; the recorded path has the checks for lost speech), it
  survives a crash, and a doubtful word can be listened to. A setting, off until he
  says so; the file is as confidential as any recording here. Whether the accurate
  transcript then carries `Me:` and `Them:` from the channels is a second step.
- **C2. The outcome in one step. S on the page; the skill already writes a record.**
  Decisions, actions (owner, due date, the time in the transcript; "not stated" where
  nobody said it), open questions, a follow-up message; one template file per kind of
  meeting; the share of talk on each side, which the labels give for free.
- **C3. A living file per client. S, in the private skill, not in the app.** Confirmed,
  proposed, open, owed; updated after each meeting, read before the next one ("what we
  last talked about").
- **C4. A profile per client. S.** Languages, names and terms, a sentence of context,
  under one name (`--profile`); Claude can draw the names from the project's documents.

### Only if the next real call shows the need

- An echo gate for the labels with loudspeakers (§2.2).
- Following a change of the output device during a session (PROJECT.md §5 P5; the
  commonest bug in the others' trackers).
- The others told apart (an engine with speaker labels; PROJECT.md §5 P5).

---

## 4. Not recommended

- **Answers that fire by themselves.** §2.2: the makers' own logs, Cluely's 5 to 10
  seconds, Reddit's "answers the previous question". B3 gives the useful half.
- **Reading the screen, hiding from screen sharing as a feature, typing for the user.**
  Not wanted (first research, R7 and R9).
- **A search index (embeddings) over meetings.** Claude Code reads the Meeting folders
  and History has search; an index is a second copy of confidential text to keep right.
- **An MCP server, for now.** The command line and the skill already give Claude
  everything, and `--wait` wakes it as an MCP task would. Worth another look if he wants
  the same from Claude's chat app or the phone, where a skill of Claude Code does not run.
- **Calendar, CRM, translation, a phone app.**

---

## 5. Open checks, cheapest first

1. The next real call with the settings of 2026-12-05 (PROJECT.md §5, "The first real
   use"): the labels, the paragraphs, the languages named.
2. One session with the languages named and one without, on the same kind of call: do
   the stray scripts go away. Free.
3. Whether a background command of Claude's desktop app survives closing the app. Free;
   decides how much A2 matters.
4. The microphone's capture sessions per process during a Teams call, muted and not
   (A6). Half an hour, free.
5. After a real session of an hour or more: the time of the last paragraph against the
   time of day (the file's name carries the start). Free; five minutes showed no drift.

---

## 6. Notes for whoever builds a candidate

*Written so that the reading of the code done for this research need not be done twice.
They are pointers and traps, not a design; each candidate still gets its own decision
entry in PROJECT.md §3 when it is built. Common to all: the owner's app runs from this
checkout, so build and try in a copy first; tests without network; README, the public
skill and the private skill change in the same pass as the command line.*

**A1, stop after quiet minutes.**
- The check belongs in `live.run()`'s loop, beside the `max_minutes` check, and ends the
  session the same way (`STATE_STOPPED`, a `message` that says why).
- **Count from the end of the last turn that was kept, not from the last loud frame.**
  `PauseDetector._spoke_ms` moves on every loud frame, also in a turn that is then
  dropped for holding under `LIVE_MIN_SPEECH_MS` of speech; a click, a cough or a
  notification sound would keep the session alive for ever. The commit step carries the
  moment (`Step.at`). Until a first turn, count from the start; a session that hears
  nothing for the whole time most likely listens to the wrong device, and the message
  should say so.
- While the connection is away the sound is not judged (`skip`), so those minutes are
  not "quiet"; an outage has its own end (`LIVE_RECONNECT_GIVE_UP_MINUTES`).
- Only for the capture source; a recording played with `--from-file` ends by itself.
- Where the value comes from: like the delay (`config.py` constant and setting
  `LIVE_QUIET_STOP_MINUTES`, a key in the `preferences` table, a number field in the
  sidebar's Live section, `--stop-after-quiet`). `live.chosen_settings()` returns a tuple
  of three today and is unpacked in `cli.py`, `app.py` and the tests: a fourth value
  touches all of them (a small dataclass would stop that happening again).
- Worth adding to the status: seconds since the last speech, so that the page and
  Claude can say "quiet for seven minutes, stops at ten".
- A warning two minutes before the stop (Jamie and Wispr Flow warn first) needs A3's
  notification.
- What it does not catch: a video, a podcast or a song with words after the call.

**A2, `--detach` and `--wait`.**
- `live.start_process()` already starts `cli.py live` as its own process without a
  console and in its own process group, waits until it is up, and leaves the session's
  answer in `process.json` and its messages in `process.log` in the state folder. It
  builds the child's command from five arguments only (languages, keywords, microphone,
  delay, who): `--prompt`, `--out`, `--no-history`, `--max-minutes` do not pass through
  it. For the command line, start the child with the caller's own arguments minus
  `--detach` (the `Popen` part lifted out of `start_process`).
- `--wait`: until `live.is_running()` is false, then print what the session answered
  (`process.json`), or the last status when it was not started detached. A session
  that was killed leaves no answer and a status that still says "running": say so
  rather than hang (PROJECT.md §5 P5 already lists "a History row for a session that
  was killed").
- Not known: whether a detached child outlives Claude's desktop app when the app kills
  its background commands (open check 3). Try before promising it in the skill.

**A3, the sign that it runs.**
- `tkinter` is in the app's Python (*tried here 21:17:* `import tkinter`, Tk 8.6), so the
  small window needs no new dependency. Run it as **its own little process** that the
  session starts and that reads `live.read_status()` once a second and calls
  `live.request_stop()` from its button: a fault in a window must not be able to end a
  meeting's transcript, and Tk wants a thread and a loop of its own anyway. It closes
  when `live.is_running()` turns false.
- Left out of screen sharing with one `SetWindowDisplayAffinity` call (first research,
  §9, measured on a Tk window on this laptop).
- A notification at the end matters most with A1 ("stopped after ten quiet minutes").
  Without a dependency it is clumsy; `win11toast` (MIT) in the `live` extra is the
  simple way. Decide when building.
- `live.py` stays Streamlit-free and should stay window-free too: a new module.
- CI has no display and may have no tkinter: guard the import, test what the window
  would show from a status dict, not the window.

**A4, the sound check.**
- `who_stats.py` and `clock_stats.py` in the workspace's review folder are the
  prototype: `live.capture()` for a few seconds, each piece's `sides` (speakers,
  microphone), the loudest RMS of each against `LIVE_SILENCE_RMS`.
- A loopback device delivers nothing while nothing plays, so "the speakers gave no
  sound" must be worded as "play something and try again", not as a fault.
- Whether a check can run while a session holds the devices was not tried.

**B1, preset questions.**
- `app._render_live_questions()` sends the whole transcript with every question
  (`ask.answer(said, question, key, model, chat)`). "The last five minutes" needs the
  text cut by the paragraphs' times; the same cut as a command (`live --tail 5m`) keeps
  a long transcript out of Claude's context when it only needs the end.
- The presets' wording and language are the owner's to choose (he asks in Serbian; the
  model answers in the language of the question).

**B2, marks.**
- The session is the transcript file's only writer and must stay so. A mark goes
  through the state folder, as Stop does (`LIVE_STOP_FILENAME`): `live --mark "text"`
  appends a line to a marks file, the runner picks it up in `look_after()` and writes a
  paragraph of its own at the session's current time.
- A mark must never be joined to a neighbouring paragraph (`LiveTranscript._say` joins
  turns of one or two words), carries no `Me:` / `Them:`, and `ask.py`'s prompt has to
  say what a mark is.

**B3, the question flag.**
- A `Them:` paragraph that ends in a question mark, taken only once the paragraph can
  no longer grow (the join rule adds to it for `LIVE_JOIN_GAP_SECONDS`), of four words
  or more (Natively: one-word remarks fooled its detector), not more often than every
  15 to 30 seconds (Pluely's pace presets). All three numbers want a real call.
- For Claude: a command that prints one line per flag, and one when the session ends
  or loses speech, to be watched with `Monitor`; a watch lasts 30 minutes at most and
  is stopped when it prints too much, so the skill has to arm it again and the command
  has to stay quiet.
- Waits for the labels to have been seen on real speech.

**B4, a word that calls him.** Match the beginning of the word, not the word (Serbian
declines the name), on the other side's paragraphs only.

**C1, the session's sound kept.**
- `_Runner.take()` sees every piece, with both sides when both devices are open. Two
  channels of 16-bit sound at 24 kHz are about 345 MB an hour uncompressed; compress
  with ffmpeg at the end when it is installed (the app's tests must still pass without
  it).
- A WAV file's header is only right once the file is closed: write so that a killed
  session still leaves a readable file (raw samples and a wrap at the end, or a flush
  every few seconds as OpenOats does).
- Keep writing while the connection is away: the stretches marked `⚠️` in the live text
  are exactly what the accurate transcript would recover.
- `data/live/` is ignored by git (*checked 21:17*) and has no cleanup; a recording there
  is as confidential as one in `uploads/`. Law and consent: first research, §10.
- `Me:` / `Them:` in the accurate transcript from the two channels is a second step.

**C2, the outcome.** The talk share needs a tally per session: `PauseDetector._side_ms`
is reset at every turn. Templates as small files the owner can edit; the rule none of
the tools has, to be written into each: an owner or a date nobody stated is written as
"not stated", never guessed.

---

## 7. Advice from the researchers that this document does not follow

- **"Warn at 3 minutes, stop at 5; stop sooner when Teams has let go of the
  microphone"** (the researcher on stopping). The second half rests on the registry
  signal that does not work on this laptop (§2.5). For the first half: silence is free
  here and an early stop costs the rest of the meeting, so the number is 10 and the
  owner can set it; the warning is kept as an option of A1.
- **"An MCP server with tasks is the most direct way to wake Claude when the meeting
  ends"** (the reader of Claude Code's documentation). The end of a background command
  wakes Claude as well (seen in this session several times), so `--wait` gives the same
  without a server to keep running.
- **A language model that judges whether a question was meant for the user; a rolling
  summary kept in the file's head; "ask all meetings" over embeddings** (the researcher
  on the open assistants). The first is the part their own logs show failing; the second
  solves the cost of a model that has to re-read a long transcript, which Claude Code
  does not have with a file it can read the end of; the third is §4.
- **Edits that the assistant only proposes and a person applies; a paged reading
  interface over MCP; titles and filing from the calendar; speakers renamed once** (the
  researcher on the notetakers). Claude does not edit transcripts here; paging is `live
  --tail` (B1); the calendar is later, if ever; renaming needs speakers told apart first.
- **A pre-call brief from the calendar's attendees; a hotkey that clears the session's
  context** (the researcher on Cluely). The brief is C3 without a calendar; there is no
  session context to clear, the transcript is a file.

## 8. Smaller ideas, kept so they are not lost

- **An order by voice.** A `Me:` paragraph that begins with a chosen word ("Claude,
  note that...") becomes an event for the Claude session, as people do with the bot in
  Claude Meetings. Whether the word is recognised in Serbian speech is not known; the
  names-and-terms field may help. An experiment, after B3.
- **The time of day** in the file: a first line with the start, or beside each
  paragraph.
- **A `SessionEnd` hook** that stops a session Claude started; **a notification on the
  phone** when a session ends by itself (Claude's `PushNotification`, with Remote
  Control connected); **a segment in the status line** of the terminal version.
- **Listening to a doubtful word** (Otter lets users click a word to hear it); needs C1.
- **Not taken on purpose: an hourly "still transcribing?" question** (Pluely, Granola).
  The Reddit case shows what happens: he answers yes and forgets it again.
- **Telling the other side** stays the owner's sentence; Granola and Krisp post a line
  in the call's chat, which this app cannot do from outside Teams.

---

## 9. Sources

Every claim's URL is in the notes named at the top. The pages this document leans on
most, each opened a second time by the checking reader:
docs.granola.ai/help-center/taking-notes/transcription ·
docs.meetjamie.ai/getting-started/auto-stop-recording ·
circleback.ai/releases/automatically-end-recordings-on-microphone-use ·
docs.pluely.com/features/listen-mode and /auto-responses ·
github.com/Natively-AI-assistant/natively-cluely-ai-assistant (docs/autopilot) ·
docs.cluely.com/feature/liveinsights.md and /changelog.md ·
developers.openai.com/api/docs/guides/realtime-transcription.md and
/api-reference/realtime-client-events ·
docs.useraven.ai/features/recording and the project's README ·
raw.githubusercontent.com/Zackriya-Solutions/meetily (templates) ·
guide.fireflies.ai (Live Assist) · docs.anarlog.so/chat.md ·
docs.soniox.com/stt/concepts/language-restrictions · pypi.org/project/pystray ·
uctoday.com/otter-ai-lawsuit-meeting-bot-recording-after-call ·
github.com/yazinsai/OpenOats/releases · claude.com/changelog/claude-meetings-beta ·
code.claude.com/docs (tools reference, desktop, hooks, statusline, scheduled tasks).

Not reached: G2 (403), Otter's and Read.ai's help centers (403), Glass by Pickle (the
repository is gone), reaction counts on GitHub issues. Reddit is ChatGPT's report of what
it opened; its thread list was not checked a second time.
