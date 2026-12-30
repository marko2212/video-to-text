# Live transcript mode: plan and specification

*Started 2026-12-04 (Friday) 23:19, personal laptop. The owner's order that evening: "document
everything, make a plan and a specification, then build it and do not stop until it is
finished; test freely; I am going to sleep". This file is the plan, the specification and
the running state of that work. **Read "Status" first**; it is updated after every step, so
a session that lost its memory (a compacted context, a new session) continues from it.*

Why this mode, what else exists and what was measured before any code:
[live-assistant-research-2026-12-04.md](live-assistant-research-2026-12-04.md).

---

## Status

Legend: `[x]` done and checked as described, `[~]` in progress, `[ ]` not started.

- [x] **P0. The probe** (2026-12-04 23:15): OpenAI's live model accepts Serbian (§2).
- [x] **M1. The engine and the command** — `live.py`, `cli.py live`, tests, real requests
      (23:34; README and the skill follow in M4).
- [x] **M2. The Live page** — a tab in the Streamlit app: start, stop, the growing text, copy
      (23:44, tests and a browser).
- [x] **M3. Ask about the meeting so far** — a chat under the live text, cost shown (23:44).
- [x] **M4. A finished session in History**, the Claude skill, README, PROJECT.md (23:51).
- [x] **M5. Review** — an independent read of the new code, fixes, `make check`, the
      no-ffmpeg test run. Stopped at 00:00 on 2026-12-05 by the usage limit with the
      review started; resumed at 10:28 and finished at 11:15: §5 lists the findings and
      what was done about each; 641 tests, 40 bugs put back and caught, a real session
      and the tab in a browser on the reworked engine.

Committed on the owner's word on 2026-12-05 (20:08; the settings and "who speaks" at
20:39) and pushed.

Added on the night of 2026-12-05: a session that ends by itself, is
started apart and waited for from the command line, shows a small window with Stop, and
a test of the sound (the log's third line; §3.4). Added on 2026-12-06: no languages by
default, the AI title when a session ends, History as the
last tab (the log's second line); and later that morning the pause that ends a
paragraph as a setting, Pause and Mark, the settings on a tab of their own (the log's
second line). All three were committed together on the owner's word of 2026-12-06
10:55 (one commit: they changed the same files). Added from noon of 2026-12-06 to
2026-12-08: how loud each side is, the pause changed while a session runs, a test of
the sound that moves, the small window in its versions 2 to 6, the names' field in the
Live tab's Settings box (the log's lines from there on). All of it was committed and
pushed on the owner's word by 2026-12-14.

**What is left is the owner's** (PROJECT.md §5, "The first real use of the live
transcript"): sound really played while somebody speaks, a real call, real Serbian
speech. §3 below is the plan as it was written on 2026-12-04; where the review changed
it, §5 says how and PROJECT.md §3 "Live transcript" says why.

**Log of the work** (newest first; one line per step, with the clock time read from the
clock):

- 2026-12-29 08:27 **A session's start, from about 7 s to about 3** (the owner at
  08:09: "speed up the session's start"). The session's process loaded `runs` and
  `titles`, and with them OpenAI's library, before it did anything; `cli.py` now
  loads them at the first use (`_on_first_use`), and a test fails if they come
  back. From the process's start to listening: 6.6 to 7.7 s before, 2.4 to 3.6 s
  after; the connection itself is 1.0 to 1.3 s of that (PROJECT.md §3 and journal
  2026-12-29).
- 2026-12-29 05:34 **The standing window after the owner's first try** (his
  message of 05:25). At a session's end `_go_idle(status, over)` at once: Start
  is back, `ended_line` under the row for 8 s (news until Start or ✕), and an
  open window keeps that session's transcript (`ended_session`). One kept
  `live_window_open` for every state, also at the app's start. `brief` says
  "0:00" while a session connects (`TITLE_CONNECTING`): the row is 406 pixels
  in every state. `_look_after`: every 250 ms while a start, a connection or
  the last words are waited for. Measured: `cli.py live --status` 2.9 to 4.2 s,
  `import cli` 1.87 s, OpenAI's library 1.12 s of it (PROJECT.md journal).
- 2026-12-29 05:05 **The window stands with the app** (the owner at 04:33,
  "do this" on the first step of the window as the front of the app).
  `live_window.py --stay`, opened by the page once a start of the app
  (`with_the_app`, Windows, `live_window_stay` on unless off). `ready()`: the
  same row with "Ready" and a green Start; `start_session()` →
  `live.start_process(chosen_settings())` in a thread; `_look_standing` turns
  to whatever session holds the lock (`_attach`) and goes back to the row 8 s
  after its end (`_go_idle`; news stays until Close). The last sessions under
  the arrow: `live.past_sessions`, `live.past_text`, `past_line`. One window:
  `window-app.lock`; `start()` and `show()` ask it and open no other; a
  session's own window leaves when it comes. Tried with `try_window.py
  --stay`: 406 pixels wide resting, listening and back, the right side in
  place (PROJECT.md §3 and journal 2026-12-29).
- 2026-12-29 04:26 **A larger button for the arrow; "Show the small window" on the
  Live tab** (the owner at 04:00). `small_buttons`: the arrow's button 8 characters
  (4), `_ARROW_ALONE_*` 1.7 / 0.8 / 0.2; the row 406 by 38 pixels on the work
  laptop. `live_window.show(pid)`: a window that lives holds `window-<pid>.lock`
  (`live.hold_window`, `live.window_is_up`) and takes `window-<pid>.show`
  (`live.request_window`, `live.window_asked`, `_Window._asked_back`); none alive,
  `start(pid)`. `main` takes the lock first, so a second process of one session
  asks the first to show and leaves. `app._show_live_window`, key
  `live_show_window`. Tried on made-up data: a hidden window asked back from
  another process; no window, two presses 0.4 s apart, one window after 3.4 s
  (PROJECT.md §3 and journal 2026-12-29).
- 2026-12-28 18:32 **The opened window as wide as its row every time; one large arrow
  in place of "Transcript ∨"; the dots at the row's left end** (the owner at 18:10,
  with a picture of a window wider than its row). A kept width is not taken back
  (`sized`: the kept height, the row's width); pulled wider it holds for the session
  (`_wide_by_hand`), and `_refit` follows the row both ways. `BUTTON_OPEN` and
  `BUTTON_SHUT` are names with the faces ∨ and ∧; an arrow alone is drawn large in the
  button's middle (`_ARROW_ALONE_*`), the button as wide as Pause. `BUTTON_MENU` is
  packed last (leftmost), its menu with left sides in line (`popup_under`). The row is
  382 by 38 pixels on the work laptop (427 before). Tried on made-up data against
  the code as it was (PROJECT.md §3 and journal 2026-12-28). The entries below
  describe the row as it was on their day.
- 2026-12-08 02:35 **The names' field is back, in the Live tab's Settings box** (the
  owner at 02:19: "put the names field back in Settings"). `PREFERENCE_KEYWORDS`
  (`live_keywords`) is read again: `chosen_settings().keywords` is what the box keeps
  (stored empty: none), else `LIVE_KEYWORDS`; `typed_keywords` reads what is typed
  (commas, semicolons or new lines between names, each once). A text area as tall as
  its names, stored on change; the line over Start says how many are given;
  `--keyword`'s help says `default: the page's Settings, else LIVE_KEYWORDS`.
  `live_keywords_shown` stays unread. 892 tests.
- 2026-12-08 02:08 **Three dots for the menu; the arrow after Transcript drawn; the
  bars of pause further apart; the opened transcript as wide as the row** (the owner
  at 01:54, with two cut-outs of his window). `BUTTON_MENU` (⋮, between Stop and ✕)
  opens the same menu under itself (`popup_under`, `_menu_pressed`, `_menu_by`); a
  second click closes it. The arrow is a drawn sign beside the word (`beside`, `sign`
  with a place); `_PAUSE_GAP` 0.5 (0.34). Opened with no size kept, the window is as
  wide as its row and grows down only; `LIVE_WINDOW_TEXT_CHARACTERS` is gone. The row
  is 549 by 46 pixels here, the opened window 549 by 467. Two new tests (890 in all);
  tried on made-up data with pictures.
- 2026-12-08 00:09 **Everything in the row at the right and the window grows to the
  left; Copy all in the row; the signs drawn; a menu at a right click; a hint over
  ✕** (the owner at 23:50 on 2026-12-07, after using the row of 23:28, with seven
  pictures). In the row, from the left: the dot, the time, the bars, Mark when it is
  on, **Copy all**, **Transcript ∨**, pause, stop, ✕, all packed at the right. The
  upper right corner stays whatever changes the window's width (`opened_at`,
  `_refit`) and is what is kept (`live_window_corner`; `live_window_at` is read
  where there is none yet). The pause, go-on and stop signs are drawn into the
  buttons' pictures (`sign`, `signed`). `_Menu` and `_Hint` are small windows of the
  app's own (`_Popup`): never the keyboard, out of captures when the window is;
  `menu_lines`, `close_hint`, `popup_at`. New in `config.py`: `LIVE_WINDOW_HINT_MS`,
  `LIVE_WINDOW_MENU_AWAY_SECONDS`. The page writes the two switches' boxes at every
  draw, so it shows what the menu changed. Tried on made-up data (PROJECT.md,
  journal 2026-12-08). 888 tests.
- 2026-12-07 23:28 **The row's buttons at the left and in a new order, every edge and
  corner pulls, a hollow arrow, a drawn scrollbar, a softer red** (the owner at 23:17,
  after trying the row of 22:45, with six pictures). In the row, from the left: the
  dot, the time (at least `_TITLE_CHARACTERS` wide), the bars, **Transcript ∨** / **∧**
  (before: ▼ / ▲), ⏸ / ▶ (before: ❚❚), ■ in a soft red; only ✕ is at the right. So
  the button that opens the transcript stands in one place whether the window is
  wide or not. The window has thin strips around all it shows (`_edge`, `_edge_row`),
  each pulling the sides it names (`_pull_begun(event, sideways, down)`, `_pulled`);
  the sides not pulled stay, and a pull from the left or from above also keeps the
  new place (`live_window_at`). The scrollbar is a canvas with a thumb whose round
  ends are pictures (`_Scroll`, `thumb`, `scrolled_to`): dragged, or clicked beside
  for a page; ttk's is gone. Tried on made-up data with generated drags on all
  eight edges and corners and on the thumb; one new test, one rewritten.
- 2026-12-07 22:45 **The window is one short row, grey, round and a little
  see-through, and is pulled larger and smaller with the mouse** (the owner at 22:23,
  with pictures of his window and of another program's, Cluely). What is always there
  is one row: the dot, for how long (`brief`), two thin bars for the levels in the
  sides' own colours, ❚❚ / ▶, **Transcript ▼**, a red ■, ✕. The line under it is
  there only while it says what is the matter (`shows_line`); the newest words are
  no longer in the closed window. Mark and Copy all moved over the opened text.
  Windows 11 rounds the window and draws its line (`round_corners`, DWM); the
  buttons are pictures with smooth round corners made pixel by pixel (`rounded`),
  because Tk has neither; `-alpha` 0.93 (`LIVE_WINDOW_OPACITY`). Open, the window
  has an explicit size, pulled by its lower edge, right edge or corner
  (`_pull_begun`, `_pulled`, `fitted`), kept as `live_window_size` and never under
  the row's width and `LIVE_WINDOW_TEXT_LEAST_LINES` lines. Tried on made-up data
  over a sheet of the try's own (the window is see-through); with the capture
  switch on, a capture of its place showed the sheet alone. Four new tests.
- 2026-12-07 20:30 **The window after he used it: a drag over the text selects, clearer
  borders, one button with an arrow, a wider text** (the owner at 20:19, with a
  picture). The drag was bound to the window itself, which in Tk hears of every
  press inside it, so a drag over the opened text moved the window; a press now
  counts as a hold only on a grip (`_gripped`, `_held`). The small buttons are
  lighter, each with a line around it and lighter under the mouse; the text is
  darker, lined, a size larger, with a text's pointer. **Transcript ▼** / **▲** at
  the right of the row replaces Show all / Show less. The opened text is
  `LIVE_WINDOW_TEXT_CHARACTERS` (84) wide and the window grows with it, moving left
  at the screen's edge (`_stay_on_screen` both ways). Tried on made-up data with a
  generated drag; three new tests.
- 2026-12-07 12:36 **A paragraph ends at the pause; the window opens, has a frame, a
  shortcut and a capture switch** (the owner's "da, kreni" of 12:03, after the first
  whole meeting on it that morning: 42:51, 185 paragraphs, three in four ending
  inside a sentence at a turn's 15 s). A commit step says whether its turn ended by
  its length (`Step.cut`); `LiveTranscript` then lets the next turn of the same side
  continue the paragraph when it began before the pause that is set (`pause`), ends
  such a paragraph where a sentence does from `LIVE_PARAGRAPH_SOFT_SECONDS` (30) on,
  inside a turn's text if need be (`sentence_break`), and at
  `LIVE_PARAGRAPH_MAX_SECONDS` (90) wherever a turn ends. The window: a one-pixel
  frame; **Show all** opens the whole transcript (`styled`, `grown`; **Copy part**
  for a selection; the wheel through the text's wrapped window procedure, because Tk
  drops it for a window without the keyboard); a shortcut registered with Windows in
  a thread of its own (`hotkey.py`, `Shortcut`; `Ctrl+Shift+Space`, or what
  `live_window_hotkey` names, or none) hides and shows it, and ✕ hides while there
  is one; `live_window_private` (on unless switched off) is asked at every look. 874
  tests; 36 bugs put back, 35 caught and one check found to do nothing and removed;
  the window built and shown on made-up data, its wheel and shortcut tried with the
  messages Windows sends. Not seen on a real call.
- 2026-12-06 19:10 **Mark in the small window off by default** (the owner, 18:58).
  `chosen_settings().window_mark` is true only when `live_window_mark` is stored as
  `on`; `ChosenSettings.window_mark` and `live_window.has_mark` on an unreadable
  choice are false. 815 tests; 6 of 7 bugs put back caught by them, the seventh (the
  window drawing Mark whatever was chosen) by building the window hidden: Pause and
  Copy all with nothing stored or `off`, Pause, Mark and Copy all with `on`.
- 2026-12-06 18:39 **The pause and the microphone into the box, no field for names,
  one line over Start** (the owner, 18:28). `_live_pause_input` and the microphone's
  box are drawn in `render_live_settings` only; the running view no longer has the
  pause beside its lines (the box stands over it, and its callback asks the running
  session as before). The names' field is gone, and `chosen_settings().keywords` is
  `LIVE_KEYWORDS` only (a stored `live_keywords` is not read); `--keyword`'s help
  says `default: LIVE_KEYWORDS`. The line over Start names the pause again. 815
  tests; 11 bugs put back, each caught; seen on a copy (port 8766, a pretend
  session): the pause raised in the box while it ran wrote `paragraph` = 2.
- 2026-12-06 18:18 **The live settings are one box on the Live tab** (the owner's "da,
  kreni" at 18:02 to the recommendation of 17:53). `render_live_settings` is drawn in
  a closed `st.expander("Settings", key="live_settings")`, first on the Live tab,
  idle and running, before anything that reruns the page; the Settings tab keeps the
  key, the AI title, Latin script and the working files. The names' field is in the
  box; its switch and `live_keywords_shown` are gone (a stored value is no longer
  read), and `--keyword`'s help no longer mentions it. Outside the box: the pause and
  the microphone. 816 tests; 12 bugs put back, each caught; seen on a copy (port 8766,
  a pretend session): the box stays open through a change, a running session and
  Stop.
- 2026-12-06 17:47 **The names' field hidden until asked for; Mark in the window can
  be switched off** (the owner, 17:37). `live_keywords_shown` not stored now means
  hidden, unless `LIVE_KEYWORDS` names some (`chosen_settings`). A new preference,
  `live_window_mark` (on until switched off on Settings, "Mark button in the small
  window"): the window reads it when it opens (`live_window.has_mark`, `small_buttons`)
  and leaves Mark out, keeping its size; `live --mark` marks either way. 816 tests; 10
  bugs put back, each caught; the window built hidden with and without Mark.
- 2026-12-06 12:27 **Levels, the pause changed while it runs, the names kept, a
  test that moves** (the owner's questions of 11:10 and his word at 11:44). The status
  carries `levels`: each device's loudest tenth of a second since the status before,
  in dBFS, under `speakers` and `microphone` (`recording` for a file), null while the
  session does not listen; the tab and the small window draw them as two bars. The
  pause that ends a paragraph is asked of a running session through a `paragraph`
  file in the state folder (`request_paragraph_pause`, `--change-paragraph-pause`,
  answer `changed`); its field moved from Settings to the Live tab and stands beside
  the running session too. The names typed on the tab are a preference
  (`live_keywords`), read by the command line as well, and Settings can hide their
  field (`live_keywords_shown`: no names are given then). The page no longer waits
  for the sound check: it starts it (`start_check`), shows what the check writes into
  `check.json` while it listens (the seconds left, the levels) and takes its answer
  (`check_answer`). Mark left the tab; it is in the small window and on the command
  line. Tried with a pretend connection and on this laptop's devices: by commands, on
  the page, in the window. 813 tests; 64 bugs put back, each
  caught. Reasons: PROJECT.md §3 Live transcript, from "What is set for one session
  stands on the Live tab" on.
- 2026-12-06 10:35 **The pause that ends a paragraph, Pause and Mark, Settings on a
  tab** (the owner's word at 09:38, after dictating to it: 13 paragraphs in 1:41). The
  pause detector's pause is a setting (`LiveRequest.paragraph_pause`, 0.5 to 5 s,
  default 1; Settings, `LIVE_PARAGRAPH_PAUSE`, `--paragraph-pause`); the limits at 15 s
  and 30 s stay. A session is paused through a `pause` file and a moment marked through
  a `mark` file, both in the state folder beside `stop`; while paused the sound only
  moves the clock, the open turn ends at the pause, and a pause counts as quiet. The
  transcript gets `⏸️`, `▶️` and `📌` lines, each written after every turn that began
  before it. The status carries `paused` and `paragraph_pause`; `--pause`, `--resume`
  and `--mark [TEXT]` answer `paused`, `resumed`, `marked`. The sound check answers
  device by device (`parts`, what was heard first). The small window has Pause, Mark
  and Copy all (through Windows' clipboard: Tk's was empty once the window had
  closed). On the page the settings are a fourth tab, the last session is one closed
  line when the page is opened anew, and `rename` takes a live transcript's entry.
  Tried with a pretend connection: by commands, in the window, on the page. 784
  tests; 47 bugs put back, each caught. Reasons: PROJECT.md §3 Live transcript, from
  "Settings is a tab of its own" on.
- 2026-12-06 09:20 **No languages by default, a title when a session ends, History
  last** (the owner's word at 08:54: "do all the proposals"). `DEFAULT_LIVE_LANGUAGES`
  is empty (the owner's `sr, en, mk` are in his own Settings); a session's command asks
  for the AI title after its History row, when that setting is on or `--title` is
  given, and its answer carries `title` and `notices`; `live --wait` waits for the
  answer up to three minutes, and only while the session's process is there; the tabs
  are Transcribe, Live, History, and the sidebar is shorter. Tried with a pretend
  connection and a made-up title: the wait returned with the title 20 s after the
  start of a ten-second recording, and 2 s after a session's process was killed. 744
  tests; fifteen bugs put back, each caught. Reasons: PROJECT.md §3 Live transcript,
  the last four entries.
- 2026-12-05 22:45 **A session that can be left alone (candidates A1 to A4 of the
  research, on the owner's word at 22:10).** It ends by itself after ten minutes
  without speech (`--stop-after-quiet`, Settings, `LIVE_QUIET_STOP_MINUTES`; the status
  carries `quiet_seconds` and `quiet_stop_minutes`); `live --detach` starts it as a
  process of its own and `live --wait` returns when it is over, with its result; a
  small window (`live_window.py`, its own process, found by the status's new `pid`)
  shows that it listens and has Stop; `live --check` and **Test the sound** say what
  the speakers and the microphone give. Built in a copy, 732 tests (677 before), both
  full runs; tried on this laptop's devices with a pretend connection: started apart,
  seen from another command, ended by itself after 31 s with `--stop-after-quiet 0.5`;
  the window photographed in each state, missing from a screen grab once it is taken
  out of capture, and no longer taking the keyboard (it did, at first). §3.4 below
  has the command as it is now; the reasons are in PROJECT.md §3 "Live transcript",
  the last five entries. Not tried: a real call, Claude's app closed while a session
  runs, Teams' own sharing.
- 2026-12-05 21:05 **Research on what to take next; two checks of the clock; nothing
  built.** Asked by the owner: which functions of Cluely, Claude and the open tools are
  worth having here. The answer and the list of candidates (a stop after quiet minutes,
  the session as its own process from the command line, a sign that it runs, a sound
  check, preset questions, marks, the session's sound kept) are in
  `live-features-research-2026-12-05.md`; PROJECT.md §5 P5 carries the list. Checked on
  the way: ten minutes of silence in a session give the next paragraph the time
  `(10:06)` and send nothing (fake connection); on this laptop's real devices the
  session's clock stayed 0.00 s behind the wall clock over five minutes. Found: no
  session ends by itself short of four hours, and the registry does not show who holds
  the microphone on this Windows build.
- 2026-12-05 20:33 **Who speaks, and the settings in the sidebar.** Each paragraph
  begins with `Me:`, `Them:` or `Both:`, told from which of the two devices was loud
  (§3.2), and a turn ends where the other side takes over. The languages (`sr, en, mk`
  unless set; none unless set since 2026-12-06), the model's delay and the labels are in Settings in the sidebar, kept in
  the `preferences` table, and the command line reads them too (`live.chosen_settings`):
  this replaces "the tab remembers the last start" of 19:59. New: `--who` / `--no-who`,
  `LIVE_WHO`, `LIVE_LANGUAGES=any`, `who` in the status and the answer. 677 tests,
  54 of 54 bugs put back were caught; nothing of it has heard real sound, and no request
  was made. Why: PROJECT.md §3 Live transcript.
- 2026-12-05 19:59 **Fuller paragraphs, and a tab that remembers.** From the numbers of
  that first session: the pause that ends a turn is 1 s (was 0.7 s), and a turn of one or
  two words within four seconds of its neighbour shares its paragraph (after it, or ahead
  of what follows). The file's blank line now comes ahead of a paragraph, so the last one
  can grow and the file is still only appended to. The Live tab keeps the languages and
  the delay of the last start and offers the delay; status and answer say `delay`. 656
  tests, 27 of 27 bugs put back were caught; no session has run with it yet. Why each
  number: PROJECT.md §3 Live transcript.
- 2026-12-05 18:38 **The owner's first real session (18:18, 4:35, a call in English) and
  "Copy all".** He found that it works and asked for a copy button that does not scroll
  away with the text: `app._copy_all_button`, an inline component over the box (PROJECT.md
  §3 Live transcript says why it is one, and why it is registered at each draw). Built in
  a copy of the tree while his app ran from this one; tried in a browser on a pretend
  session; 642 tests, with and without ffmpeg. What his session showed (counts only) and what it
  leaves open: PROJECT.md §5. Open from it: languages left empty gave words in other
  scripts; many one-word paragraphs.
- 2026-12-05 12:06 **State handed over before the session's context is compacted** (the
  owner asked for it). Nothing is running and nothing of the build is half done.
  *Waiting for the owner:* (1) his word to commit; (2) the first real use (PROJECT.md §5).
  *For whoever commits:* the working tree has 18 changed and 7 new files, all of this
  build, **except that `docs/PROJECT.md` also carries edits of an earlier session dated
  2026-11-25 that were never committed**; they go in with it unless the owner says
  otherwise (ask). The repo's rules: Conventional Commits, no AI trailer, README and the
  skill in the same commit as the command line; before a push the run without ffmpeg. A
  split that fits: `feat(live): live transcript of a meeting` (code, tests, `pyproject.toml`,
  `uv.lock`, `Makefile`, `.env.example`, `.gitignore`, README, the skill, `CLAUDE.md`), then
  `docs: live transcript research, plan and review` (the three documents). *Kept outside
  the repo,* because the session's scratch folder does not last: the mutation script, the
  synthetic clips and the helper scripts of the checks, with a README, in the workspace
  under `research_notes/Live review 2026-12-05/`. *Also done outside the repo, committed
  and pushed:* the owner's personal skill (section "Transkript uživo"), a lesson in his
  playbook for Claude tools (a job left overnight also stops on the usage limit), a line
  in his examples file.
- 2026-12-05 11:15 **M5 closed.** After the fixes: (a) each of 40 bugs put back, one
  at a time, in a copy of the code (`mutate.py`, kept in the workspace under
  `research_notes/Live review 2026-12-05/`): 40 caught, none missed; two tests were
  added for it (Stop behind a turn without text, an event that cannot be handled). (b)
  Real API, scratch folders, about $0.03: the one-minute English clip (status from
  another process `running`/`connected`, a second start `already_running`, `--stop`: 8
  paragraphs, $0.0068 for 24 s sent); closing a session took about four seconds, so
  `LIVE_CLOSE_TIMEOUT_SECONDS` 1 was added (the Serbian clip then ran 27.1 s for 23.95 s
  of sound, 28 before); the Serbian text as at 23:58, the switch back from English now
  "emailing neko pitanje"; `--quiet` kept the text off standard error. (c) The capture
  source on this laptop's devices, numbers only, a two-second stall in the reading:
  speakers alone 6.80 s of sound in 7.21 s, with the microphone 6.50 s in 7.13 s (the
  difference is the devices' set-up), pieces of 100 to 200 ms and one of 2,000 ms for
  the stall, no silence made up; loudness 0 at the silent speakers, 1 to 79 at the
  microphone. (d) The tab in the browser pane on the isolated copy (port 8765): a
  command-line session shown growing (233 → 664 → 825 characters), a question answered
  by `gpt-5.4-nano` ("Budžet je 42.000 evra.", under $0.0001), Stop (the model
  stayed nano, the questions stayed, Download offered); Start from the page with
  `SR; en` and the microphone off: "Listening since …" in four seconds, `languages`
  `sr`, `en` in its status, 1.4 s of some system sound sent ($0.0004, no text), Stop,
  "Nothing was said in it.", the fields as typed. (e) `make check`: 641 passed; without
  ffmpeg on the path: 641 passed. Documents brought in line (README, the skill,
  PROJECT.md §3, §4, §5 and its journal, this file). The preview server is stopped and
  its entry is out of the workspace's `.claude/launch.json` again; no session, no
  ffmpeg left running.
- 2026-12-05 10:59 **The review's findings are fixed in the code, with tests** (§5 lists
  them; each was re-read in the code first). `live.py`: the room's level from the quiet
  end of the last 10 s (`LIVE_NOISE_FACTOR` 3 → 2, `LIVE_NOISE_WINDOW_MS`,
  `LIVE_NOISE_WARMUP_MS`), `PauseDetector.skip`; `_Aligner` (the two devices mixed by what
  each delivered; no silence made up after a stall); `LiveTranscript` (`settle`, late
  texts, `⚠️` notes not counted as paragraphs, lines the file refused tried again, a
  failing listener dropped, `commit_refused`); a reader thread that survives an event it
  cannot handle; reconnecting without blocking the loop (growing waits to 15 s, one `⚠️`
  per outage, give up after 10 minutes, `connected` in the status); the renewal opens the
  new session before closing the old; state `starting` and a `failed` status when the
  start fails; the final status and the deletions tried again against a reader; an
  unexpected exception ends the session as `failed` with its text; the lock tried for
  half a second; the key out of `repr`; `start_process` (`--option=value`,
  `--any-language`, `--no-keywords`, `--quiet`, the key as `LIVE_API_KEY`, a child that
  never took the lock is killed). `cli.py`: those three options, the handed-over key.
  `config.py`: the new constants, `LIVE_LANGUAGES`/`LIVE_DELAY` read with capitals,
  spaces and semicolons, `live_api_key`. `ask.py`: one retry and 45 s, the cut at a whole
  paragraph. `app.py`: cleanup refused while a session runs, "Connecting…" and "the
  connection is away" on the tab, answers saved before anything is drawn, an unreadable
  status no longer wipes them, no request over an empty transcript, the tab's widgets keep
  their values through Start and Stop, a moved transcript is said to be gone. `Makefile`:
  `sync-local` keeps the `live` extra. Tests: 639 pass (595 before), the engine's 62 five
  times in a row; lint clean. Still to do: mutation checks of the new tests, a real
  session on the reworked engine, the documents (§5 "Documents"), `make check`, the run
  without ffmpeg.
- 2026-12-05 10:28 Resumed on the owner's word ("kreni ponovo ... završi sve"). The two
  reviewers continue from where they were stopped; nothing else changed overnight (24
  changed or new files, port 8765 free, the scratch folders as left).
- 2026-12-05 00:00 **Stopped by the usage limit.** Reviewers stopped before returning
  anything; the preview server of the isolated copy stopped, its `live-isolated` entry
  taken out of the workspace's `.claude/launch.json`.
- 23:58 **Serbian, on synthetic speech.** No Serbian voice is installed on this laptop,
  so a 24-second clip was made with OpenAI's speech synthesis (`gpt-4o-mini-tts`, five
  Serbian sentences with a date, an amount and two names, one English sentence in the
  middle) and played through `live --from-file` twice on scratch folders: with
  `--language sr --language en` and with no language named. Both runs: 24 s sent, 2
  paragraphs, about $0.007 each (the clip about a cent). The Serbian came back **in
  Latin script with its diacritics and with every word right** ("petnaesti decembar",
  "dvanaest hiljada evra", "Milica će do četvrtka završiti testiranje"), the English
  sentence right, and **one error at the switch back from English to Serbian inside one
  stretch of speech**: "Ima li neko pitanje" came out as "Email ineko pitanje" (named
  languages) and "Email  neko pitanje" (none named). Naming the languages changed
  nothing else. This is a clean synthetic voice: a real meeting is still unmeasured.
  Seen in the session's standard error on this laptop: Python's warning "Bad
  certificate in Windows certificate store" when the WebSocket's TLS context loads the
  system store (one broken certificate on this machine; the connection is not
  affected). `pyproject.toml`: the comment on `audioop-lts` now says that `live.py`
  needs it too on Python 3.13 (this machine runs 3.13.7; the module left the standard
  library there).
- 23:55 The whole suite with ffmpeg taken off the path, as on the build server: 595
  passed. Two independent reviewers are reading the new code (one: `live.py`, the
  command, the locks; the other: the Live tab, `ask.py`, settings, and every statement
  of README, the skill and PROJECT.md against the code). Their findings land in
  the scratchpad (`review-a/findings.md`, `review-b/findings.md`) and, once checked,
  here. Still open after them: fixes, the last `make check`, the preview server of the
  isolated copy (port 8765) stopped and its entry taken out of the workspace's
  `.claude/launch.json`.
- 23:51 **M4 documents.** README (a feature line, the section "Live transcript", the
  `live` row and its statuses in "Command line", the `LIVE_*` settings), `.env.example`,
  the repository's Claude skill (section "A live transcript"), `docs/PROJECT.md` (§1,
  §2 modules and flow, §3 "Live transcript" with the reasons, §4, §5 "The first real
  use", P5 leftovers, the journal), `CLAUDE.md` (`live.py` is Streamlit-free and a
  session is its own process; `make sync-live`), the `live_*` settings in the `Settings`
  docstring. Lint clean.
- 23:47 **History.** A session that wrote text gets a History row when it ends
  (`live.save_to_history`: named after the transcript file, model `gpt-live-transcribe`,
  the session's length, the estimated cost in the shape a run's cost is saved in);
  `live --no-history` skips it; the result carries `row_id`. `make check` green, 595
  tests. A heredoc broke two test strings on the way (the known backslash trap); scripts
  are written with the Write tool from here on. Next: README, the skills, PROJECT.md,
  then the review.
- 23:44 **M2 and M3 work, in tests and in a browser.** `app.py`: a third tab, "Live",
  offered only where the folder source is (local files allowed and the server on
  loopback: an existing test caught that a hosted copy must not listen to its server);
  Start (languages, names and terms, microphone on or off) starts `cli.py live` as its own
  process through `live.start_process`; the running session is drawn by a fragment every
  second (`st.code` in a 420 px box that follows the newest text, the unfinished tail
  under it, time, minutes sent, cost); Stop; the last session with Download. `ask.py` and
  the question box under the transcript (`gpt-5.4-mini` by default, cost shown).
  New tests: `tests/test_app_live.py` (15), `tests/test_ask.py` (6); `make check` green,
  593 tests. Checked in the browser pane on a copy of the app with scratch folders
  (port 8765, `run_isolated.py` in the scratchpad), real API, about $0.015: a one-minute
  session started from the command line appeared on the tab; in 9 s the box went from 4
  to 7 paragraphs while a whole-block selection stayed and widened (181 to 342
  characters, the same DOM node, copy button there); Stop on the page ended it (11
  paragraphs, Download, the question box); a question in Serbian about the English text
  was answered in Serbian and correctly ("Budžet je 42.000 eura, a sastanak počinje u
  9:30."), $0.0003; Start on the page (microphone off, silent speakers) started a session
  in 3 s, Stop ended it, "Nothing was said in it.", no file left. `data/live/` added to
  `.gitignore`. The real `data/` was not touched. Next: M4 (History, README, skill).
- 23:34 **M1 works end to end.** `cli.py live` added (start, `--stop`, `--status`, options
  over the `LIVE_*` settings, Ctrl+C and Ctrl+Break end it cleanly). Tests: `tests/test_live.py`
  (35) and nine more in `tests/test_cli.py`; `make check` green, 571 tests then, 572 now.
  Checked against the real API with scratch `DATA_DIR`/`TEMP_DIR`/`UPLOAD_DIR`, about
  $0.01 in all: (a) the 10 s English clip through `--from-file`: three paragraphs with
  times, the right words, `seconds_sent` 10.0, $0.0028; (b) the capture source on this
  laptop: speakers and microphone open, 4.00 s of sound in 4.16 s, silence is loudness 0
  (speakers) and 1 to 3 (microphone), nothing sent; a real 9-second session on the silent
  speakers: opened, sent 0 s, cost $0, stopped by `--max-minutes`; (c) a one-minute clip
  running in one process, `live --status` from another (running, 2 paragraphs, the
  unfinished tail), a second `live` refused (`already_running`), `live --stop`: the
  session finished its open turn, wrote 5 paragraphs, freed the lock. A session in which
  nothing is said leaves no file. Not checked: sound really played through the speakers
  (the house is asleep), a real voice at the microphone, Serbian speech.
  Next: M2, the page.
- 23:27 `live.py` written (pause detector, mixer, capture and file sources, the session,
  the transcript writer, lock, status and stop files, `run`); lint clean, imports. Constants
  and settings in `config.py`, `LiveError`, `checkpoints.try_lock` made public,
  `websockets` 17.4 and the `live` extra (PyAudioWPatch 0.2.12.9) in `pyproject.toml`,
  `uv.lock` and the Makefile (`make sync-live`); installed, the offline engine kept. On
  this laptop: one output (Realtek speakers) and a microphone array, both 48 kHz stereo;
  loopback and microphone streams opened and delivered 3.00 s of frames in 3 s. Next: tests.
- 23:19 Plan and specification written (this file). Keep-awake requested for the session.
- 23:15 Probe run against the real API, about $0.004 (§2).

---

## 1. What is being built

**The owner's requirement** (his words, 2026-12-04, summarised): during a meeting the tool
writes out everything that is said, live; he can select all of it and copy it into any AI
chat at any moment; only the sound matters, not the screen; OpenAI's live model is fine even
at its price; a chat inside the tool over the transcript so far is nice to have.

**In scope**

| # | Deliverable | Milestone |
|---|---|---|
| 1 | Sound of the meeting (what the speakers play, plus the microphone) captured on Windows without OBS, a virtual cable or a bot | M1 |
| 2 | That sound streamed to `gpt-live-transcribe`; text within about a second of the speech | M1 |
| 3 | The final text appended, with times, to a plain text file while the session runs | M1 |
| 4 | `cli.py live`: start, `--stop`, `--status`; one JSON object at the end; the same contract Claude Code already drives | M1 |
| 5 | A recording played at real speed as the source, for tests and for trying the engine on known audio | M1 |
| 6 | A "Live" tab on the page: Start, Stop, the growing transcript in a block that keeps the selection and has a copy button, minutes and cost so far | M2 |
| 7 | A question box under it: the answer comes from a chat model that is given the transcript so far; its cost is shown on the tab (it lives in the browser session only) | M3 |
| 8 | A finished session saved to History (text, minutes, cost), if History takes it without changes to its other rows | M4 |
| 9 | README, the Claude skill, PROJECT.md | M4 |

**Out of scope for this build** (each is written down, none is started):
a window hidden from screen sharing (the owner: not needed now; measured possible from
Python, research §9); a second engine (Soniox); "me" and "them" as separate lines (it needs
two sessions and doubles the price); reading the screen; a desktop package.

---

## 2. Facts verified before coding

**The probe, 2026-12-04 23:15** — a scratch script outside the repo, the real key read
in-process and never printed, a 10-second synthetic English clip (Windows speech synthesis);
about 13 seconds of audio billed, roughly $0.004.

- Connection: `wss://api.openai.com/v1/realtime?intent=transcription`, header
  `Authorization: Bearer <key>`. The first event is `session.created`; **its default
  `turn_detection` is `server_vad`**, so the `session.update` below is required.
- `session.update` that the API accepted (answered with `session.updated`):

  ```json
  {"type": "session.update",
   "session": {"type": "transcription",
     "audio": {"input": {
       "format": {"type": "audio/pcm", "rate": 24000},
       "transcription": {"model": "gpt-live-transcribe",
                         "languages": ["sr", "en"], "delay": "low",
                         "prompt": "...", "keywords": ["..."]},
       "turn_detection": null}}}}
  ```

- **Serbian is supported.** `languages: ["sr"]`, `["mk"]`, `["hr"]`, `["bs"]`,
  `["sr", "en"]` and the three-letter `["srp"]` were all accepted. An invalid code is
  refused with `invalid_value`, and the refusal lists what is supported: `af ar az be bg bs
  ca cs cy da de el en es et fa fi fr gl he hi hr hu hy id is it iw ja kk kn ko lt lv mi mk mr
  ms ne nl no pl pt ro ru sk sl sr sv sw ta th tl tr uk ur vi zh` (58 codes). How *well* it
  hears Serbian is not known: that needs real Serbian speech.
- `delay`, `prompt` and `keywords` are accepted on `gpt-live-transcribe` (the API reference
  says `delay` is only for another model; the guide and the API itself disagree with it).
- Audio goes up as `{"type": "input_audio_buffer.append", "audio": <base64 PCM16 mono
  24 kHz>}`, in pieces of 200 ms (9,600 bytes).
- Text comes back as `conversation.item.input_audio_transcription.delta` (`item_id`,
  `delta`), **one word at a time, 0.4 to 0.8 s after the word was spoken**, while audio is
  still being sent.
- `{"type": "input_audio_buffer.commit"}` ends a turn: `input_audio_buffer.committed`
  (`item_id`, `previous_item_id`) follows at once, and
  `conversation.item.input_audio_transcription.completed` (`item_id`, `transcript`) about
  0.6 s later with the whole turn. The deltas before the commit carry the same `item_id`.
- A commit with less than 100 ms of audio is refused: error code
  `input_audio_buffer_commit_empty`.
- The app must decide where a turn ends: the live model has no server-side turn detection
  (OpenAI's guide: "Use client-side VAD to detect the end of speech").
- Price $0.017 per minute of audio sent; a Realtime session lasts at most 60 minutes
  (OpenAI's Realtime guide), so a long meeting needs a reconnect.

**Added 2026-12-05, from OpenAI's documentation** (read by a researcher and opened a
second time by a checking reader; not probed against the API; the reference page is
about a million characters and only its first tenth was read):
- The list `languages` is supported by `gpt-transcribe` and `gpt-live-transcribe`; the
  single `language` belongs to the older models, and the two are not to be sent
  together.
- The sentence that naming the language "will improve accuracy and latency" stands
  beside the single `language`. For the list nothing is promised, and no page says what
  the live model does when no language is named.
- `gpt-live-transcribe` "doesn't return detected-language predictions"
  (`gpt-transcribe` does), so the app cannot learn from the session which language a
  stretch was taken for.
- The prompt may be used for "selecting a preferred writing system for a language":
  a way to ask for Serbian in Latin script at the source, beside `SERBIAN_LATIN`, which
  rewrites afterwards. Not tried.
- The guide says to test code-switching and each target language oneself.
- What the owner's own session showed without languages named, and why the list stays:
  `live-features-research-2026-12-05.md` §1.1.

**The environment, same evening:** `websockets` is not installed (tornado is, through
Streamlit); numpy and `audioop` (the `audioop-lts` backport) are; PyAudioWPatch is not;
GNU Make 4.4.1 and uv 0.8.13 are available; the owner's app was not running (nothing on
port 8501), so edits reload nothing.

**PyAudioWPatch** (README and example read 2026-12-04): a PyAudio fork for Windows whose
WASAPI output devices appear again as input ("loopback") devices;
`get_default_wasapi_loopback()` returns the one of the default speakers; a stream is opened
with the device's own channel count and sample rate and a callback that receives raw
frames.

---

## 3. Design

```
 speakers (WASAPI loopback) ─┐
                             ├─ mix, mono 24 kHz, 200 ms pieces ─┐
 microphone ─────────────────┘                                   │
 or: a recording through ffmpeg at real speed ───────────────────┤
                                                                 ▼
                                   pause detector (loudness per 100 ms)
                                     speech → send, quiet → hold back
                                     pause or longest turn → commit
                                                                 ▼
                              OpenAI live session (one WebSocket)
                                deltas → the unfinished tail
                                completed → a final line, in commit order
                                                                 ▼
        data/live/live <date time>.txt  ← "(M:SS) text" paragraphs, appended
        temp/live/status.json           ← minutes, cost, last line, tail (for the page)
        temp/live/session.lock          ← held and locked while a session runs
        temp/live/stop                  ← written by `live --stop` or the page's Stop
```

### 3.1 Modules

| File | Role |
|---|---|
| `live.py` (new) | Everything above, UI-free and Streamlit-free: the pause detector, the mixer, the two sources, the session with OpenAI, the transcript writer, the session's status and stop files, `run()` |
| `ask.py` (new, M3) | One chat request that answers a question from a transcript; returns the text and a usage record |
| `cli.py` | The `live` command |
| `live_window.py` (new, 2026-12-05 22:45) | The small window of a running session: its own process, reads the status, has Stop |
| `config.py` | Every constant of the above; settings `LIVE_LANGUAGES`, `LIVE_DELAY`, `LIVE_KEYWORDS`, `LIVE_PROMPT` |
| `exceptions.py` | `LiveError` |
| `app.py` | UI only: the Live tab, which starts `cli.py live` as its own process and reads the status and the transcript file |
| `pyproject.toml` | `websockets` as a dependency; PyAudioWPatch as the optional extra `live` (Windows) |

The live session is **its own process** whoever starts it (the owner, Claude Code, the
page). The page does not run it in a thread: Streamlit reruns and reloads its script, and a
meeting must survive a closed browser tab.

### 3.2 The pause detector

Works on 100 ms frames of the mixed PCM. A frame is *loud* when its RMS is at or above
`max(LIVE_SILENCE_RMS, 3 × the running level of quiet frames)`.

- **Idle** (no turn open): quiet frames are kept in a short pre-roll (400 ms) and not sent;
  a loud frame opens a turn, and the pre-roll goes up before it, so the first syllable is
  not cut.
- **In a turn**: every frame is sent. The turn is committed when the quiet at its end
  reaches 1000 ms (700 ms until 2026-12-05); once the turn is 15 s long, 300 ms of
  quiet is enough; at 30 s it is committed wherever it stands. The commit carries the
  moment the turn's speech ended, which the transcript uses to tell how close two
  turns are (a turn of one or two words within four seconds of its neighbour shares
  its paragraph: PROJECT.md §3 Live transcript).
- A turn with less than 300 ms of loud frames in all (a click, a cough) is not committed:
  `input_audio_buffer.clear` drops it.
- **Who speaks** (2026-12-05; only when the sound comes from both devices and the request
  asks for it). The mix carries each device's share of every stretch (`live.Sound`). A
  frame is *theirs* when the speakers' share is loud (the same bar as above), *mine* when
  only the microphone's is. A commit says whose the turn was: a side with at least 75 % of
  its voiced frames, else `both`, empty when no side was heard. When frames of the other
  side alone come 300 ms in a row during a turn, the turn is committed at the moment its
  own speech ended and those frames start the next one; until then they are held back,
  not sent, and a shorter run of them goes on in the open turn in its place.
- Silence is never sent, so a session left running in a silent room costs nothing.

### 3.3 The transcript

- A turn's time is the moment its first loud frame was heard, counted from the session's
  start; written as the app writes it elsewhere: `(M:SS)` or `(H:MM:SS)`.
- `completed` events of different turns may arrive out of order; lines are written in the
  order of the commits (`item_id`), a turn waiting at most 30 s for an earlier one.
- One paragraph per turn, a blank line between paragraphs, UTF-8. An empty answer writes
  nothing.
- A turn whose side is known begins with its label after the time: `(0:12) Me: …`,
  `(0:15) Them: …`, `(0:20) Both: …`. A turn of one or two words is joined only to a
  paragraph of the same side.
- With `SERBIAN_LATIN=true`, Serbian Cyrillic is rewritten in Latin, as in recorded
  transcripts.
- A lost connection writes a `⚠️` line with the time and reconnects (up to 5 times in a
  row, waiting longer each time); a reconnect before the 60-minute cap is made between
  turns and writes nothing.

### 3.4 The command

```
cli.py live                       # capture this computer's sound until stopped
        [--from-file RECORDING]   # instead: play a recording at real speed
        [--language CODE ...]     # e.g. --language sr --language en
        [--any-language]          # let the model recognise the language
        [--keyword TERM ...] [--prompt TEXT] [--delay minimal|low|medium|high|xhigh]
        [--who | --no-who]        # mark who speaks (Me / Them), or not
        [--no-microphone]         # only what the speakers play
        [--out FILE]              # default: data/live/live <date time>.txt
        [--max-minutes N]         # stop by itself after N minutes (default 240)
        [--stop-after-quiet M]    # stop by itself after M minutes without speech
                                  #   (default 10; 0: never)        [2026-12-05 22:45]
        [--window | --no-window]  # the small window with Stop      [2026-12-05 22:45]
        [--title | --no-title]    # an AI title when it ends, or none (default: the
                                  #   AI title setting of the page)  [2026-12-06]
        [--paragraph-pause S]     # a paragraph ends after S seconds of quiet
                                  #   (default 1; 0.5 to 5)          [2026-12-06]
        [--detach]                # start it as a process of its own and return
cli.py live --pause               # hear nothing until --resume      [2026-12-06]
cli.py live --resume              # listen again
cli.py live --mark [TEXT]         # a line in the transcript at this moment
cli.py live --change-paragraph-pause S   # the running session ends its paragraphs
                                  #   after S seconds from now on    [2026-12-06 noon]
cli.py live --stop                # ask the running session to finish
cli.py live --status              # is one running, where is its text, minutes, cost
cli.py live --wait                # return when it has ended, with its result
cli.py live --stop --wait         # both, in one command
cli.py live --check               # five seconds: what do the speakers and the
                                  #   microphone give; sends nothing
```

- Added on 2026-12-05 22:45 (PROJECT.md §3 says why each is the way it is): the status
  file also carries `pid` (the session's process), `quiet_seconds` and
  `quiet_stop_minutes`; `--detach` answers `started` with the session's status;
  `--wait` passes on the answer a session started apart left in `temp/live/process.json`
  (taken only when its `started_at` is the latest status's), else makes the same answer
  from the last status, and answers `failed` for a session that ended without saying
  how; `--check` answers `checked` with `speakers` and `microphone` (`device`, `heard`,
  `loud_seconds`, `peak_rms`, `peak_dbfs`) and a `message`. A session that ended by
  itself is `stopped` with a `message` that says so.
- Without `--language`, `--delay`, `--who`, `--stop-after-quiet` or `--window`: what
  Settings on the page keep (`preferences` table), then `.env` (`LIVE_LANGUAGES`, where
  `any` means no language named; `LIVE_DELAY`; `LIVE_WHO`; `LIVE_QUIET_STOP_MINUTES`;
  `LIVE_WINDOW`), then any language, `low`, on, 10, on (until 2026-12-06 the app's own
  languages were `sr, en, mk`).
- Added on 2026-12-06: the answer of a session, and of `--wait`, carries `title` (null
  unless the AI title was asked for and made) and `notices` (why there is no title,
  when one was asked for). The title is asked for after the session's lock is free, so
  `--wait` waits for the answer (`LIVE_ANSWER_WAIT_SECONDS`, three minutes) for as
  long as the process named by the status's `pid` is there.
- Added later on 2026-12-06: the status and the answer carry `paragraph_pause`, the
  status also `paused`; `--pause` and `--resume` answer `paused` / `resumed` once the
  status agrees (up to `LIVE_PAUSE_WAIT_SECONDS`, else with a `message` that it has
  not yet), `--mark` answers `marked`, and all three `not_running` (exit code 4)
  without a session; `--check` also returns `parts` (one entry a device: `side`,
  `level` of `ok`, `note` or `problem`, `message`), what was heard first. Without
  `--paragraph-pause`: Settings, then `LIVE_PARAGRAPH_PAUSE`, then 1.
- Added at noon of 2026-12-06: the status carries `levels` (see the log's first line);
  `--change-paragraph-pause S` answers `changed` with `paragraph_pause` once the status
  agrees (as `--pause` does), `not_running` without a session, and refuses a value
  outside 0.5 to 5; a session's answer names the `paragraph_pause` it ended with;
  without `--keyword`: the names kept on the page's Live tab, then `LIVE_KEYWORDS`
  (until the evening of 2026-12-06 none while Settings hid that field; since 18:39
  of that day `LIVE_KEYWORDS` only, as the page had no field for names; since
  2026-12-08 again the names kept in the Live tab's Settings box, then
  `LIVE_KEYWORDS`); `--check`
  also writes how it stands
  (`left`, `levels`) and then its answer into `temp/live/check.json`, where the page
  reads them.
- Progress (standard error): one line per final paragraph, so a terminal shows the text.
- Result (standard output), one JSON object: `status` (`done`, `stopped`, `failed`,
  `running`, `idle`, `stop_requested`, `not_running`), `transcript`, `source`, `model`,
  `languages`, `delay`, `who`, `started_at`, `seconds`, `seconds_sent`, `paragraphs`,
  `cost_usd`, `cost_estimated`, `row_id`, `message` (as built; `--no-history` leaves `row_id` null,
  and a start while a session runs answers `already_running`, exit code 4).
- Exit codes as the other commands: 0 done, 1 failed, 4 not started (a session is already
  running; nothing to stop).
- One live session at a time on a computer.

### 3.5 The page (M2, M3)

- A third tab, "Live". Idle: names and terms, microphone on or off, one line that says
  the languages, the delay and whether who speaks is marked, and Start. Those three are
  set in Settings, under "Live transcript", and stored when changed (a sidebar until
  2026-12-06, since then the fourth tab, where the pause that ends a paragraph, the
  quiet minutes and the small window are set too).
  Since noon of 2026-12-06 the pause that ends a paragraph is set on the Live tab
  (idle and running), the names are kept, and Mark is in the small window only.
  Since that evening (18:18) the live settings are in the tab's own Settings box,
  first on the tab and closed until opened, with a switch that takes Mark out of the
  small window; the Settings tab keeps what holds for the whole app. Since 18:39 the
  pause and the microphone are in the box too (the pause is changed there while a
  session runs), the page has no field for names (back in the box since 2026-12-08:
  **Names and terms to recognise**, showing what is given), and the form over Start
  opens with one short line. Since 19:10 the small window has Mark only once that switch is
  turned on (off by default). Since 2026-12-07 the box also holds whether the small
  window is left out of screenshots and screen sharing, and the shortcut that hides
  and shows it; the window itself opens to the whole transcript, in a wider window (**Transcript ▼**).
  Running: Stop (since 2026-12-06 with Pause or Resume in one row, inside
  the part that redraws itself), two bars for how loud the speakers and the microphone
  are, the time, minutes sent, cost so far, and the transcript in `st.code`
  inside a fragment redrawn every second (measured: the selection survives and grows; it
  has a copy button), with the unfinished tail under it.
- Under the transcript: `st.chat_input`. A question is answered by a chat model
  (`gpt-5.4-mini` by default) that receives the transcript so far and the earlier questions
  of this session; the answer and its cost are shown; nothing is sent until a question is
  asked.
- The session goes on while a recording is being transcribed on the page (they are
  separate processes); the tab's view of it stands still and its controls wait until
  that run ends, because the page's script is busy with it.

### 3.6 Money

- Sent audio × $0.017 a minute, shown as an estimate (`≈`) because OpenAI reports no usage
  for a live session. A meeting hour in which someone speaks all the time is about $1.02.
- `--max-minutes` (240 by default) bounds a forgotten session at about $4; silence costs
  nothing.
- Tests in this build that reach the real API: short synthetic clips, a few cents in all;
  each is listed in the log above with its cost.

---

## 4. How it is checked

- `tests/test_live.py` and `tests/test_ask.py`, without network, ffmpeg or a sound card:
  the pause detector on made-up audio; the mixer; lines written in commit order; the
  session's messages against a fake socket; `run()` end to end with a fake source and a
  fake socket; the command's answers.
- `make check` (ruff, format, the whole suite) after every milestone, and the run without
  ffmpeg on PATH that CI needs (repo CLAUDE.md).
- A real session per milestone, with scratch `DATA_DIR`, `TEMP_DIR` and `UPLOAD_DIR`: a
  synthetic clip through `--from-file`; the capture source opened on this laptop's own
  devices without playing anything aloud (the owner and his family are asleep).
- The page in the browser pane, on a copy of the app started with scratch folders.

**What cannot be checked tonight, and stays for the owner's first try:** a real Teams call;
his own voice through his microphone and headset; Serbian speech (no Serbian voice is
installed for synthesis; a clip made by a speech model is the nearest substitute).

---

## 5. The review of 2026-12-05: findings and what is done about each

Two independent reviewers (A: `live.py`, the command, the locks; B: the Live tab,
`ask.py`, the settings, every document against the code) returned at 10:40. Their reports
exist only in the session's record (a subagent may not write report files); this list is
the durable copy. Each finding was re-read in the code by the main session before the
decision. State: `[x]` done (a fix in the code has a test that fails with its bug put back;
the Makefile line was checked with `make -n` and a dry run, the documents by reading),
`[d]` documented as a limit, not changed. All were closed on 2026-12-05.

**Engine (A)**

- [x] A1. The renewal before the 60-minute cap closes the old session and opens the new
  one once: a failed open ends the whole session. → open the new one first, swap, keep
  the old one and try again later when the open fails.
- [x] A2. An exception in the paragraph callback (a closed standard error, a full disk)
  kills the reader thread; sound is still sent, nothing is written again. → guard the
  callback and the reader.
- [x] A3. Reconnecting gives up after about 15 s, loops without end on a socket that
  opens and dies, and does not see the stop file while it tries. → reconnect without
  blocking the loop, with growing waits, one `⚠️` line per outage, a give-up time.
- [x] A4. At the end, finished text queued behind a turn that got no text is dropped
  silently. → `settle()`: write what has text, mark what has none.
- [x] A5. The noise floor is learned only outside a turn: a steady hum above the fixed
  level is sent for ever in 30 s turns, and quiet speech raises the floor. → the floor is
  the low end of the last seconds, in and out of a turn.
- [x] A6. `capture()` invents silence after a stall (time runs ahead for good), and pads
  the shorter of the two devices' pieces inside speech when they deliver unevenly. → skip
  ahead after a stall; align the two streams by what each has delivered.
- [d] A7. A changed default output device is not noticed (README says: stop and start).
- [x] A8 = B9. A key typed in the sidebar is lost when `.env` has an empty
  `OPENAI_API_KEY=` line (the child's `load_dotenv(override=True)` blanks it). → hand it
  over under a name `.env` does not use.
- [x] A9 = B3. No status is written at the start or when the start fails (the previous
  session's status shows for seconds; a slow failure loses its message); an unexpected
  exception or a reader holding the file skips the final status. → a `starting` status
  right after the lock, a `failed` one when the start fails, the final write retried.
- [x] A10. `is_running()` takes the lock for an instant; a start at that instant is
  refused as "already running". → the start retries the lock for half a second.
- [x] A11. The key is in `repr(LiveRequest)`. → `repr=False`.
- [x] A12. Small: a text arriving after the 30 s give-up is discarded; a refused empty
  commit leaves its start queued; a paragraph that cannot be written is dropped; a `⚠️`
  line counts as a paragraph; "did not start in time" leaves the child alive.
- [d] A13. `--max-minutes 0` means no limit (documented); a killed session has its text
  in `data/live` and no History row.

**Page, questions, settings (B)**

- [x] B1. Emptying "Languages spoken" or "Names and terms" on the tab does not clear
  them when `.env` sets them. → the page always says what it means (`--any-language`,
  `--no-keywords`).
- [x] B2. `make sync-local` uninstalls the `live` extra.
- [x] B4. "Clean temporary files" runs while a live session holds `temp/live`.
- [x] B5. One unreadable status (the file is replaced every second) wipes the questions
  and answers, and flickers the box.
- [x] B6. A paid answer is lost when the page is clicked while it is on its way.
- [x] B7. One question can block the page for minutes (60 s × the SDK's retries).
- [x] B8. Start and Stop reset the chosen answer model.
- [x] B10. A page-started session outlives the app (by design, said nowhere), and its
  paragraphs are copied into `temp/live/process.log`. → `--quiet` for the page's child;
  README says how long it lives.
- [x] B11. `LIVE_LANGUAGES=SR,en` or `LIVE_DELAY=Low` in `.env` stops the whole app.
- [x] B12. A transcript file that was moved reads as "Nothing was said"; a question can
  be asked over an empty transcript.
- [x] B13. Small: a keyword starting with `-` breaks the child's command line;
  `read_text` on a half-written character; the transcript for a question is cut inside a
  paragraph; Stop that takes longer than its wait says nothing.

**Documents against the code (B)**

- [x] 58 language codes, not 57 (README, PROJECT.md, this file, the research note).
- [x] README: what the tab shows as cost of answers; what happens to the tab while a
  recording is transcribed; the session outliving the app; cleanup and `live`; the new
  options. Serbian "in Latin script": checked, the try ran with `SERBIAN_LATIN` off,
  so the model itself returned Latin.
- [x] PROJECT.md: the files in `temp/live/`; "under a cent" for a 15,000-token question;
  the count of new tests.
- [x] This file: §3.4 result keys, `already_running`, `--no-history`; §3.5 the tab while
  a recording is transcribed; "its cost is recorded".
