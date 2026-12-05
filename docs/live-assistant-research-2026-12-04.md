# Live meeting assistant ("a Cluely of our own"): market research and recommendation

*Researched 2026-12-04 (Friday), personal laptop. State of the market on that day; prices and
licences in this field change monthly, so re-check anything older than a few weeks.*

**What this is.** The owner asked (2026-12-04) whether a free, cheaper or open-source
alternative to Cluely exists, whether Cluely is the best, and whether this app should grow a
live mode: a transcript that appears while the meeting runs, that he can select whole and copy
into any AI at any moment, with an optional chat in the tool that answers from the transcript
so far. He also asked what that means for Streamlit against React, a browser page against a
desktop app, and Python against a rewrite. This document holds everything found and the
session's recommendation. When it was written nothing was built and nothing was decided.

> **What happened after it, the same evening (2026-12-04).** The owner chose: only the
> sound matters, not the screen; OpenAI's live model, even if it costs more; the text
> written out live so that he can copy it into a chat. The one-cent question of §14
> (T4a) was run at 23:15 and **answered yes: `gpt-live-transcribe` accepts Serbian,
> Macedonian, Croatian and Bosnian** (58 language codes; how well it hears them is still
> unmeasured). The live transcript was then built in this app: the engine `live.py`, the
> command `live`, a Live tab with questions about the meeting so far. Where to read on:
> the plan, the verified facts of the API and the log of the build in
> [live-mode-spec.md](live-mode-spec.md); the decisions with their reasons in
> [PROJECT.md](PROJECT.md) §3 "Live transcript"; what is left to check on a real call in
> PROJECT.md §5. The sentences below that call Serbian on OpenAI's live model unknown
> are the state before the probe and are marked where they stand.

**How it was made.** Six research agents (Cluely, open source, commercial tools, real-time
speech-to-text, Windows and architecture, law and privacy), one second pass for the
commercial tools, and a skeptic per fact-heavy file that re-opened the primary sources
(Cluely: 27 claims, 5 corrected, 1 refuted; open source: 30 claims, 10 corrected; real-time
speech-to-text: 50 claims, 17 corrected, 1 refuted). Reddit was read through ChatGPT (23 threads opened), because no
Claude tool opens it. The session itself re-read the decision-changing pages in a browser
(Cluely's price, terms and privacy policy; the Serbian Criminal Code) and ran two
measurements on this laptop (§9). Where a skeptic corrected a researcher, the correction is
what stands here.

**Reading the marks.** *[session]* = read or measured by the session itself on 2026-12-04.
*[verified]* = a skeptic or second pass confirmed it on a primary page. *[vendor]* = the
vendor's own claim, not independently confirmed. *[single source]*, *[Reddit]* and *[not
found]* mean what they say; "not found" is not "does not exist". No app was installed or run,
and no speech service was called: every statement about how a product behaves comes from its
pages, its repository or its users.

**Raw notes** (outside the repo, personal laptop only):
`C:\Work\Video-to-text-doc\research_notes\Cluely alternative i live transkript\` — one file
per topic, `*-provera.md` for the skeptics, `reddit-chatgpt.md` for the Reddit report.

---

## 1. The short answers

1. **Is there a free, cheaper or open-source Cluely?** Yes, several, but none does the whole
   job for *Serbian + English, Windows, the Teams desktop app, copy-all, ask-AI* at once.
   - Half of the "open-source Cluely clones" are no longer open: Pluely is closed binaries
     since v1.0.0 (2026-07-14), Natively is personal-use-only since 2026-06-24, screenpipe is
     under a commercial licence since 2026-06-10, Glass is gone from GitHub (§4).
   - Really open, on Windows, with "ask AI from the live transcript": Project Raven (MIT),
     OpenCluely V2 and Meetingly (Apache-2.0). All three are one-person projects; OpenCluely
     V2 was three days old on the day of this research (§4).
   - Cheaper commercial tools: Tactiq ($0 or $8/month, lists Serbian, but only as a browser
     extension), the Soniox app (free weekly credits or $10/month, live Serbian on Windows,
     no documented ask-AI), Hedy ($12.99/month, Serbian unverified), and Teams' own live
     transcript (free, Serbian in Cyrillic only, and only when the organizer turns it on) (§5).
2. **Is Cluely the best?** No independent source says so. Its distinguishing feature is the
   window hidden from screen sharing, which costs $79.99 to $149.99 a month and which the
   owner does not need. Pro is **$39.99 a month, or $24.99 with annual billing**, not $20.
   Serbian is on no Cluely list. Its Terms let it train on Free and Pro users' data (§3).
3. **Use something that exists, or build?** Build a small live mode in this repo. The hard
   part (speech-to-text in real time) is bought per hour for $0.12 to about $1, and what
   remains is a few hundred lines around code this app already has. The owner's preferred
   engine, OpenAI's live model, exists (`gpt-live-transcribe`, $1.02 an hour) and can be
   reached with the key he has; whether it handles Serbian is not published and must be
   tried (§6.8; tried the same evening: it accepts Serbian, see the note on top). Two free try-outs first can still kill the idea cheaply (§11, step 0).
4. **Streamlit or React?** Stay on Streamlit for the first version. Measured on this laptop:
   a text selection survives the page refreshing every 2 seconds, and a half-typed question
   stays in the chat box (§9). The live engine must not live inside the page: a UI-free
   module and a command write the transcript to a file, and the page only shows it. If the
   page gets in the way, move the live page alone to NiceGUI, as §3 of PROJECT.md already
   says ("NiceGUI before React"). React is not justified by this feature.
5. **Desktop app? Another language?** No rewrite. Python can capture the meeting's audio on
   Windows and can even take its own window out of the screen capture (measured, §9); a
   browser tab cannot be hidden. A rewrite would not remove Python (the offline engine has no equivalent
   elsewhere) and pays off only if the app is distributed to other people, where an unsigned
   Windows executable meets SmartScreen and Defender, and Microsoft's cheap code signing is
   not open to an individual in Serbia (§8).
6. **What the owner did not ask about, and should know** (§12): the answering can be done by
   his own Claude Code session reading the live transcript file with the project's context,
   which no product on this list can do; telling the other side is the safe practice and in
   some places the law; the OpenAI models this app uses are retired on 2027-02-26, so a
   speech-to-text comparison on his own Serbian audio is due anyway and serves both the
   recorded and the live path.

---

## 2. What the owner wants (the requirements this was judged against)

| # | Requirement | Weight |
|---|---|---|
| R1 | A transcript that grows while the meeting runs | must |
| R2 | Select all of it and copy it at any moment, to paste into any AI | must (the owner: "most of all") |
| R3 | Serbian and English (many accents), sometimes mixed; Macedonian now and then | must |
| R4 | Windows 11, meetings mostly in the Microsoft Teams desktop app, no bot joining the call | must |
| R5 | A chat in the tool that answers from the transcript so far | nice to have |
| R6 | No $20 monthly subscription; paying per use is fine | must |
| R7 | Hidden from screen sharing | not needed now |
| R8 | Starts in two clicks, or by telling Claude to start it | nice to have |
| R9 | What is on the screen | not needed (below) |

**The owner's clarification, the same evening, while the research was running:** only the
sound matters. The tool should write out everything that is said, live, so that he can copy
it and paste it into a chat; what is on the screen does not matter. He would use OpenAI's
live transcription model for it and accepts that it costs more, because the text arrives at
once. That narrows the first version to R1 to R4 and R6, makes true streaming (not pieces
with a delay) the target, and puts OpenAI's live model first in line (§6.8, §11).

---

## 3. Cluely today

**What it is.** A desktop app (Windows 11 x64, macOS; an iPhone app) that listens to the
meeting through the computer's audio, shows a live transcript, and answers on a hotkey from
what was said and what is on the screen. No bot joins the call. It began in April 2025 as
"cheat on everything" for job interviews and now presents itself as a meeting assistant; the
manifesto on its site still says "cheat on everything". *[verified]*

**Feature inventory** (the parity checklist is in §13):

| Feature | State | Source |
|---|---|---|
| Live transcript during the call | yes | cluely.com *[verified]* |
| AI help on Ctrl+Enter, from the transcript and the screen | yes | cluely.com (opened by the researcher); screen reading by OCR *[single source]* |
| Ask box; "Copy Transcript"; "Show Summary" | yes | cluely.com (opened by the researcher) |
| Summary and shareable notes at the end | yes | cluely.com (opened by the researcher) |
| Follow-up email draft, chat after the meeting | reported | competitor blogs *[single source]* |
| Questions about all past meetings | yes, all plans | pricing page *[session]* |
| Custom instructions, file upload | yes; 3 files on the free plan | pricing page *[session]* |
| Custom prompting, custom keybinds | in the plan comparison; Pro has "unlimited files and customization" | pricing page *[session]* |
| Hidden from screen sharing | top plan only | pricing page *[session]*; the "undetectability" page describes macOS only, no official statement for Windows *[verified]* |
| iPhone app | yes, free download | cluely.com/mobile *[verified]* |
| Pre-call briefs, calendar, CRM | *[not found]* on Cluely's pages; CRM only in one third-party review | |
| Team and enterprise (SSO, analytics) | separate agreement | Terms *[verified]*; details *[single source]* |

**Price** *[session, pricing page read in a browser 2026-12-04, under a "Holiday sale"
banner]*:

| Plan | Billed monthly | Billed yearly | "Regular price" shown |
|---|---|---|---|
| Starter | free: "limited AI responses", "limited meeting notetaking", up to 3 files (Cluely's blog of April 2026 says 3 meetings) | | |
| Pro | **$39.99/month** | **$24.99/month** ($299.88 a year) | $66.99 |
| Pro + Undetectability | $149.99/month | $79.99/month ($959.88 a year) | $249.99 |

The page opens on the yearly tab, which is why most write-ups (and both research agents)
reported "$24.99 a month". Terms: fees generally non-refundable, automatic renewal, price may
rise at renewal *[verified]*.

**Languages.** "Over 12 languages, including English, Chinese and Spanish"; no list is
published. Serbian, Croatian, Bosnian: *[not found]* anywhere. AssemblyAI shows Cluely's logo
on its language pages (a weak hint at the vendor), and AssemblyAI's real-time models do not
list Serbian *[verified]*.

**Data.** Read word for word by the session on 2026-12-04; both documents say "Last updated
on 10th of June, 2025":
- Privacy policy: "Cluely does not sell your data or train on your data."
- Terms of Service: "For Free Services and Pro Tier Services, except as otherwise agreed to
  by Cluely, Customer expressly grants Cluely and its authorized sub-processors permission to
  use Customer Data to train Cluely's and its authorized sub-processors' artificial
  intelligence and machine learning models." (Enterprise: no training.)

The two contradict each other, so training on a Pro user's meetings has to be assumed
possible. Customer data includes audio, transcripts and screenshots; no retention period is
given for them; the speech and language-model providers are not named; compliance with
recording law is put on the customer. *[verified]*

**Reception.**
- Trustpilot 1.7 out of 5 from 25 reviews: charges after cancelling, annual billing by
  default, refunds, wrong speakers, wrong answers *[verified]*.
- Reddit *[Reddit, 7 Cluely threads opened]*: mixed. Answers in 1.5 to 2 seconds for some,
  stalled generation and lag for others; a Windows 11 user with speakers attributed wrongly
  and no reply from support in 18 days; a refund that took a bank dispute after 22 business
  days; one sales user who finds it useful for unfamiliar objections and sometimes fills the
  silence while waiting.
- The CEO admitted in March 2026 that the $7M revenue figure given in 2025 was false
  (TechCrunch, 2026-03-05) *[verified]*. The "83,000 users breached" story traces back to one
  anonymous post and is unconfirmed *[verified as unconfirmed]*.
- No independent review ranks it first; the comparison articles found are written by
  competitors, each recommending itself.

---

## 4. Open-source alternatives

Checked on 2026-12-04 against the repository metadata, the LICENSE file itself and its
history, the README, release assets and issue lists. Nothing was run.

### 4.1 The "open-source Cluely" names

| Project | Licence today | Windows | What it does | Verdict |
|---|---|---|---|---|
| **Pluely** | **Closed** since v1.0.0 (2026-07-14): "proprietary, closed-source software distributed as binaries". Only v0.1.9 and older (January 2026) is GPL-3.0; the repo's licence badge is stale | yes, `.exe` and `.msi` | Live transcript of microphone and system audio, answers and "suggest" chips, own keys or the maker's hosted plan ($15/month per the maker's own post) | Try-only product, nothing to fork. Maker's promises, no independent Windows reports *[Reddit]* |
| **Natively** | **Personal use only** since 2026-06-24 (was Apache-2.0, then AGPL-3.0): business or client use needs written permission | yes, installer v3.3.0 | The most complete: local or cloud speech-to-text with own keys (Soniox, Deepgram, Groq, OpenAI, Azure and more), own LLM keys including Anthropic, live transcript beside notes, "Ask" over the meeting after it ends, hidden mode, export | Usable only as a personal tool; using it on client meetings is arguably the use its licence excludes. Telemetry on by default. Open Windows issue: system audio stops when Bluetooth earbuds switch to call mode |
| **screenpipe** | **Commercial licence** since 2026-06-10 (was MIT) | yes | Records screen and audio all day for agents; not a call overlay | Not for this need |
| **Glass** (Pickle) | Repository returns 404; reason unknown. It was GPL-3.0 | | | Gone |
| **Cheating Daddy** | GPL-3.0 | yes; open issues "does not detect audio on Windows" | Overlay bound to Google Gemini Live with the user's key | GPL and one vendor: no |
| **free-cluely** | Apache-2.0 | | last push 2026-04-07 | Stale |

### 4.2 Really open, with a live transcript on Windows

| Project | Licence | Maturity | System audio on Windows | Speech-to-text | Ask AI from the live transcript | For R3 (Serbian) |
|---|---|---|---|---|---|---|
| **Project Raven** | MIT | 436 stars, 1 contributor, installer v2.5.0 (2026-09-23), unsigned | WASAPI loopback, no cable (README) | Cloud only, own key: Deepgram Nova-3, AssemblyAI | Yes, Ctrl+Enter, Anthropic or OpenAI key | Through Deepgram, which lists Serbian (§6); not stated by the project |
| **OpenCluely V2** | Apache-2.0 (LICENSE file; the README says MIT) | 1,244 stars, 1 contributor; the V2 rewrite was published 2026-12-01; unsigned; no issue history | WASAPI loopback and microphone, read in the source | Local whisper.cpp; cloud Groq Whisper, Deepgram Nova-3, Azure | Yes, captions feed a chat; Claude, OpenAI, Gemini, Groq, Ollama | Whisper or Deepgram; untested |
| **Meetingly** | Apache-2.0 | 686 stars, 1 contributor; no installer on GitHub Releases | loopback (README) | Local Nemotron, 28 languages **without Serbian**; Deepgram only through the project's relay | "Answer" button; own key or 50 answers a week | No |
| **Meetily** | MIT (open core) | 33,286 stars, 19 contributors, v0.5.0 (2026-11-14) | README says yes; the code path was not found; open Windows issues on recording start | Local Whisper or Parakeet only | **None.** "Chat with meetings" is a paid feature marked "Coming soon"; summaries only | Whisper locally, slow on this laptop (§6) |
| **anarlog** (formerly Hyprnote, Char) | MIT | 10,073 stars, Windows installer | not described | Own key or local; Soniox or Deepgram in the paid cloud | Chat over transcript and memo | Not stated |
| **Buzz** | MIT, Python | 23,299 stars | **No**: microphone and input devices only; its docs tell Windows users to install VB-Cable | Whisper family, OpenAI API | none | Whisper |
| **Ecoute** | MIT, Python | 6,024 stars, last real commit 2025-09 | microphone and speaker output as "You" and "Speaker" | Whisper tiny, English only by default | not checked | No |

None of them states whether the live text can be selected and copied during the meeting
(R2). That needs a hands-on try.

### 4.3 Code worth borrowing for a Python app (all permissive; none captures Windows system audio itself)

| Library | Licence | What to read |
|---|---|---|
| **Buzz** | MIT | `buzz/transcriber/recording_transcriber.py`: the loop that takes 5 seconds of audio, looks back over the last 1.5 s for the quietest point to cut at, and feeds the previous text as the prompt of the next piece ("append and correct") |
| **WhisperLiveKit** | Apache-2.0 | `whisperlivekit/audio_processor.py` (confirmed text against the still-changing tail), `silero_vad_iterator.py` (cutting at pauses); lists `sr`, `hr`, `bs` for its Whisper backends. Its maintainer's advice for system audio: a client script with PyAudioWPatch |
| **RealtimeSTT** | Apache-2.0 since 2026-11-10 (MIT up to v1.1.2) | `core/realtime.py`, `realtime_text_stabilizer.py`; `feed_audio()` takes audio the app captured itself |
| OpenCluely V2 (reference only, Rust) | Apache-2.0 | `src-tauri/src/platform/windows/audio.rs`: loopback plus microphone at 16 kHz mono |

Apache-2.0 code may go into this MIT app if its licence text and NOTICE are kept. **Never
copy from** Pluely, Natively, screenpipe (proprietary or non-commercial), Cheating Daddy,
Glass, noScribe (GPL-3.0).

---

## 5. Commercial alternatives

Prices from the vendors' own pages, 2026-12-04 *[verified in the second pass unless marked]*.

### 5.1 Against the requirements

| Tool | Price | Live transcript | Ask AI during the meeting | No bot | Windows + Teams desktop | Serbian |
|---|---|---|---|---|---|---|
| **Cluely** | $39.99/month, $24.99 on annual billing | yes | yes | yes | yes | *[not found]* |
| **Tactiq** | free (10 transcripts, 5 AI credits a month); $8/month on annual billing | yes | yes, limited by credits | yes | **No: Chrome or Edge extension only, so Teams must be joined in the browser** | **listed** for Teams, Meet and Zoom |
| **Soniox app** | free with weekly credits (amount not stated); Pro $10/month on annual billing, $19.99 monthly | yes | *[not found]* (summaries only) | yes *[vendor]* | Windows app; how it takes Teams audio not stated | **yes**, advertised; the engine lists Serbian and Macedonian |
| **Hedy** | free 5 hours a month; $12.99/month, $99.99/year, $299 once | "real-time insights" (first 30 minutes of a session on the free plan) | yes (coaching, meeting chat) | not stated | Windows app | *[not found]* ("30+ languages") |
| **Otter** | free 300 minutes a month, 30 minutes per conversation; Pro $16.99, $8.33 on annual billing | yes | yes, 20 questions a month on the free plan | bot by default (not verified) | yes | **no** (announcement of 2026-11-10: Macedonian "coming soon", Serbian absent) |
| **Jamie** | free 10 notes a month, 30 minutes each; from EUR 21 | not confirmed | "Ask Jamie" | reputed | not confirmed | listed as fully supported |
| **Fathom**, **Fireflies** | free tiers | recorders; live view not shown | after the meeting | bot by default (Fathom's bot-free mode is a Mac beta) | | listed, live use unknown |
| **Granola** | free, $14/month | yes | | yes | yes | **no** (31 languages, waitlist) |
| **Krisp**, **Read.ai**, **tl;dv** | $8 to $20/month | | | | | **no** |
| Interview copilots (Final Round AI from $25, Parakeet AI, LockedIn AI, Verve, Sensei) | $25 to $90/month | yes | yes | yes | yes | *[not found]*; built and priced for interviews |
| Sales-call coaches (Clari Copilot, Attention, Sybill and others) | enterprise sales | | | | | not researched |

### 5.2 What is already in the platforms

- **Microsoft Teams live transcription** *[verified, Microsoft Support and Learn]*: free with
  Teams; the spoken-language list has "Serbian (Cyrillic, Serbia)" only, no Latin. Who may
  start it is the organizer's setting (and their tenant's policy); a participant from another
  tenant can **see** the live transcript but cannot start it, see it afterwards or download
  it; download is after the meeting, for organizers. Whether the live text can be selected
  and copied is not documented, and the organizer has a setting (on by default) that lets
  them prevent copying of captions and transcripts. Asking questions needs Copilot: $18 per
  user a month on annual billing (discounted until 2026-12-31), $25.20 monthly.
- **Windows 11 Live Captions**: free and on-device, but no Serbian speech and nothing is
  kept (Microsoft Support page).
- **Google Meet notes, Zoom AI Companion**: only inside their own meetings; Meet has no
  Serbian.
- **Claude**: "Claude Meetings" (beta since 2026-11-12, Team and Enterprise plans, Google
  Meet only, joins as a visible participant) *[single source, a competitor's blog]*.
  **ChatGPT** "Record": macOS only per OpenAI's help page. Neither covers Teams on Windows.

### 5.3 Shortlist for a try-out (nothing meets every requirement)

1. **Soniox app, free plan**: the only one with live Serbian on Windows without the browser.
   Open: how it hears Teams, whether the text can be copied, how far the weekly credits go.
2. **Tactiq, free plan**: only if joining Teams in Edge is acceptable for that meeting.
3. **Teams' own transcript** in a meeting the owner organizes: check whether the panel's text
   can be selected and copied, and how Latin-script Serbian speech comes out in Cyrillic.

---

## 6. The building block: speech-to-text in real time

A skeptic re-opened the official pages for 50 claims of the research notes: 31 confirmed, 17
corrected, 1 refuted. What stands after it is below. Prices are list prices read on
2026-12-04, for one hour of audio; "two streams" means the microphone ("me") and the
system audio ("them") sent separately.

### 6.1 Hosted services that list both Serbian and Macedonian for live audio

| Service | $ per hour, one stream / two | Serbian and Macedonian | Mixed languages in one stream | Speaker labels | Trains on the audio by default; what is kept | For a Python app |
|---|---|---|---|---|---|---|
| **Soniox** `stt-rt-v6` | **0.12 / 0.24** | both, same list for live and recorded | a language tag per token, switches followed live *[vendor]* | included in the price | no; nothing stored unless asked | Python SDK and WebSocket; EU endpoint on request; session up to 300 minutes |
| **ElevenLabs** Scribe v2 Realtime, Scribe v3 Live | 0.22 / 0.44 (+0.05 with keyterms) | listed for Scribe v2; not stated separately for the live models | v3 Live "multilingual mode" | v3 Live only | account policy: yes unless opted out; history kept by default, zero retention only for enterprise | SDK and WebSocket; **all streamed audio is billed, silence too** |
| **Deepgram** Nova-3 | 0.29 to 0.35 promotional (regular 0.46 to 0.55) / double | both in the Nova-3 lists; not stated per language for streaming | `language=multi`, 55 languages, a language per word | +0.12 per stream | opt out per request (`mip_opt_out=true`) | SDK and WebSocket |
| **Google** `gemini-3.5-transcribe-live` | about 0.54 / 1.08 | both listed | automatic | no | paid tier: no | **sessions last up to 10 minutes** |
| **Amazon Transcribe** streaming | 0.60 by the page's own example (first tier possibly 1.44) / a two-channel stream is billed once | Serbian yes; Macedonian in most regions | language identification exists | included | not read | separate streaming SDK |
| **Azure Speech** real-time | 1.00 / 2.00; +0.30 per add-on (continuous language ID, speakers) | `sr-RS` (labelled Cyrillic) and `mk-MK` | language ID, but not inside one sentence | add-on | nothing stored at rest | Speech SDK |
| **OpenAI** `gpt-live-transcribe` (or `gpt-realtime-whisper`) | 1.02 / 2.04 | **no language list is published**; unconfirmed when researched, **accepted by the API the same evening** (`sr`, `mk`, `hr`, `bs`; note on top) | not stated | no | no; the Realtime endpoint keeps 30 days of abuse-monitoring logs | WebSocket; **the app must detect the pauses itself** (no server-side turn detection on the live models); a Realtime session is capped at 60 minutes |

### 6.2 Not streaming, but simple and cheap: pieces cut at pauses

The live audio is cut every 10 to 20 seconds at a pause and each piece goes to an ordinary
transcription request. The text arrives one piece late (10 to 25 seconds), which is enough
for R1 and R2 and too slow for "answer the question they just asked".

| Engine | $ per hour, one stream / two | Notes |
|---|---|---|
| OpenAI `gpt-transcribe` (file endpoint) | 0.27 / 0.54 | The app's own client and key, no new vendor for a client's audio, nothing kept for abuse monitoring on this endpoint, and it is the model OpenAI names for after 2027-02-26. Offered in the app since 2026-11-19; not yet compared on the owner's Serbian |
| Groq `whisper-large-v3-turbo` | 0.04 / 0.08 | Each request is billed as at least 10 seconds; the rate limits read on its page (20 requests a minute, 7,200 audio seconds an hour) would be used up exactly by two continuous streams, if they are the ones that apply to a paid plan; Whisper's Serbian |
| Local `faster-whisper` | 0 | §6.4 |

### 6.3 What the OpenAI facts mean for this app

- The pinned `openai==1.75.0` cannot do live transcription through the SDK: it has only the
  beta Realtime client, whose protocol header is listed as shut down since 2026-05-12. The
  live types first appear in SDK 2.50.0, and 3.0.0 changes the HTTP client (a breaking
  change). A plain `websockets` connection needs no SDK change at all.
- Pieces through `gpt-transcribe` use the file endpoint the app already calls, so nothing
  changes there.
- `gpt-realtime-whisper` is a separate model (2026-05-07), not another name for
  `gpt-live-transcribe` (2026-07-28). Neither is on the deprecation list.
- Confirmed again: `whisper-1` is the only OpenAI model with timestamps and is shut down on
  2027-02-26 (PROJECT.md §3).

### 6.4 Local, on this laptop

- **On the CPU**: no. `medium` needed 11 minutes for a 15-minute recording (PROJECT.md §3),
  and the sizes that keep up are weak for Serbian (FLEURS word error rate in the Whisper
  paper: `small` 42%, `base` 64%; inflated, most likely, by Cyrillic reference texts).
- **On the 4 GB NVIDIA card**: open. The research first ruled local out, assuming CPU only;
  the skeptic refuted the premise. `faster-whisper` `large-v3-turbo` was measured by others
  at 1.5 GB (int8) to 2.5 GB (fp16) of GPU memory and 19 seconds for 13 minutes of audio on
  an RTX 2080 Ti, so it fits; `large-v3` fits only in int8 (2.9 GB). Nobody has published a
  speed for the RTX 500 Ada. The skeptic's estimate: enough to transcribe each phrase once
  after a pause, on two streams; word-by-word streaming uncertain; and the card is shared
  with Teams. It needs the CUDA 12 and cuDNN 9 libraries. Test T7 settles it.
- Streaming wrappers: WhisperLiveKit v0.2.28 (Python 3.11 to 3.13), WhisperLive v0.11.0;
  RealtimeSTT 1.2.0 supports Python 3.11 and 3.12 only, so not this app's 3.13 environment.

### 6.5 Ruled out for Serbian

AssemblyAI (Serbian only on its older model for recordings, in its own ">50% errors"
group), Speechmatics (Croatian, but no Serbian or Macedonian), Deepgram Flux (10 languages),
NVIDIA Parakeet v3 (Croatian, not Serbian),
sherpa-onnx's streaming models, Kyutai (English and French). Mistral's Voxtral Realtime 3
("40+ languages", $0.48/h): list *[not found]*.

### 6.6 Nobody has measured Serbian independently

- The only independent comparison found is English: Pipecat's open benchmark (1,000
  utterances, 23 to 26 November 2026), errors and median time to the final text: Soniox
  0.73%, 287 ms; Azure 1.03%, 945 ms; Google 1.28%, 461 ms; ElevenLabs 1.31%, 275 ms; AWS
  1.32%, 736 ms; Deepgram 1.35%, 289 ms; OpenAI `gpt-realtime-whisper` 1.51%, 759 ms. Its
  authors do not rank differences under about a quarter of a point.
- For Serbian there are only vendors' claims, and they contradict each other (ElevenLabs
  gives its own model 3.1%, 4.4% and "5 to 10%" on three of its pages, and Whisper 92%).
- Which script each service returns for Serbian is stated by none (Azure's locale is
  labelled Cyrillic). The app's `SERBIAN_LATIN` transliteration covers that case.
- Reddit: one production user reports that Whisper struggles with Croatian in live use; no
  report for Serbian was found.

**So the choice of engine cannot be made from the literature.** Ten minutes of the owner's
own meetings (Serbian, accented English, a mixed stretch) through three or four candidates
is the only ranking that means anything (T4).

### 6.7 A month of use

40 hours of meetings a month, two streams: Groq $3.20, Soniox $9.60, ElevenLabs $17.60,
`gpt-transcribe` pieces $21.60, Deepgram (multilingual, promotional) $27.84, Azure $80,
OpenAI live $81.60. One mixed stream halves each figure.

### 6.8 Reading for the build

The owner named OpenAI's live model as his first choice and accepts its price (§2). Three
candidates, then, for the comparison on his own audio:

1. **OpenAI `gpt-live-transcribe`**: the owner's choice; the key and the account he already
   has, one vendor for a client's audio. $1.02 an hour for one mixed stream ($2.04 if "me"
   and "them" are sent separately), so about $40 for 40 hours a month on one stream. What
   it asks of the app: a WebSocket connection (not the pinned SDK), **pause detection on
   the app's side** (the partial text streams as the audio arrives, but each stretch
   becomes final only when the app says the turn has ended), and a reconnect before the
   60-minute session cap. What is unknown: Serbian (since answered: accepted, note on top;
   the quality is still unmeasured). No language list is published; the API
   rejects a language code it does not support, so one request with `languages: ["sr"]`
   answers "supported or not" for a fraction of a cent, and only a real clip answers "how
   well".
2. **Soniox**: also true streaming, one eighth of the price, lists Serbian and Macedonian,
   marks the speaker and the language of each word, keeps and trains on nothing, and
   detects the end of a phrase itself (less code than OpenAI's live model needs). A new
   vendor and a new key.
3. **Pieces through `gpt-transcribe`**: the fallback with the least new code and no new
   vendor, but the text is 10 to 25 seconds behind, which the owner's clarification rules
   out as the target.

The live path and the engine are separate choices in the code: the same capture and the
same file serve all three, so the first version can ship with one and gain another later.

---

## 7. Windows facts: hearing the meeting, browser against desktop, hiding a window

**Hearing the other side.** Windows offers the mix of everything a playback device plays as
a capture stream (WASAPI loopback, shared mode) *[Microsoft Learn]*. From Python:

| Library | State on 2026-12-04 | Note |
|---|---|---|
| **PyAudioWPatch** | 0.2.12.9, released 2026-10-06, wheels for CPython 3.9 to 3.15 (so 3.13) | A PyAudio/PortAudio fork that exposes loopback devices; one stream for "them", a second for the microphone |
| soundcard | 0.4.6, 2026-04-12, pure Python | Known WASAPI quirks: garbage when a single channel is recorded, buffer underruns |
| sounddevice | 0.5.6 | No loopback option in its WASAPI settings |
| Per-application capture (only Teams' audio) | In Windows since build 20348 per Microsoft's sample | One unvetted Python wrapper found; not needed for a first version |

Known traps, from the projects' issue lists and Reddit: no audio packets arrive while nothing
plays, so the capture loop keeps time by the clock; a Bluetooth headset drops to the
hands-free profile (16 kHz or worse) the moment an app opens its microphone, and in one
project system audio stopped then; with loudspeakers instead of headphones the microphone
hears the others again, so "me" contains "them"; keeping the two streams apart gives "me"
against "them" for free, which every builder on Reddit recommends over mixing.

**ffmpeg alone** has no loopback input on Windows (an open feature request), and the OBS
WebSocket interface gives no audio, only the path of the file being written.

**Through the OBS recording that already runs.** The owner records meetings with OBS into
`.mkv`. ffmpeg can read such a file while it is still being written *[session, §9]*, so a
live mode could cut the newest stretch out of the growing recording every 10 to 20 seconds
with the same `audio.to_wav(start, duration)` the app already has: no capture code and no
new dependency. Limits: the profile records one mixed track, so no "me" against "them"; it
works only while OBS records; and it was measured on a file written by ffmpeg, not yet on
OBS's own (OBS 33.0.3 writes through its own muxer process; a one-minute test recording
would settle it).

**From a web page.** A page on `http://localhost` is a secure context and may ask for the
microphone and for "share screen with audio". But the browser shows its picker on every
start and the permission cannot be remembered, system audio is only a hint the browser may
ignore, and the sources disagree on whether Chrome on Windows offers system audio with
entire-screen sharing. `st.audio_input` records finished clips only. For a tool that should
start and be forgotten, the page is the wrong place to capture; a Python process beside it
is the right one, and the page stays a viewer.

**Hiding a window from screen sharing** (R7). Windows has one call for it,
`SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`, since Windows 10 version 2004: the
window is shown on the monitor and is absent from every capture that goes through the normal
desktop APIs *[Microsoft Learn]*. It works **only on a top-level window of the calling
process**:
- Electron (`setContentProtection`) and Tauri (`setContentProtected`) use exactly this. How
  Cluely and Pluely hide their windows is not documented anywhere that was found.
- A Python program can do the same for a window it owns, with one `ctypes` call. Measured on
  a Tk window *[session, §9]*; for pywebview (which NiceGUI's native mode uses) and Qt it
  follows from the same rule and is not yet tried.
- A browser tab, or an Edge `--app=` window, belongs to the browser and cannot be hidden.
- It is not a security boundary (a phone camera sees the screen), and meeting apps could
  detect such windows; reports that Teams, Zoom and Meet honour the flag are third-party.
- Simplest of all: share one window or one monitor in Teams and keep the transcript on the
  other. Then nothing needs hiding.

---

## 8. The page, the language, the packaging

**Streamlit** (the app pins 1.56.0; 1.68.0 came out on 2026-12-01). A fragment with
`run_every` redraws on a timer; measured, it keeps the selection in `st.code` and `st.text`
and the text typed into `st.chat_input` (§9). What stands in the way is not the page but
where the work runs: today a run executes inside the page's script and locks the page
(`app.py`, the two-step run), while a live session has to run for an hour in the background
and be read by the page. So the live loop must be its own thread or, better, its own process.

**NiceGUI** (4.1.0, November 2026): pushes each change to the browser over a websocket, has a
native-window mode through pywebview (`ui.run(native=True)`) and a PyInstaller wrapper
(`nicegui-pack`). It is the natural home for an always-on-top, hideable live window, in
Python, without touching the main page. PROJECT.md §3 already names it as the step before
React.

**React + FastAPI**: would mean rewriting the 2,860-line page and adding an API and a job
worker (PROJECT.md §3, 2026-10-30). Nothing in the live mode needs it.

**What the live mode can reuse from this repo** (read by the architecture agent, with lines):
`openai_api.make_client` and its error translation; the chat pattern and cost records of
`titles.py` and `usage.py`; `audio.to_wav` with `start` and `duration`; the 16 kHz mono
target; `runs.load_local_model`; the command line's JSON contract. **What does not fit:**
`transcribe_openai` and `transcribe_local` take a finished file and return at the end (the
chunk guards work on a whole run's median); `runs.run` ends in a History row; the OpenAI
client's 300-second timeout and three retries are too patient for a live tick;
`openai==1.75.0` predates the live models (a plain websocket needs no SDK support).

**Packaging as a desktop app.** PyInstaller 6.22, Nuitka 4.4 and Briefcase 0.4.7 all support
Python 3.13. The obstacles are real but ordinary:
- the code reads its data folders, models and `.env` relative to the program folder and the
  working directory (`config.py`), which a frozen app must not do;
- ffmpeg and ffprobe must be shipped or installed; the offline engine adds ctranslate2
  (23 MB wheel) and models of 0.1 to 3 GB;
- **an unsigned executable is flagged**: PyInstaller's own developers say their output is
  "regularly flagged as malware", SmartScreen warns on unknown publishers, and Microsoft's
  inexpensive signing service (Artifact Signing, formerly Trusted Signing) accepts
  individuals only in the US and Canada, and organizations from a list without Serbia
  *[Microsoft Learn, 2026-11-20]*.

For one user none of this is needed: the pinned taskbar shortcut already starts the app, an
Edge `--app=http://localhost:8501` shortcut gives it a window of its own, and Claude starts it
on request. **Packaging matters only when other people should install it.**

**A rewrite** (Tauri and Rust, Electron and TypeScript, .NET) buys a small installer and a
native overlay. It does not remove Python while the offline engine is wanted (no equivalent
of `faster-whisper` was found elsewhere), and it throws away the transcript-correctness work
of the last five months, which is the valuable part of this app. Not recommended.

---

## 9. Measured on the owner's laptop, 2026-12-04

1. **The machine**: Intel Core Ultra 7 165H (16 cores, 22 threads), 64 GB RAM, NVIDIA RTX 500
   Ada with 4 GB, Intel Arc; ffmpeg 2025-08-20 (gyan.dev essentials); OBS 33.0.3 recording
   `.mkv` with one audio track to `Videos`.
2. **ffmpeg reads a recording that is still being written.** A 36-second Matroska file was
   written in real time by one ffmpeg process (H.264 + AAC) while another read it at 10, 20
   and 30 seconds: 9.0, 18.4 and 27.4 seconds of audio came out (so 1 to 2.6 seconds behind
   the writer), exit code 0, one warning line ("File ended prematurely"). `-ss 20` on the
   same growing file returned only the audio after 20 seconds. Not yet repeated on a file
   written by OBS.
3. **Streamlit 1.56.0, a fragment redrawn every 2 seconds with a growing text**, in the
   session's browser pane, a scratch page outside the repo:

   | Shown with | Selection after the next redraws |
   |---|---|
   | `st.code` | kept; a whole-block selection **grows with the new text**; it has a built-in copy button |
   | `st.text` | kept, and grows |
   | `st.markdown` | kept, at its old extent |
   | `st.text_area` (text passed as its value) | **lost**: the element is replaced on every change |
   | `st.chat_input` | a half-typed question and the focus stay |

   The selection was made by script, not by mouse; a real Ctrl+A in the page selects the whole
   page, so the live page should hold little else, or offer the copy button.
4. **A Python window can leave the screen capture.** A small Tk window, then
   `SetWindowDisplayAffinity(hwnd, 0x11)` through `ctypes` (the call returned 1, the affinity
   read back as 0x11): a screen grab of the pixels under it showed the window's colour in
   100% of them before the call and in 0% after, while the window stayed visible on the
   monitor. The grab was a GDI one (Pillow's `ImageGrab`); Teams' own sharing was not tried.

---

## 10. Law, privacy, ethics

Not legal advice. The Serbian text was read by the session on paragraf.rs (Krivični zakonik,
"Sl. glasnik RS" up to 63/2026); the rest comes from law-firm notes and the providers' own
policy pages.

- **Serbia, Criminal Code Art. 143** (*neovlašćeno prisluškivanje i snimanje*): "Ko posebnim
  uređajima neovlašćeno prisluškuje ili snima razgovor, izjavu ili kakvo saopštenje **koji mu
  nisu namenjeni**" is punished by a fine or three months to three years. The offence is
  about conversations *not meant for the person recording*; a participant in the call is
  outside its words. No commentary or court decision on a participant recording was found,
  so this is a reading of the text, not settled practice. **Art. 145** punishes publishing
  or showing a recording of someone's voice of a personal character without consent;
  **Art. 146** unauthorized collection of personal data. A transcript of a client's words is
  plausibly personal data under the data protection law (ZZPL); its articles were not
  opened, so that is the session's reading.
- **Germany** §201 StGB punishes recording another person's non-public spoken words without
  consent, and German commentary treats automatic transcription as recording. **US**:
  federal law is one-party consent, but California, Florida, Illinois, Washington and others
  need everyone's consent; law firms advise applying the strictest rule among the
  participants' locations. Suits against Otter (N.D. Cal., consolidated 2025) and Fireflies
  (Illinois, December 2025) target tools that recorded people who never agreed; no ruling
  was found.
- **Clients.** Teams announces its own recording to everyone; a tool that listens to the
  speakers announces nothing. Companies are banning third-party notetakers, and a contractor
  under an NDA who sends a client's meeting to another processor should check that the
  contract allows it.
- **Where the audio and text would go** *[providers' policy pages]*:

  | Provider | Trains on it by default | Kept |
  |---|---|---|
  | Soniox | no | nothing, unless asked for |
  | Azure Speech (real-time) | no | nothing at rest |
  | Google Speech-to-Text | no, unless data logging is switched on | nothing by default |
  | OpenAI API | no | file transcription endpoint: nothing for abuse monitoring; Realtime endpoint and chat: up to 30 days |
  | Anthropic API | not stated on the page read | 30 days |
  | Deepgram | **yes, unless opted out** per request | not stated |
  | ElevenLabs | **yes, unless opted out** in the account | up to 3 years, in the US |
  | AssemblyAI | policy silent | US-hosted |
  | Cluely | Terms: **yes for Free and Pro** | not stated |

- **The practice that is safe everywhere**: say it. One line in the invitation or at the
  start ("I use a tool that transcribes this call for my notes; the audio is not kept; tell
  me if you want it off"), stating only what is true for the stack in use. A hidden
  assistant on a client call is the thing those bans and suits are aimed at; the owner does
  not need the hiding, and this is one more reason to leave it for last.

---

## 11. Recommendation

*The session's view. The owner decides; nothing here is done.*

**Do not buy Cluely, do not rewrite the app, do not start with a desktop shell. Build a
small live mode in this repo, in steps, each useful by itself.**

Why build rather than adopt:
- R3 (Serbian) removes most products; R4 (the Teams desktop app, no browser) removes Tactiq;
  R5 removes the Soniox app and Meetily; the open projects that remain are days or months
  old with one maintainer each, and the complete one (Natively) may not be used for client
  work.
- What the owner asks for is small: text that grows, a copy button, a chat. The expensive
  parts are bought (speech-to-text per hour) or exist here (the OpenAI client, cost records,
  the chat request pattern, the command line, the Claude skill, History).
- It keeps the meeting's audio on providers the owner chooses, which none of the subscription
  tools allow.

**Step 0. Two try-outs before any code (an evening, $0).**
The Soniox app's free plan on one Serbian call (does the text arrive, can it be copied), and
the Teams transcript panel in a meeting he organizes. If either already satisfies him, stop
here.

**Step 1. Choose the speech engine on his own speech (about an hour, under $1, needs his
OK for the spend).** Ten minutes of a real Serbian and English meeting, played at real speed
into the three candidates of §6.8 (OpenAI's live model first, since it is the owner's
choice), measuring how far behind the text is and how many words are wrong. It starts with
the one-cent question whether OpenAI's live model accepts Serbian at all. The same
comparison answers the 2027-02-26 migration of the recorded path (PROJECT.md §5 P1), so it
is due anyway.

**Step 2. The live engine, without any page (two to three days).** A UI-free module
(`live.py`) and a command (`cli.py live start | stop | status`): the meeting's sound in,
streamed to the chosen engine, the text appended with times to `live_<start>.txt` beside
the recordings as it becomes final. The sound comes from PyAudioWPatch (what the speakers
play, plus the microphone), mixed into one stream to start with; "me" against "them" as two
streams later. The growing OBS recording (§7) stays as a source that needs no new
dependency, for the pieces fallback. The file alone already gives the owner what he asked
for (open it in any editor, Ctrl+A, Ctrl+C) and gives one thing more: **his Claude Code
session can read it during the meeting and answer with the client project's repo and
documents in front of it.** The skill gains "start live", "what did they just ask", "stop".
After the meeting the usual accurate transcription of the recording runs as it does today;
the live text is a draft.

**Step 3. A "Live" page in the Streamlit app (half a day).** A fragment that shows the file
in `st.code` (selection and copy measured to work), Start and Stop, and, if still wanted,
`st.chat_input` whose question goes to a chat model together with the transcript so far
(R5), with the cost recorded like a title's.

**Step 4, only if the first three are in daily use.** Quick-answer buttons and hotkeys
("answer the last question", "summarize the last five minutes"); a glossary per project;
the summary and follow-up email after the call; a second engine.

**Step 5, only if wanted.** A small always-on-top window in NiceGUI's native mode that can be
excluded from screen capture; a global hotkey; a screenshot as context (the vision code
exists). This is the whole of "what Cluely does", and the first point where anything other
than the current stack is touched.

**One tool or two?** One repo. The live mode shares the key, the client, the costs, History,
the command line and the skill; it should be its own module and its own page, so that it
could be lifted out later, but a second repo now would duplicate all of that.

**Cost in use**: speech-to-text $0.12 to about $1 per meeting hour and stream, depending on
the engine (§6; about $10 to $22 for 40 hours a month on two streams with the two
candidates of §6.8), plus a few cents per answer from a chat model; against $25 to $40 a
month for Cluely Pro, which has no Serbian.

---

## 12. What the owner did not ask about

1. **Claude Code as the answering side.** Described in step 2. It also removes the need for
   most of an in-app chat.
2. **Consent and client contracts** (§10). Decide the sentence he will say, and which
   meetings are never transcribed live.
3. **The price he remembered is out of date**: Cluely Pro is $39.99 monthly; and its Terms
   allow training on Pro users' meetings.
4. **"Open source" in this niche is unstable**: three of the best-known projects changed to
   closed or non-commercial licences within six months of 2026. Anything adopted should be
   pinned to a version and its licence file read on the day.
5. **Headphones.** With loudspeakers the microphone hears the others, and "me" and "them"
   blur. A wired or USB headset avoids both that and the Bluetooth hands-free drop.
6. **A project glossary** (client names, product names, people) passed to the engine as
   keywords or context improves exactly the words that matter in a sales call; several
   engines accept one.
7. **The 2027-02-26 retirement** of every OpenAI model this app uses makes the engine
   comparison (step 1) necessary with or without a live mode.
8. **An offline live mode** may be possible on this laptop's 4 GB NVIDIA card for meetings
   that must not leave the machine (§6); `LOCAL_DEVICE` is CPU by default today.
9. **In his own Teams meetings** the built-in transcript is free and announced to everyone
   by Teams itself, which settles the consent question for those meetings.

---

## 13. Parity checklist: Cluely's functions against the steps above

| Cluely function | Step | What it needs here |
|---|---|---|
| Live transcript | 2 | capture, pause cutting, engine, file |
| Copy the transcript | 2, 3 | the file; `st.code` copy button |
| Ask about the meeting so far | 2 (Claude Code), 3 (in the page) | chat request with the transcript as context |
| Answer on a hotkey ("what do I say") | 4 | preset prompts, a global hotkey |
| Reading the screen | not wanted (R9); step 5 if ever | a screenshot through the existing vision code |
| Summary and notes at the end | 4 | one chat request (PROJECT.md §5 P5 already has "Meeting summary and action items") |
| Follow-up email draft | 4 | one chat request |
| Custom instructions, uploaded files | 4 | a per-project context file; with Claude Code, the project folder itself |
| Questions about past meetings | exists | Claude Code over the transcripts in the Meeting folders; History search in the app |
| "Me" against "them" | 2 (second source) | two capture streams |
| Hidden from screen sharing | 5 | own window + `WDA_EXCLUDEFROMCAPTURE` |
| Phone app, team features | not planned | |

---

## 14. Open questions and tests, cheapest first

| # | Question | How | Cost |
|---|---|---|---|
| T1 | Does ffmpeg read OBS's own growing `.mkv`, and how far behind? | one-minute OBS test recording, read at 20 and 40 s | 5 min, $0 |
| T2 | Can the Teams transcript panel be selected and copied; how does Latin-script speech come out? | a meeting the owner organizes | 10 min, $0 |
| T3 | Soniox app on a Serbian call: text, copy, credits | free plan | 30 min, $0 |
| T4a (**done 2026-12-04 23:15: yes**, both, and Croatian and Bosnian; about $0.004) | Does OpenAI's live model accept Serbian (and Macedonian)? | one transcription session with `languages: ["sr"]`, a few seconds of audio | 10 min, about a cent, owner's OK |
| T4 | Which engine for Serbian + English, live and recorded | 10 minutes of real audio through the §6.8 candidates | 1 h, under $1, owner's OK |
| T5 | Does PyAudioWPatch capture Teams' audio on this laptop while OBS records, with the headset in use? | scratch script, a test call | 30 min, $0 |
| T6 | A Tk window leaves a screen grab after one `ctypes` call (§9). Does a pywebview or NiceGUI native window too, and does Teams' sharing leave it out? | scratch window, a test call with screen sharing | 15 min, $0 |
| T7 | Does `large-v3-turbo` keep up with live speech on the RTX 500 Ada? | scratch run, CUDA | 30 min, $0 |

---

## 15. Sources

Primary pages behind the statements above, all opened on 2026-12-04; the complete lists, with
the pages that failed to open, are at the end of each notes file.

- Cluely: cluely.com (`/pricing`, `/terms`, `/privacy-policy`, `/download`,
  `/undetectability`, `/mobile`); TechCrunch 2026-03-05 and 2025-06-20; Trustpilot.
- Open source: GitHub API and LICENSE histories of `iamsrikanthnani/pluely`,
  `Natively-AI-assistant/natively-cluely-ai-assistant`, `screenpipe/screenpipe`,
  `Zackriya-Solutions/meetily`, `fastrepl/anarlog`, `TechyCSR/OpenCluely`,
  `iskandaryv/meetingly-ai`, `Laxcorp-Research/project-raven`, `chidiwilliams/buzz`,
  `QuentinFuxa/WhisperLiveKit`, `KoljaB/RealtimeSTT`, `SevaSk/ecoute`, `sohzm/cheating-daddy`.
- Commercial: pricing and language pages of Tactiq, Soniox, Hedy, Otter, Jamie, Fathom,
  Fireflies, Granola, Krisp, Read.ai, tl;dv; Microsoft Support "View live transcription in
  Microsoft Teams meetings", Microsoft Learn "Teams meeting transcription and captions",
  Microsoft 365 Copilot pricing; Windows Live Captions help page.
- Windows and architecture: Microsoft Learn (Loopback Recording, ApplicationLoopback sample,
  SetWindowDisplayAffinity, Artifact Signing quickstart and FAQ); MDN and Chrome docs for
  `getDisplayMedia`; PyPI pages of PyAudioWPatch, soundcard, sounddevice, streamlit,
  pyinstaller, Nuitka, briefcase, ctranslate2, faster-whisper; NiceGUI, Electron, Tauri, OBS
  and ffmpeg documentation; IOActive on the capture-exclusion flag.
- Law and privacy: paragraf.rs (Krivični zakonik); gesetze-im-internet.de §201 StGB; Heuking
  (2026-04-30) and Mayer Brown (2026-06-03) on AI notetakers; the privacy pages of OpenAI,
  Anthropic, Deepgram, Soniox, ElevenLabs, AssemblyAI, Azure Speech and Google
  Speech-to-Text.
- Reddit, through ChatGPT: 23 threads, listed with links in `reddit-chatgpt.md`.
