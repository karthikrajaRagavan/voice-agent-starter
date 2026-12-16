# voice-agent-starter

A minimal voice-in, text-out agent: the browser records a spoken turn, the server transcribes it, an agent with tools answers, and the reply streams back as text.

The sample use case is a fictional library help desk. You can ask for the opening hours, list your loans, renew a loan or reserve a book. All data is made up and lives in memory.

The whole app runs offline with a fake speech-to-text provider and a rule-based stand-in for the model. Real providers (Google Cloud Speech-to-Text and Gemini) are included but were not run live. See "What was not tested".

![The page after three typed turns with the offline providers: opening hours, a list of loans, and a reservation waiting for confirmation](docs/screenshot.png)

The page after three turns with the offline providers. The reservation waits for Confirm, because the tool layer will not change anything without it.

## One turn

```
Browser                                    Server
-------                                    ------
hold the button
MediaRecorder records WebM/Opus
release
        ---- POST /api/turn ------------>  check size, type and duration
             (audio + session id)          speech-to-text, one call for the whole clip
        <--- event: transcript ----------
                                           agent loop:
                                             model proposes a tool call or an answer
                                             tool layer validates the arguments,
                                             applies the confirmation rule, runs the tool
        <--- event: tool_call -----------
        <--- event: text (many deltas) --    model answers
        <--- event: done ----------------  turn stored in the session history (capped)
show transcript and reply
```

A typed question and the Confirm and Cancel buttons use the same endpoint and the same agent loop. They only skip speech-to-text.

## Quick start, offline

Written and tested with Python 3.11. Newer versions were not tried.

```
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
make test
make run
```

Open http://127.0.0.1:8000 and hold the button. The fake speech-to-text provider ignores the audio and returns the next line of a short script, in this order:

1. "What are your opening hours on Saturday?"
2. "Which books do I have on loan?"
3. "I would like to reserve Maps of Small Islands."
4. "Yes, go ahead."

You can also type into the text box, or call the API directly:

```
curl -N -F session_id=demo-session \
     -F 'text=What are your opening hours on Saturday?' \
     http://127.0.0.1:8000/api/turn
```

```
event: transcript
data: {"text": "What are your opening hours on Saturday?", "source": "text"}

event: tool_call
data: {"name": "get_opening_hours", "args": {"day": "saturday"}, "result": {"status": "ok", "hours": {"saturday": "10:00 to 16:00"}, "summary": "Opening hours: Saturday 10:00 to 16:00."}}

event: text
data: {"delta": "Opening "}

(more text events)

event: done
data: {}
```

With an audio upload, the header `X-Fake-Transcript` picks a scripted line by name (`hours`, `loans`, `renew`, `reserve`, `yes`, `no`). Only the fake provider reads it.

## With real providers

Both providers were written against the installed SDK versions and tested with stubbed clients only. They have not been run against the live services.

| Provider | Setting | SDK | Credentials |
| --- | --- | --- | --- |
| Google Cloud Speech-to-Text, synchronous `recognize` | `STT_PROVIDER=google` | google-cloud-speech 2.41.0 | Application Default Credentials for a project with the Speech-to-Text API enabled |
| Gemini with function calling | `AGENT_PROVIDER=gemini` | google-genai 3.10.0 | `GEMINI_API_KEY` |

```
export STT_PROVIDER=google
export AGENT_PROVIDER=gemini
export GEMINI_API_KEY=your-key
make run
```

You can switch one provider at a time, for example the real model with the fake speech-to-text. Keep keys in your shell or a secret manager. `.env` files are ignored by git.

Settings, all optional:

| Variable | Default | Meaning |
| --- | --- | --- |
| `STT_PROVIDER` | `fake` | `fake` or `google` |
| `AGENT_PROVIDER` | `rule` | `rule` or `gemini` |
| `STT_LANGUAGE` | `en-US` | Language code sent to speech-to-text |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Model name. The default was not checked against the live API |
| `MAX_UPLOAD_BYTES` | `1000000` | Largest audio upload |
| `MAX_AUDIO_SECONDS` | `30` | Longest recording |
| `MAX_TEXT_CHARS` | `500` | Longest typed question |
| `MAX_HISTORY_TURNS` | `10` | Turns kept per session |
| `MAX_SESSIONS` | `200` | Sessions kept in memory |

## Layout

```
server/
  app.py            FastAPI app, POST /api/turn, server-sent events
  audio.py          upload checks: type, size, duration
  config.py         settings from environment variables
  sessions.py       in-memory sessions with a cap
  stt/
    base.py         speech-to-text interface
    fake.py         scripted transcripts, offline
    google.py       Google Cloud Speech-to-Text
  agent/
    base.py         messages, tool calls, model interface
    loop.py         the agent loop and the capped history
    tools.py        the four tools, argument validation, confirmation rule
    library.py      sample data
    rule.py         keyword-based stand-in for a model, offline
    gemini.py       Gemini with function calling
web/                index.html, app.js, style.css, favicon.svg (no build step, no framework)
tests/              pytest suite, no network
scripts/
  browser_check.py  drives the page in Chrome with a fake microphone
```

## Design choices

**One synchronous transcription per turn.** The browser records the whole turn and uploads it once. The server makes one speech-to-text call and gets one transcript. There is no audio streaming, no partial results and no end-of-speech detection to get wrong: releasing the button ends the turn. The cost is latency, because nothing happens until the user stops talking. That is the right trade for a first version. Streaming speech-to-text can replace this step later without touching the agent.

**Text out first, speech out later.** The reply is streamed as text. Text is easy to inspect, test and log, and it shows whether the agent is right before any work goes into how it sounds. The model is told to write short plain sentences so the same replies can be spoken later.

**Safety checks live in the tools.** The model only proposes tool calls. Code decides what runs. Every call is validated (known tool, known arguments, types, lengths, allowed values). A tool that changes data (`renew_loan`, `reserve_book`) runs only when the same call with the same arguments was proposed in the previous turn and the user's message in the current turn is a clear yes. Anything else returns `needs_confirmation` and changes nothing. A prompt can ask a model to confirm first, but a prompt is not a guarantee, so the rule is in `server/agent/tools.py` and the tests try to get around it.

**Every input takes the same path.** Speech, typed text and the Confirm button all become a user turn that goes through the agent and the tool layer. There is no second code path that could skip a check.

**Providers sit behind two small interfaces.** `SpeechToText.transcribe` and `ModelProvider.step`. The fake and rule providers make the app and the tests run with no network and no keys. The rule provider follows the same contract as a real model: it can only propose calls and words.

**The microphone is open only while the button is held.** The stream is requested on press and released when the recording stops.

**Server-sent events over a POST response.** One request, one stream, nothing to keep open between turns. The page reads the stream with `fetch`.

## API

`POST /api/turn`, multipart form:

| Field | Meaning |
| --- | --- |
| `session_id` | 8 to 64 letters, digits, hyphens or underscores. The page generates a random one per load |
| `audio` | The recording: `audio/webm` (Opus) or `audio/wav` |
| `duration_ms` | Optional. Recording length as measured by the browser |
| `text` | A typed question, instead of `audio` |

Requests that fail validation get a normal HTTP error with a JSON `detail`: 400 (bad fields), 411 (no Content-Length), 413 (too large or too long), 415 (wrong audio type). After that the response is an event stream:

| Event | Data |
| --- | --- |
| `transcript` | `text`, `source` (`speech` or `text`) |
| `tool_call` | `name`, `args`, `result` |
| `text` | `delta` |
| `done` | empty |
| `error` | `message`. Sent instead of `done` |

## Limits

- This is a local demo. There is no authentication and no rate limiting. Do not put it on a public address as it is.
- Sessions, history and data are in memory in one process. A restart clears them.
- WAV duration is measured on the server. WebM from MediaRecorder has no duration in its header, so for WebM the server checks the duration the browser reports and relies on the byte limit as the hard bound.
- The yes check is a short English word list. It is strict on purpose: an unclear answer counts as no.
- The page records WebM/Opus. Browsers that cannot do that get a message and the text box.
- The first press may only open the permission prompt. The page says so and asks you to hold again.

## Next steps

- Streaming speech-to-text, so the transcript appears while the user speaks.
- Barge-in: let the user interrupt a reply.
- Speech out: speak the streamed text.
- Voice activity detection as an alternative to hold-to-talk.
- Persistent sessions and authentication.

## What was tested

Run on macOS with Python 3.11.0.

- `make test`: 69 pytest tests pass. They cover:
  - a spoken turn and a typed turn through the API with the fake speech-to-text and the rule agent, and the events they stream;
  - the confirmation rule, at the tool layer and through the agent loop with a model stub that keeps calling `reserve_book` without asking;
  - argument validation;
  - upload limits (size, duration, content type, content that does not match its type, missing Content-Length);
  - the history cap, the session cap and session isolation;
  - request and response mapping of the Google speech-to-text and Gemini providers, using real SDK types and stubbed clients.
- `make typecheck`: `mypy --strict` passes on `server/` and `scripts/`.
- `make run`, then loading the page and running typed and uploaded-WAV turns with `curl`.
- `make browser-check` in headless Google Chrome 158 with Chrome's fake microphone and the fake providers:
  - hold-to-talk with the mouse records, uploads and renders the transcript and reply;
  - hold-to-talk with Space and with Enter, and focus stays on the button;
  - a reservation shows Confirm and Cancel, and Confirm completes it;
  - the text box works;
  - a very short press is discarded;
  - a denied microphone, an upload over the size limit and a stopped server each show their error message.
- Checked once by hand with a deliberately slow model stub: text events reach the client as they are produced, not in one batch.

## What was not tested

- The Google speech-to-text provider against the live service. It is written against google-cloud-speech 2.41.0, not run live. Open questions: whether Chrome's recordings are accepted as `WEBM_OPUS` at 48 kHz without further settings, and recognition quality.
- The Gemini provider against the live API. It is written against google-genai 3.10.0, not run live. Open questions: whether the tool schemas, the function response ids and the default model name are accepted, and how well a real model follows the prompt.
- A real microphone and real speech. The browser check uses Chrome's generated test tone, and the fake provider never decodes audio.
- Browsers other than Chrome on macOS. No Firefox, Safari or mobile browser was tried.
- Screen readers. The page uses labels, a log region, status and alert roles and works by keyboard, but it was not tested with assistive technology.
- Load, concurrency and long-running use.

## License

MIT. See [LICENSE](LICENSE).
