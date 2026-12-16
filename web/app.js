"use strict";

const RECORDING_TYPE = "audio/webm;codecs=opus";
const MIN_RECORDING_MS = 300;

const log = document.getElementById("log");
const statusLine = document.getElementById("status");
const errorBox = document.getElementById("error");
const confirmBox = document.getElementById("confirm");
const talkButton = document.getElementById("talk");
const textForm = document.getElementById("text-form");
const textInput = document.getElementById("text-input");

const sessionId = crypto.randomUUID();
let maxAudioSeconds = 30;
let busy = false; // a turn is being sent or answered
let holding = false; // the talk button is held down
let starting = false; // waiting for the microphone
let recording = null; // { recorder, stream, chunks, startedAt, timer }

function setStatus(text) {
  statusLine.textContent = text;
}

function showError(text) {
  errorBox.textContent = text;
  errorBox.hidden = false;
}

function clearError() {
  errorBox.hidden = true;
  errorBox.textContent = "";
}

// Controls stay focusable during a turn (aria-disabled, not disabled) so keyboard
// focus is not lost; every handler checks `busy` before acting.
function setBusy(value) {
  busy = value;
  for (const control of document.querySelectorAll("button, input")) control.setAttribute("aria-disabled", String(value));
}

function addEntry(who, text, className) {
  const item = document.createElement("li");
  if (className) item.className = className;
  const label = document.createElement("span");
  label.className = "who";
  label.textContent = who;
  const body = document.createElement("span");
  body.textContent = text;
  item.append(label, body);
  log.append(item);
  log.scrollTop = log.scrollHeight;
  return body;
}

// Reads a server-sent event stream from a fetch response body.
async function readEvents(response, onEvent) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let end;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const name = /^event: (.*)$/m.exec(block);
      const data = /^data: (.*)$/m.exec(block);
      if (name && data) onEvent(name[1], JSON.parse(data[1]));
    }
  }
}

async function rejectionMessage(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
  } catch {
    // The body was not JSON; fall through to the generic message.
  }
  return `The server returned an error (status ${response.status}).`;
}

// Sends one turn (audio or text) and renders the events as they arrive.
async function sendTurn(fields) {
  if (busy) return;
  const body = new FormData();
  body.append("session_id", sessionId);
  for (const field of fields) body.append(...field);

  clearError();
  confirmBox.hidden = true;
  setBusy(true);
  setStatus("Sending.");
  let reply = null;
  let finished = false;
  let needsConfirmation = false;
  try {
    const response = await fetch("/api/turn", { method: "POST", body });
    if (!response.ok) {
      showError(await rejectionMessage(response));
      return;
    }
    await readEvents(response, (name, data) => {
      if (name === "transcript") {
        addEntry("You", data.text);
        setStatus("Thinking.");
      } else if (name === "tool_call") {
        addEntry("Tool", `${data.name}: ${data.result.status}`, "tool");
        needsConfirmation = data.result.status === "needs_confirmation";
      } else if (name === "text") {
        reply = reply || addEntry("Agent", "");
        reply.textContent += data.delta;
        log.scrollTop = log.scrollHeight;
      } else if (name === "error") {
        showError(data.message);
        finished = true;
      } else if (name === "done") {
        finished = true;
      }
    });
    if (!finished) showError("The connection closed before the reply was complete. Please try again.");
  } catch {
    showError("Could not reach the server. Check that it is running and try again.");
  } finally {
    setBusy(false);
    setStatus("Ready.");
    confirmBox.hidden = !(finished && needsConfirmation);
  }
}

function microphoneError(error) {
  if (error.name === "NotAllowedError" || error.name === "SecurityError") {
    return "Microphone access was denied. Allow it in the browser settings, or type your question instead.";
  }
  if (error.name === "NotFoundError") {
    return "No microphone was found. Type your question instead.";
  }
  return "The microphone could not be started. Type your question instead.";
}

function stopTracks(stream) {
  for (const track of stream.getTracks()) track.stop();
}

async function startRecording() {
  holding = true;
  if (busy || starting || recording) return;
  clearError();
  if (!navigator.mediaDevices || !window.MediaRecorder || !MediaRecorder.isTypeSupported(RECORDING_TYPE)) {
    showError("This browser cannot record WebM Opus audio. Type your question instead.");
    return;
  }
  starting = true;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } }); // mono is enough for speech
  } catch (error) {
    showError(microphoneError(error));
    return;
  } finally {
    starting = false;
  }
  if (!holding) {
    // The button was released while the permission prompt was open.
    stopTracks(stream);
    setStatus("Microphone is ready. Hold the button while you speak.");
    return;
  }
  const recorder = new MediaRecorder(stream, { mimeType: RECORDING_TYPE, audioBitsPerSecond: 32000 });
  const chunks = [];
  recorder.addEventListener("dataavailable", (event) => chunks.push(event.data));
  recorder.addEventListener("stop", finishRecording);
  recorder.start();
  recording = {
    recorder,
    stream,
    chunks,
    startedAt: performance.now(),
    timer: setTimeout(stopRecording, maxAudioSeconds * 1000),
  };
  talkButton.setAttribute("aria-pressed", "true");
  setStatus("Listening. Release to send.");
}

function stopRecording() {
  holding = false;
  if (recording && recording.recorder.state === "recording") recording.recorder.stop();
}

function finishRecording() {
  const { stream, chunks, startedAt, timer } = recording;
  recording = null;
  clearTimeout(timer);
  stopTracks(stream);
  talkButton.setAttribute("aria-pressed", "false");
  const durationMs = Math.round(performance.now() - startedAt);
  if (durationMs < MIN_RECORDING_MS) {
    setStatus("That was too short. Hold the button while you speak.");
    return;
  }
  const clip = new Blob(chunks, { type: "audio/webm" });
  sendTurn([["audio", clip, "turn.webm"], ["duration_ms", String(durationMs)]]);
}

talkButton.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  talkButton.setPointerCapture(event.pointerId);
  startRecording();
});
talkButton.addEventListener("pointerup", stopRecording);
talkButton.addEventListener("pointercancel", stopRecording);
talkButton.addEventListener("blur", stopRecording);
talkButton.addEventListener("keydown", (event) => {
  if (event.key !== " " && event.key !== "Enter") return;
  event.preventDefault(); // no click, no page scroll
  if (!event.repeat) startRecording();
});
talkButton.addEventListener("keyup", (event) => {
  if (event.key === " " || event.key === "Enter") stopRecording();
});

textForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = textInput.value.trim();
  if (!text || busy) return; // keep what was typed until the current turn ends
  textInput.value = "";
  sendTurn([["text", text]]);
});

// Confirm and Cancel are ordinary turns: they go through the agent like speech does.
document.getElementById("confirm-yes").addEventListener("click", () => sendTurn([["text", "Yes, confirm."]]));
document.getElementById("confirm-no").addEventListener("click", () => sendTurn([["text", "No, cancel."]]));

fetch("/api/config")
  .then((response) => response.json())
  .then((limits) => {
    maxAudioSeconds = limits.max_audio_seconds;
    textInput.maxLength = limits.max_text_chars;
  })
  .catch(() => showError("Could not reach the server. Check that it is running and reload the page."));
