import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

const gestureNameEl = document.getElementById("gesture-name");
const gestureConfEl = document.getElementById("gesture-conf");
const holdProgressEl = document.getElementById("hold-progress");
const statusMsgEl = document.getElementById("status-msg");
const loginBtn = document.getElementById("login-btn");

const albumArtEl = document.getElementById("album-art");
const trackTitleEl = document.getElementById("track-title");
const trackArtistEl = document.getElementById("track-artist");

// Debounce & swipe state
const WINDOW_SIZE = 3;
const CONF_THRESHOLD = 0.70;
const HOLD_MS = 120;
const COOLDOWN_MS = 600;

const history = [];
const wristXs = [];
let missedFrames = 0;
let candidate = "neutral";
let candidateStart = 0;
let lastTrigger = 0;
let handLandmarker = null;
let classifier = null;
let lastVideoTime = -1;
let lastPredictTime = 0;
let isPredicting = false;

const CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],[0,17]
];

function majorityVote(arr) {
  const counts = {};
  let best = "neutral", bestCount = 0;
  for (const item of arr) {
    counts[item] = (counts[item] || 0) + 1;
    if (counts[item] > bestCount) { best = item; bestCount = counts[item]; }
  }
  return best;
}

function drawLandmarks(landmarks) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarks) return;

  ctx.strokeStyle = "#1db954";
  ctx.lineWidth = 2;
  for (const [a, b] of CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(landmarks[a].x * canvas.width, landmarks[a].y * canvas.height);
    ctx.lineTo(landmarks[b].x * canvas.width, landmarks[b].y * canvas.height);
    ctx.stroke();
  }

  ctx.fillStyle = "#facc15";
  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc(lm.x * canvas.width, lm.y * canvas.height, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

let statusTimer = null;

function showStatusError(msg) {
  statusMsgEl.textContent = msg;
  if (statusTimer) clearTimeout(statusTimer);
  statusTimer = setTimeout(() => {
    statusMsgEl.textContent = "";
  }, 4000);
}

let busy = false;
let held = null;
let failedPose = null;
async function triggerControl(payload) {
  if (busy) return showStatusError("Waiting for Spotify. Try again shortly.");
  busy = true;
  let completed = false;
  try {
    const resp = await fetch("/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showStatusError(data.detail || "Spotify error");
      return;
    }
    completed = true;
    statusMsgEl.textContent = "";
    if (data.current_track) {
      updateNowPlayingUI({ authenticated: true, ...data.current_track });
    } else if (data.status && data.status !== "ignored") {
      setTimeout(refreshNowPlaying, 350);
    }
  } catch (err) {
    showStatusError("Backend connection error");
  } finally {
    busy = false;
    if (!completed && payload.gesture) {
      held = null;
      candidate = "neutral";
      history.length = 0;
      failedPose = payload.gesture;
      lastTrigger = performance.now();
    }
  }
}

function updateNowPlayingUI(data) {
  if (!data.authenticated) {
    loginBtn.textContent = "Connect Spotify";
    trackTitleEl.textContent = "Spotify disconnected";
    trackArtistEl.textContent = "Connect Spotify to control playback";
    albumArtEl.classList.add("hidden");
    return;
  }
  loginBtn.textContent = "Spotify Connected";
  if (data.error) {
    trackTitleEl.textContent = "Playback status unavailable";
    trackArtistEl.textContent = data.error;
    albumArtEl.classList.add("hidden");
    return;
  }
  if (data.track) {
    trackTitleEl.textContent = data.track.name || "Unknown";
    trackArtistEl.textContent = data.track.artists || "";
    if (data.track.album_art) {
      albumArtEl.src = data.track.album_art;
      albumArtEl.classList.remove("hidden");
    }
  } else {
    trackTitleEl.textContent = "No active track";
    trackArtistEl.textContent = "Open Spotify on the same account and start a track";
    albumArtEl.classList.add("hidden");
  }
}

async function refreshNowPlaying() {
  try {
    const resp = await fetch("/now-playing");
    if (resp.ok) updateNowPlayingUI(await resp.json());
  } catch { /* ignore */ }
}

function handlePrediction(pred, t) {
  if (!pred || missedFrames > 4) return;
  const gated = pred.confidence >= CONF_THRESHOLD ? pred.gesture : "neutral";
  if (gated !== failedPose) failedPose = null;
  history.push(gated);
  if (history.length > WINDOW_SIZE) history.shift();

  const smoothed = majorityVote(history);
  gestureNameEl.textContent = smoothed;
  gestureConfEl.textContent = `(${pred.confidence.toFixed(2)})`;

  if (smoothed !== held) held = null;
  if (!busy && !held && !failedPose && t - lastTrigger >= COOLDOWN_MS && smoothed !== "neutral") {
    if (smoothed !== candidate) {
      candidate = smoothed;
      candidateStart = t;
    }
    const elapsed = t - candidateStart;
    holdProgressEl.style.width = `${Math.min(100, (elapsed / HOLD_MS) * 100)}%`;
    if (elapsed >= HOLD_MS) {
      lastTrigger = t;
      candidate = "neutral";
      history.length = 0;
      holdProgressEl.style.width = "0%";
      held = smoothed;
      triggerControl({ gesture: smoothed });
    }
  } else {
    candidate = "neutral";
    holdProgressEl.style.width = "0%";
  }
}

function processFrame() {
  if (video.readyState >= 2 && handLandmarker) {
    if (video.currentTime !== undefined && video.currentTime === lastVideoTime) {
      requestAnimationFrame(processFrame);
      return;
    }
    if (video.currentTime !== undefined) lastVideoTime = video.currentTime;

    const now = performance.now();
    const result = handLandmarker.detectForVideo(video, now);
    const lms = result.landmarks?.[0] || null;
    drawLandmarks(lms);

    if (lms) {
      missedFrames = 0;
      // Mirrored display: moving hand left on screen increases raw x
      if (busy) wristXs.length = 0;
      else wristXs.push(lms[0].x);
      if (!busy && wristXs.length > 15) wristXs.shift();

      if (!busy && wristXs.length >= 3 && (now - lastTrigger >= COOLDOWN_MS)) {
        const minX = Math.min(...wristXs);
        if (wristXs[wristXs.length - 1] - minX >= 0.10) {
          wristXs.length = 0;
          lastTrigger = now;
          gestureNameEl.textContent = "swipe_left";
          triggerControl({ gesture: "swipe_left" });
        }
      }

      const handedness = result.handednesses?.[0]?.[0]?.categoryName || "Right";
      const coords = lms.map(p => [p.x, p.y, p.z]);

      if (classifier) {
        // Local inference (<0.1ms): no network round-trip to Render
        handlePrediction(classifier.predict(coords, handedness), now);
      } else if (!isPredicting && now - lastPredictTime >= 80) {
        // Fallback to /predict when local classifier isn't loaded
        lastPredictTime = now;
        isPredicting = true;
        fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: AbortSignal.timeout(5000),
          body: JSON.stringify({ landmarks: coords, handedness }),
        })
          .then(resp => resp.ok ? resp.json() : Promise.reject())
          .then(pred => handlePrediction(pred, performance.now()))
          .catch(() => { gestureNameEl.textContent = "Prediction unavailable — retrying"; history.length = 0; candidate = "neutral"; })
          .finally(() => {
            isPredicting = false;
          });
      }
    } else {
      missedFrames += 1;
      if (missedFrames > 4) { wristXs.length = 0; failedPose = null; held = null; history.length = 0; candidate = "neutral"; }
      holdProgressEl.style.width = "0%";
    }
  }
  requestAnimationFrame(processFrame);
}

async function init() {
  document.querySelectorAll("[data-action]").forEach(btn => {
    btn.addEventListener("click", () => triggerControl({ action: btn.dataset.action }));
  });

  refreshNowPlaying();
  setInterval(refreshNowPlaying, 5000);
  const modelPromise = Promise.all([
    import("/static/classifier.js"),
    fetch("/static/gesture_model.json").then(r => (r.ok ? r.json() : null)),
  ])
    .then(([{ GestureClassifier }, modelData]) => {
      if (modelData) classifier = new GestureClassifier(modelData);
    })
    .catch(() => { /* fallback to /predict */ });

  const streamPromise = navigator.mediaDevices
    .getUserMedia({ video: { width: 640, height: 480 } })
    .then(async stream => {
      video.srcObject = stream;
      await video.play();
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    });

  const visionPromise = FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  ).then(vision => {
    const createTracker = delegate => HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate,
      },
      runningMode: "VIDEO",
      numHands: 1,
    });
    return createTracker("GPU").catch(() => createTracker("CPU"));
  });

  [, , handLandmarker] = await Promise.all([modelPromise, streamPromise, visionPromise]);

  statusMsgEl.textContent = "";

  requestAnimationFrame(processFrame);
}

init().catch(err => {
  showStatusError(`Init error: ${err.message}`);
});
