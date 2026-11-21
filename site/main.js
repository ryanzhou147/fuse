// The sample video always plays. While the live demo on the author's PC answers (GET /status,
// tools/play.py --public), Play sits on the dimmed sample.
const play = document.getElementById("play");
const live = document.getElementById("live");
const demo = document.getElementById("demo");
const seats = document.getElementById("seats");
const status = new URL("status", play.href);
const touch = matchMedia("(pointer: coarse)").matches;  // phones can watch, not play

if (touch) play.textContent = "Watch live";

async function check() {
  if (document.hidden) return;  // a background tab does not ask
  try {
    const r = await fetch(status, {cache: "no-store", signal: AbortSignal.timeout(4000)});
    if (!r.ok) throw new Error(r.status);
    const s = await r.json();
    play.hidden = s.full;
    seats.textContent = s.full ? "The live demo is full. Try again in a minute."
      : touch ? "Playing needs a keyboard." : `${4 - s.players} of 4 seats free`;
    live.hidden = false;
  } catch {
    live.hidden = true;  // offline: only the sample
  }
  demo.classList.toggle("on", !live.hidden);
}

check();
setInterval(check, 5000);
document.addEventListener("visibilitychange", check);
if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
  const v = document.querySelector("video");
  v.pause();
  v.controls = true;
}
