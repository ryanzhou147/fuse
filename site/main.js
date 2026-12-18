// The sample video always plays. Where the browser has WebGPU and a keyboard, Play sits on the
// dimmed sample: the game and the model then run on this computer (site/play).
const live = document.getElementById("live");
const demo = document.getElementById("demo");
const touch = matchMedia("(pointer: coarse)").matches;  // phones: no keys, and mostly no WebGPU

if (navigator.gpu && !touch) {
  live.hidden = false;
  demo.classList.add("on");
}
if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
  const v = document.querySelector("video");
  v.pause();
  v.controls = true;
}
