const scrub = document.querySelector<HTMLInputElement>("#exposure")!;
const toggle = document.querySelector<HTMLButtonElement>("#play-film")!;
const position = document.querySelector<HTMLOutputElement>("#timecode")!;
const film = document.querySelector<HTMLElement>(".film")!;
const motion = matchMedia("(prefers-reduced-motion: reduce)");
let raf = 0;
let start = 0;
function seek(frame:number) {
  scrub.value = String(frame);
  film.style.setProperty("--col", (frame%5)*25+"%");
  film.style.setProperty("--row", Math.floor(frame/5)*20+"%");
  position.value = (frame/30).toFixed(3)+" s";
  scrub.setAttribute("aria-valuetext", "Frame "+(frame+1)+" of 30");
}
function pause(){
  cancelAnimationFrame(raf);
  raf = 0;
  toggle.textContent = scrub.value === "29" ? "Replay" : "Play";
}
function step(now:number) {
  const frame = Math.min(29, Math.max(0,Math.floor((now-start)*30/1000)));
  seek(frame);
  if(frame===29) pause();
  else raf=requestAnimationFrame(step);
}
function play(){
  if(scrub.value==="29")seek(0);
  start=performance.now()-Number(scrub.value)*1000/30;
  toggle.textContent="Pause";
  raf=requestAnimationFrame(step);
}
toggle.onclick=()=>raf?pause():play();
scrub.oninput=()=>{seek(Number(scrub.value));pause();};
motion.onchange=pause;
seek(0);
const enter = new IntersectionObserver(entries=>{
  if(!entries[0].isIntersecting)return;
  enter.disconnect();
  if(!motion.matches && !raf && scrub.value==="0")play();
},{threshold:.75});
enter.observe(film);
