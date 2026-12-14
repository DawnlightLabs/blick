// Animate once on entry. The document stays visible if the script never runs.
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const enter = new IntersectionObserver(entries=>{
  for(const entry of entries){
    if (!entry.isIntersecting) continue;
    enter.unobserve(entry.target);
    if(!reduced.matches) entry.target.classList.add("exposed");
  }
},{rootMargin:"0px 0px -3% 0px"});

document.querySelectorAll(".exposures,.print,.facts,.study,.chart,.section-heading,.start,.last-print,.experiment,.install,.results,.use")
  .forEach(element=>enter.observe(element));

const graph = document.querySelector<HTMLElement>(".chart");
if(graph){
  const rows = graph.parentElement!.querySelectorAll<HTMLElement>("tbody tr");
  const points = graph.querySelectorAll<SVGGElement>(".point");
  function emphasize(index:number){
    rows.forEach((r,i)=>r.classList.toggle("tracked",index===i));
    points.forEach((p,i)=>p.classList.toggle("tracked",index===i));
  }
  rows.forEach((row,i)=>{
    for(const target of [row,points[i]]){
      target.addEventListener("pointerenter",()=>emphasize(i));
      target.addEventListener("pointerleave",()=>emphasize(-1));
    }
  });
}

// A soft double exposure on the headline follows a mouse across the type.
const headline = document.querySelector<HTMLElement>(".hero h1 em");
if(headline){
  headline.onpointermove=e=>{
    if(reduced.matches || e.pointerType!=="mouse") return;
    const box = headline.getBoundingClientRect();
    headline.style.setProperty("--offset", ((e.clientX-box.left)/box.width-.5)*18+"px");
  };
  headline.onpointerleave=()=>headline.style.removeProperty("--offset");
}

export {};

// Highlight the study nearest the visible center. Native CSS handles all scrolling.
const studies = Array.from(document.querySelectorAll<HTMLElement>("#benchmarks .study"));
if (studies.length) {
  const desktop = matchMedia("(min-width:1024px) and (hover:hover) and (prefers-reduced-motion:no-preference)");
  const header = document.querySelector<HTMLElement>(".site-header")!;
  let pending = false;
  function measure() {
    pending = false;
    const middle = (innerHeight + header.offsetHeight) / 2;
    const distances = studies.map(study=>{
      const box = study.getBoundingClientRect();
      return Math.abs(box.top + box.height/2 - middle);
    });
    const nearest = distances.indexOf(Math.min(...distances));
    studies.forEach((study,i)=>study.toggleAttribute("data-dim",desktop.matches && i!==nearest));
  }
  function queue() {
    if(!pending){ pending=true; requestAnimationFrame(measure); }
  }
  function configure(){
    if(desktop.matches) window.addEventListener("scroll",queue,{passive:true});
    else window.removeEventListener("scroll",queue);
    queue();
  }
  desktop.addEventListener("change",configure);
  window.addEventListener("resize",queue);
  new ResizeObserver(queue).observe(document.querySelector("#benchmarks")!);
  configure();
}
