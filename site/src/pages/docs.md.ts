import { manual } from "../lib/manual";
export function GET(){return new Response(manual,{headers:{"Content-Type":"text/markdown; charset=utf-8"}})}
