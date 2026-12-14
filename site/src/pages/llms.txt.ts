import { index } from "../lib/manual";
export function GET(){return new Response(index+"\n")}
