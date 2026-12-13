import { defineConfig } from "astro/config";

export default defineConfig({
  output: "static",
  server: { port: 4331 },
  devToolbar: { enabled: false },
});
