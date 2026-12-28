import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The app reads the JSON bundles the Python pipeline writes to datasets/app/.
// Serving that folder as Vite's public directory means the data is never copied
// by hand: `npm run dev` serves it, and `npm run build` copies it into dist/.
export default defineConfig({
  plugins: [react()],
  publicDir: "../datasets/app",
});
