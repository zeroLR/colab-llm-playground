import { build } from "esbuild";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const distDir = resolve(__dirname, "dist");
mkdirSync(distDir, { recursive: true });

const result = await build({
  entryPoints: [resolve(__dirname, "src/app.ts")],
  bundle: true,
  minify: true,
  format: "esm",
  target: "es2022",
  write: false,
});

const jsCode = result.outputFiles[0].text;
const cssCode = readFileSync(resolve(__dirname, "src/styles.css"), "utf8");

const html = `<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Colab GPU Monitor</title>
  <style>${cssCode}</style>
</head>
<body>
  <div id="root"></div>
  <script type="module">${jsCode}</script>
</body>
</html>
`;

writeFileSync(resolve(distDir, "app.html"), html, "utf8");
console.log(`Built dist/app.html (${(Buffer.byteLength(html) / 1024).toFixed(1)} KB)`);
