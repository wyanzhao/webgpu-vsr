import * as esbuild from 'esbuild';
import { cpSync, mkdirSync, readFileSync, rmSync, existsSync, writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const isWatch = process.argv.includes('--watch');
const withHarness = process.argv.includes('--harness');
// --safari stages the Safari Web Extension resources (dist-safari/, referenced by the Xcode
// project in ../safari); the Chrome build (dist/) is unchanged by it.
const isSafari = process.argv.includes('--safari');
const distDir = resolve(__dirname, isSafari ? 'dist-safari' : 'dist');
const harnessDir = resolve(__dirname, 'dist-harness');

/** Safari 26 is the first release with WebGPU enabled by default. */
const SAFARI_MIN_VERSION = '26.0';

rmSync(distDir, { recursive: true, force: true });
mkdirSync(distDir, { recursive: true });

const buildOptions = {
  bundle: true,
  minify: !isWatch,
  sourcemap: isWatch ? 'inline' : false,
  logLevel: 'info',
  loader: { '.wgsl': 'text', '.json': 'json' },
  target: isSafari ? ['safari26', 'es2022'] : ['chrome135', 'es2022'],
};

const entries = [
  // Safari loads the background as a classic service worker (no "type": "module" in its manifest).
  { ...buildOptions, entryPoints: [resolve(__dirname, 'src/background/index.ts')], outfile: resolve(distDir, 'background.js'), format: isSafari ? 'iife' : 'esm' },
  { ...buildOptions, entryPoints: [resolve(__dirname, 'src/content/index.ts')], outfile: resolve(distDir, 'content.js'), format: 'iife' },
  { ...buildOptions, entryPoints: [resolve(__dirname, 'src/popup/popup.ts')], outfile: resolve(distDir, 'popup.js'), format: 'iife' },
];

if (!isSafari) {
  // Chrome injects only the loader statically; it has the service worker inject content.js on demand.
  entries.push({ ...buildOptions, entryPoints: [resolve(__dirname, 'src/content/loader.ts')], outfile: resolve(distDir, 'loader.js'), format: 'iife' });
  entries.push({ ...buildOptions, entryPoints: [resolve(__dirname, 'src/background/relay.ts')], outfile: resolve(distDir, 'relay.js'), format: 'iife' });
  cpSync(resolve(__dirname, 'src/background/relay.html'), resolve(distDir, 'relay.html'));
}

// GPU test harness page (served to Playwright over http://localhost); not part of the extension.
const harnessEntry = resolve(__dirname, 'tests/harness/harness.ts');
if (withHarness && existsSync(harnessEntry)) {
  rmSync(harnessDir, { recursive: true, force: true });
  mkdirSync(harnessDir, { recursive: true });
  entries.push({ ...buildOptions, minify: false, entryPoints: [harnessEntry], outfile: resolve(harnessDir, 'harness.js'), format: 'iife' });
}

for (const entry of entries) {
  if (isWatch) {
    const ctx = await esbuild.context(entry);
    await ctx.watch();
  } else {
    await esbuild.build(entry);
  }
}

/** The Chrome manifest adapted for Safari: no keys Safari ignores, a classic service worker. */
function safariManifest(chromeManifest) {
  const manifest = structuredClone(chromeManifest);
  delete manifest.minimum_chrome_version;
  manifest.permissions = manifest.permissions.filter((key) => key !== 'nativeMessaging' && key !== 'scripting');
  delete manifest.host_permissions;
  // Without host_permissions, reading a tab's URL needs the tabs permission.
  manifest.permissions.push('tabs');
  // Safari's extension URLs are random already.
  delete manifest.web_accessible_resources[0].use_dynamic_url;
  manifest.web_accessible_resources[0].resources = manifest.web_accessible_resources[0].resources.filter((x) => x !== 'relay.html');
  // Safari does not support match_about_blank; false is the default anyway.
  for (const script of manifest.content_scripts) {
    delete script.match_about_blank;
    // The Xcode project lists each resource; Safari keeps injecting the full script statically.
    script.js = ['content.js'];
  }
  manifest.background = { service_worker: manifest.background.service_worker };
  manifest.browser_specific_settings = { safari: { strict_min_version: SAFARI_MIN_VERSION } };
  return manifest;
}

if (isSafari) {
  const manifest = JSON.parse(readFileSync(resolve(__dirname, 'manifest.json'), 'utf8'));
  writeFileSync(resolve(distDir, 'manifest.json'), `${JSON.stringify(safariManifest(manifest), null, 2)}\n`);
} else {
  cpSync(resolve(__dirname, 'manifest.json'), resolve(distDir, 'manifest.json'));
}
cpSync(resolve(__dirname, 'src/popup/popup.html'), resolve(distDir, 'popup.html'));
cpSync(resolve(__dirname, 'src/popup/popup.css'), resolve(distDir, 'popup.css'));
for (const dir of ['icons', 'sites', 'weights']) {
  const src = resolve(__dirname, 'public', dir);
  mkdirSync(resolve(distDir, dir), { recursive: true });
  if (existsSync(src)) cpSync(src, resolve(distDir, dir), { recursive: true });
}

console.log(`Build completed successfully. Assets staged to ${isSafari ? 'dist-safari' : 'dist'}/`);
