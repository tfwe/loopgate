// Capture launch demo assets for loopgate:
//   - artifacts/charts/latency_ladder.png (2x PNG from SVG)
//   - artifacts/charts/noise_collapse.png (2x PNG from SVG)
//   - artifacts/demo/loopgate_demo.mp4 (1280x720, 30fps, H.264 yuv420p, +faststart)
//   - artifacts/demo/loopgate_demo.gif (960px wide, 15fps, looping palette GIF)
//   - artifacts/demo/loopgate_poster.png (1280x720 settled hero frame)
//
// Zero external npm installs required; resolves tools via env vars or standard locations:
//   PLAYWRIGHT_PATH, CHROMIUM_PATH, FFMPEG_PATH

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');

const CHARTS_DIR = path.join(REPO_ROOT, 'artifacts', 'charts');
const DEMO_DIR = path.join(REPO_ROOT, 'artifacts', 'demo');

const MIME_TYPES = Object.freeze({
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.wgsl': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml; charset=utf-8',
  '.png': 'image/png',
});

const VIEW_W = 1280;
const VIEW_H = 720;
const FPS = 30;
const TOTAL_FRAMES = 450; // 15.0s exact
const MAX_MP4_BYTES = 10 * 1024 * 1024;
const MAX_GIF_BYTES = 8 * 1024 * 1024;

// Capture-only layout compaction so topbar, all 3 rail panels (including tau(z)
// margin meter and mismatch banner), full SVG circuit graph, and bottom node
// inspector all fit simultaneously inside 1280x720 with zero scrollbars.
const COMPACT_CAPTURE_CSS = `
  html, body {
    overflow: hidden !important;
    font-size: 12px !important;
  }
  .topbar {
    padding: 7px 16px !important;
    gap: 8px 16px !important;
  }
  .brand-text h1 { font-size: 14.5px !important; }
  .brand-text p { font-size: 10.5px !important; }
  .tel-item { padding-left: 10px !important; }
  .tel-label { font-size: 9px !important; }
  .tel-value { font-size: 11px !important; }
  .badge { padding: 0 6px !important; font-size: 10px !important; }

  .tour-bar {
    padding: 4px 16px !important;
    gap: 8px !important;
  }
  .tour-kicker { font-size: 9px !important; padding: 1px 6px !important; }
  .tour-step { font-size: 10px !important; padding: 2px 7px !important; }
  .btn-share { font-size: 10px !important; padding: 2px 7px !important; }
  .tour-dismiss { font-size: 14px !important; padding: 1px 4px !important; }
  .isa-list { max-height: 78px !important; overflow: hidden !important; }

  .workspace {
    grid-template-columns: 332px minmax(0, 1fr) !important;
    gap: 10px !important;
    padding: 6px 14px 8px !important;
    height: calc(720px - 78px) !important;
    max-width: 1280px !important;
    align-items: stretch !important;
  }
  .control-rail {
    gap: 7px !important;
    min-height: 0 !important;
  }
  .panel {
    padding: 8px 10px !important;
    border-radius: 8px !important;
  }
  .panel-header {
    margin-bottom: 5px !important;
  }
  .panel-header h2 { font-size: 10.5px !important; }
  .panel-meta { font-size: 9.5px !important; }

  .segmented {
    margin-bottom: 6px !important;
    padding: 2px !important;
  }
  .seg-btn {
    padding: 3px 3px !important;
    font-size: 9.8px !important;
  }
  .custom-editor-box {
    padding: 5px 6px !important;
    gap: 4px !important;
    margin-bottom: 5px !important;
  }
  .custom-dsl-input {
    min-height: 78px !important;
    height: 82px !important;
    padding: 4px 6px !important;
    font-size: 9.2px !important;
    line-height: 1.32 !important;
  }
  .compile-status { font-size: 8.8px !important; }
  .fib-tape {
    padding: 4px 10px !important;
    gap: 4px !important;
  }
  .fib-pill {
    min-width: 36px !important;
    padding: 2px 4px !important;
  }
  .fib-pill .fib-idx { font-size: 7.5px !important; }
  .fib-pill .fib-val { font-size: 10px !important; }
  .preset-row, .chip-row {
    gap: 4px !important;
    margin-bottom: 6px !important;
  }
  .chip {
    padding: 2px 7px !important;
    font-size: 9.5px !important;
  }
  .inputs-grid {
    gap: 5px !important;
    margin-bottom: 6px !important;
  }
  .input-group {
    padding: 4px 6px !important;
  }
  .input-group-label { min-width: 62px !important; }
  .input-group-label strong { font-size: 10px !important; }
  .input-group-label span { font-size: 9.5px !important; }
  .bit-btn {
    min-width: 30px !important;
    padding: 2px 4px !important;
  }
  .bit-btn .bit-name { font-size: 8px !important; }
  .bit-btn .bit-val { font-size: 11px !important; }

  .output-bus {
    padding: 5px 6px !important;
    gap: 4px !important;
  }
  .output-bus-head { font-size: 9.5px !important; }
  .out-pill {
    padding: 2px 4px !important;
    flex: 1 0 40px !important;
  }
  .out-pill .out-name { font-size: 8px !important; }
  .out-pill .out-bit { font-size: 11px !important; }

  .scrubber-row {
    margin-bottom: 5px !important;
    gap: 8px !important;
  }
  .scrubber-val { font-size: 10.5px !important; }
  .playback-buttons {
    margin-bottom: 5px !important;
    gap: 4px !important;
  }
  .btn {
    padding: 3.5px 6px !important;
    font-size: 10.5px !important;
  }
  .mini-stats {
    padding-top: 5px !important;
    gap: 6px !important;
  }
  .mini-stat { font-size: 10px !important; }

  .slider-label {
    font-size: 10.5px !important;
    margin-bottom: 2px !important;
  }
  .toggle-row {
    padding: 4px 7px !important;
    margin-bottom: 6px !important;
    gap: 7px !important;
  }
  .toggle-copy strong { font-size: 10.5px !important; }
  .toggle-copy small { font-size: 9px !important; line-height: 1.25 !important; }
  .margin-card { margin-bottom: 6px !important; }
  .margin-head { font-size: 10px !important; margin-bottom: 3px !important; }
  .margin-track { height: 8px !important; }
  .margin-axis { font-size: 8.5px !important; margin-top: 2px !important; }
  .mismatch-banner {
    padding: 5px 8px !important;
    font-size: 10.2px !important;
    line-height: 1.3 !important;
  }

  .canvas-stage {
    min-height: 0 !important;
    height: 100% !important;
  }
  .stage-header {
    padding: 9px 14px 7px !important;
  }
  .stage-title h2 { font-size: 13.5px !important; }
  .stage-title p { font-size: 10.5px !important; }
  .fallback-note { font-size: 9.5px !important; max-width: 280px !important; }
  .legend-row {
    padding: 5px 14px !important;
    gap: 5px 12px !important;
    font-size: 10px !important;
  }
  .canvas-shell {
    flex: 1 1 auto !important;
    min-height: 0 !important;
    padding: 8px 10px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
  }
  #circuit-svg {
    max-height: 495px !important;
    height: 100% !important;
    width: auto !important;
    max-width: 100% !important;
  }
  .inspector {
    min-height: 50px !important;
    padding: 7px 14px !important;
  }
  .insp-cell { font-size: 10.5px !important; }
  .insp-label { font-size: 8.5px !important; }
`;

function resolvePlaywright() {
  const require = createRequire(import.meta.url);
  if (process.env.PLAYWRIGHT_PATH) {
    return require(process.env.PLAYWRIGHT_PATH);
  }
  try {
    return require('playwright-core');
  } catch {
    // Check sibling project directories without hardcoding any user-specific path.
    const parentDir = path.resolve(REPO_ROOT, '..');
    if (fs.existsSync(parentDir)) {
      for (const entry of fs.readdirSync(parentDir, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const pkg = path.join(parentDir, entry.name, 'node_modules', 'playwright-core', 'package.json');
        if (fs.existsSync(pkg)) {
          return require(path.join(parentDir, entry.name, 'node_modules', 'playwright-core'));
        }
      }
    }
    throw new Error(
      'Could not locate playwright-core. Set PLAYWRIGHT_PATH to the playwright-core package directory.'
    );
  }
}

function resolveChromium() {
  if (process.env.CHROMIUM_PATH) {
    return process.env.CHROMIUM_PATH;
  }
  const candidates = [
    '/snap/bin/chromium',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/usr/bin/google-chrome',
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return undefined;
}

function resolveFfmpeg() {
  if (process.env.FFMPEG_PATH) {
    return process.env.FFMPEG_PATH;
  }
  const candidates = [
    '/home/linuxbrew/.linuxbrew/bin/ffmpeg',
    '/usr/bin/ffmpeg',
    '/usr/local/bin/ffmpeg',
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return 'ffmpeg';
}

function startStaticServer(rootDir) {
  const normalizedRoot = path.resolve(rootDir);
  const server = http.createServer((req, res) => {
    const rawUrl = (req.url || '/').split('?')[0];
    let relPath;
    try {
      relPath = decodeURIComponent(rawUrl);
    } catch {
      res.writeHead(400);
      res.end('Bad Request');
      return;
    }
    const stripped = relPath.replace(/^\/+/, '');
    let filePath = path.resolve(normalizedRoot, stripped || 'index.html');
    if (filePath !== normalizedRoot && !filePath.startsWith(normalizedRoot + path.sep)) {
      res.writeHead(403);
      res.end('Forbidden');
      return;
    }
    if (fs.existsSync(filePath) && fs.statSync(filePath).isDirectory()) {
      filePath = path.join(filePath, 'index.html');
    }
    if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  });

  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

function parseSvgSize(svgText) {
  const wMatch = svgText.match(/\bwidth="(\d+(?:\.\d+)?)"/);
  const hMatch = svgText.match(/\bheight="(\d+(?:\.\d+)?)"/);
  if (!wMatch || !hMatch) {
    throw new Error('SVG missing explicit width/height attributes');
  }
  return {
    width: Math.ceil(Number(wMatch[1])),
    height: Math.ceil(Number(hMatch[1])),
  };
}

async function exportSvgToPng2x(browser, svgPath, pngPath) {
  const svgText = fs.readFileSync(svgPath, 'utf8');
  const { width, height } = parseSvgSize(svgText);
  const context = await browser.newContext({
    viewport: { width, height },
    deviceScaleFactor: 2,
  });
  try {
    const page = await context.newPage();
    const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; width: ${width}px; height: ${height}px; background: #FAF9F6; overflow: hidden; }
  svg { display: block; width: ${width}px; height: ${height}px; }
</style>
</head>
<body>${svgText}</body>
</html>`;
    await page.setContent(html, { waitUntil: 'load' });
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: pngPath, type: 'png', fullPage: false });
    const bytes = fs.statSync(pngPath).size;
    console.log(`Exported ${path.relative(REPO_ROOT, pngPath)} (${width * 2}x${height * 2}, ${(bytes / 1024).toFixed(1)} KB)`);
  } finally {
    await context.close();
  }
}

async function waitPaint(page) {
  await page.evaluate(
    () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))
  );
}

async function setSigma(page, sigma) {
  await page.evaluate((value) => {
    const slider = document.getElementById('noise-sigma');
    slider.value = String(value);
    slider.dispatchEvent(new Event('input', { bubbles: true }));
  }, sigma);
  await waitPaint(page);
}

async function selectGateByIndex(page, idx) {
  // Dispatch click directly because hovering triggers mouseenter -> renderAll()
  // which clears and recreates SVG nodes mid-action in Playwright.
  await page.evaluate((index) => {
    const nodes = document.querySelectorAll('#layer-nodes .gate-node');
    const target = nodes[index];
    if (!target) {
      throw new Error(`Missing gate node at index ${index}`);
    }
    target.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
  }, idx);
  await waitPaint(page);
}

async function captureVisualizerFrames(browser, port, framesDir, posterPath) {
  const context = await browser.newContext({
    viewport: { width: VIEW_W, height: VIEW_H },
    deviceScaleFactor: 1,
  });
  try {
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', (err) => errors.push(err.message));

    await page.goto(`http://127.0.0.1:${port}/web/`, { waitUntil: 'networkidle' });
    await page.waitForSelector('#loading-overlay.hidden', { state: 'attached', timeout: 15000 });
    await page.waitForSelector('#layer-nodes .r110-cell', { state: 'visible', timeout: 15000 });
    await page.addStyleTag({ content: COMPACT_CAPTURE_CSS });
    await page.evaluate(() => document.fonts.ready);
    await waitPaint(page);

    // Verify all key panels fit cleanly inside 1280x720.
    const bounds = await page.evaluate(() => {
      const bottom = (sel) => {
        const el = document.querySelector(sel);
        return el ? Math.round(el.getBoundingClientRect().bottom) : -1;
      };
      return {
        bannerBottom: bottom('#mismatch-banner'),
        inspectorBottom: bottom('#node-inspector'),
        stageBottom: bottom('.canvas-stage'),
        railBottom: bottom('.control-rail'),
      };
    });
    if (bounds.railBottom > VIEW_H || bounds.inspectorBottom > VIEW_H || bounds.stageBottom > VIEW_H) {
      throw new Error(`Layout overflows 1280x720 viewport: ${JSON.stringify(bounds)}`);
    }
    console.log(`Viewport check OK: ${JSON.stringify(bounds)}`);

    // Start on Rule 110 (Classic Seed), generation 0, ready to grow live.
    await page.locator('#btn-step-reset').click();
    await waitPaint(page);

    let posterSaved = false;

    for (let f = 0; f < TOTAL_FRAMES; f += 1) {
      const tickStart = Date.now();

      // 0.0-4.0s (frames 0..119): Rule 110 fractal g0->g28 (28 clicks) on clean 146/146 weights.
      if (f >= 4 && f <= 85 && (f - 4) % 3 === 0) {
        await page.locator('#btn-step-next').click();
        await waitPaint(page);
      }

      // 4.0-8.0s (frames 120..239): Surgical Weight-Space Ablation (XOR->OR, Scratch Explode, Restore 146w).
      if (f === 120) {
        await page.locator('.tour-step[data-tour-step="2"]').click();
        await waitPaint(page);
      } else if (f === 170) {
        await page.locator('#ablation-presets .chip[data-ablate="wipe_scratch_a"]').click();
        await waitPaint(page);
      } else if (f === 212) {
        await page.locator('#btn-isa-restore').click();
        await waitPaint(page);
      }

      // 8.0-11.5s (frames 240..344): 8-bit Fibonacci state machine 0 -> 233 (13 clicks).
      if (f === 240) {
        await page.locator('#circuit-selector .seg-btn[data-circuit="fibonacci_8bit"]').click();
        await page.waitForSelector('#fib-tape:not(.hidden)', { state: 'visible', timeout: 15000 });
        await page.locator('#btn-step-reset').click();
        await waitPaint(page);
      } else if (f >= 248 && f <= 332 && (f - 248) % 7 === 0) {
        await page.locator('#btn-step-next').click();
        await waitPaint(page);
      }

      // 11.5-15.0s (frames 345..449): Live Custom Logic Compiler (2-bit Multiplier -> 3x3=9 + attn arcs).
      if (f === 345) {
        await page.locator('.tour-step[data-tour-step="3"]').click();
        await page.waitForSelector('#custom-editor-box:not(.hidden)', { state: 'visible', timeout: 15000 });
        await waitPaint(page);
      } else if (f === 360) {
        await page.locator('#custom-preset-row .chip', { hasText: '2-bit Mul' }).click();
        await waitPaint(page);
      } else if (f === 378) {
        await page.locator('#btn-compile-dsl').click();
        await waitPaint(page);
      } else if (f === 394) {
        await page.locator('.bit-btn', { hasText: 'a1' }).click();
        await waitPaint(page);
      } else if (f === 408) {
        await page.locator('.bit-btn', { hasText: 'b1' }).click();
        await waitPaint(page);
      } else if (f === 422) {
        const nodeCount = await page.locator('#layer-nodes .gate-node').count();
        await selectGateByIndex(page, Math.max(0, nodeCount - 1));
      }

      const framePath = path.join(framesDir, `frame_${String(f).padStart(4, '0')}.png`);
      await page.screenshot({ path: framePath, type: 'png', fullPage: false });

      if (f === 156 && !posterSaved) {
        fs.copyFileSync(framePath, posterPath);
        posterSaved = true;
      }

      const elapsed = Date.now() - tickStart;
      if (elapsed < 33) {
        await page.waitForTimeout(33 - elapsed);
      }
    }

    if (errors.length > 0) {
      throw new Error(`Page errors during capture: ${errors.join(' | ')}`);
    }
    const posterBytes = fs.statSync(posterPath).size;
    console.log(`Captured ${TOTAL_FRAMES} frames and poster ${path.relative(REPO_ROOT, posterPath)} (${(posterBytes / 1024).toFixed(1)} KB)`);
  } finally {
    await context.close();
  }
}

function encodeMedia(ffmpegPath, framesDir, mp4Path, gifPath) {
  const inputPattern = path.join(framesDir, 'frame_%04d.png');

  execFileSync(
    ffmpegPath,
    [
      '-y',
      '-framerate', String(FPS),
      '-i', inputPattern,
      '-c:v', 'libx264',
      '-pix_fmt', 'yuv420p',
      '-profile:v', 'high',
      '-level', '4.1',
      '-crf', '18',
      '-preset', 'slow',
      '-movflags', '+faststart',
      '-vf', `scale=${VIEW_W}:${VIEW_H}:flags=lanczos`,
      mp4Path,
    ],
    { stdio: 'inherit' }
  );

  const mp4Bytes = fs.statSync(mp4Path).size;
  console.log(`Encoded ${path.relative(REPO_ROOT, mp4Path)} (${(mp4Bytes / (1024 * 1024)).toFixed(2)} MB)`);
  if (mp4Bytes > MAX_MP4_BYTES) {
    throw new Error(`MP4 size ${mp4Bytes} exceeds ${MAX_MP4_BYTES} bytes`);
  }

  execFileSync(
    ffmpegPath,
    [
      '-y',
      '-i', mp4Path,
      '-filter_complex',
      '[0:v] fps=15,scale=960:-1:flags=lanczos,split [a][b];[a] palettegen=max_colors=128:stats_mode=diff [p];[b][p] paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle',
      '-loop', '0',
      gifPath,
    ],
    { stdio: 'inherit' }
  );

  const gifBytes = fs.statSync(gifPath).size;
  console.log(`Encoded ${path.relative(REPO_ROOT, gifPath)} (${(gifBytes / (1024 * 1024)).toFixed(2)} MB)`);
  if (gifBytes > MAX_GIF_BYTES) {
    throw new Error(`GIF size ${gifBytes} exceeds ${MAX_GIF_BYTES} bytes`);
  }
}

async function main() {
  fs.mkdirSync(CHARTS_DIR, { recursive: true });
  fs.mkdirSync(DEMO_DIR, { recursive: true });

  const playwright = resolvePlaywright();
  const executablePath = resolveChromium();
  const ffmpegPath = resolveFfmpeg();
  const framesDir = fs.mkdtempSync(path.join(os.tmpdir(), 'loopgate-demo-'));
  const { server, port } = await startStaticServer(REPO_ROOT);

  let browser;
  try {
    const launchOpts = {
      headless: true,
      args: ['--no-sandbox', '--disable-dev-shm-usage'],
    };
    if (executablePath) {
      launchOpts.executablePath = executablePath;
    }
    browser = await playwright.chromium.launch(launchOpts);

    await exportSvgToPng2x(
      browser,
      path.join(CHARTS_DIR, 'latency_ladder.svg'),
      path.join(CHARTS_DIR, 'latency_ladder.png')
    );
    await exportSvgToPng2x(
      browser,
      path.join(CHARTS_DIR, 'noise_collapse.svg'),
      path.join(CHARTS_DIR, 'noise_collapse.png')
    );
    const batchSvg = path.join(CHARTS_DIR, 'batch_throughput.svg');
    if (fs.existsSync(batchSvg)) {
      await exportSvgToPng2x(browser, batchSvg, path.join(CHARTS_DIR, 'batch_throughput.png'));
    }
    const sgdSvg = path.join(CHARTS_DIR, 'sgd_vs_analytic.svg');
    if (fs.existsSync(sgdSvg)) {
      await exportSvgToPng2x(browser, sgdSvg, path.join(CHARTS_DIR, 'sgd_vs_analytic.png'));
    }

    const posterPath = path.join(DEMO_DIR, 'loopgate_poster.png');
    const mp4Path = path.join(DEMO_DIR, 'loopgate_demo.mp4');
    const gifPath = path.join(DEMO_DIR, 'loopgate_demo.gif');

    await captureVisualizerFrames(browser, port, framesDir, posterPath);
    encodeMedia(ffmpegPath, framesDir, mp4Path, gifPath);
  } finally {
    if (browser) await browser.close();
    await new Promise((resolve) => server.close(resolve));
    fs.rmSync(framesDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
