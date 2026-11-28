// Squeeze a set of screenshots: the smallest exactly-decoding PNG for each.
//
// The instance set is drawn UI, so most images hold few colours. Those go out as a palette (colour type 3,
// one byte a pixel) after their own colours are checked to all be opaque; anything else goes out as RGBA
// with the per-row filter whose signed sum is smallest, which beats unfiltered storage several times over.
// Where an external optimiser (oxipng) is on PATH it then re-compresses the file losslessly and we keep
// whichever of the two is shorter. The scorer only reads the files, so the optimiser is a bonus, never a need.
//
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { execFileSync } from 'node:child_process';
import { mkdirSync, readdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { isatty } from 'node:tty';
import zlib from 'node:zlib';

import { decodePng, filterImage, pngOf } from './program/scorer/checker/png.mjs';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** CRC-32 and Adler-32 tables, built once. */
const CRC = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC[n] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(buf) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < buf.length; i++) {
    a = (a + buf[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/** A PNG chunk: length, type, body, and the CRC over type and body. */
function chunk(type, body) {
  const head = Buffer.alloc(8);
  head.writeUInt32BE(body.length, 0);
  head.write(type, 4, 'ascii');
  const tail = Buffer.alloc(4);
  const seed = Buffer.concat([Buffer.from(type, 'ascii'), body]);
  tail.writeUInt32BE(crc32(seed), 0);
  return Buffer.concat([head, body, tail]);
}

/** Bytes into a zlib stream, stored blocks only: no compressor needed to be exact. */
function stored(raw) {
  const out = [Buffer.from([0x78, 0x01])];
  const step = 65535;
  for (let at = 0; at < raw.length; at += step) {
    const block = raw.subarray(at, at + step);
    const final = at + step >= raw.length ? 1 : 0;
    const head = Buffer.alloc(5);
    head[0] = final;
    head.writeUInt16LE(block.length, 1);
    head.writeUInt16LE(~block.length & 0xffff, 3);
    out.push(head, block);
  }
  const sum = Buffer.alloc(4);
  sum.writeUInt32BE(adler32(raw), 0);
  out.push(sum);
  return Buffer.concat(out);
}

function ihdr(width, height, depth, colourType) {
  const body = Buffer.alloc(13);
  body.writeUInt32BE(width, 0);
  body.writeUInt32BE(height, 4);
  body[8] = depth;
  body[9] = colourType;
  return body;
}

/** A PNG from a header, optional palette chunks, and one zlib stream. */
function finish(header, palette, trns, idat) {
  const parts = [Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header)];
  if (palette) parts.push(chunk('PLTE', palette));
  if (trns) parts.push(chunk('tRNS', trns));
  parts.push(chunk('IDAT', idat), chunk('IEND', Buffer.alloc(0)));
  return Buffer.concat(parts);
}

/** zlib deflate at maximum when it wins, else stored blocks: exact either way. */
function prepack(raw) {
  const kept = stored(raw);
  try {
    const z = zlib.deflateSync(Buffer.from(raw), { level: 9, memLevel: 9, strategy: zlib.constants.Z_FILTERED });
    return z.length < kept.length ? z : kept;
  } catch {
    return kept;
  }
}

/** Distinct colours of an image, in first-seen order. */
function coloursOf(rgba) {
  const seen = new Map();
  for (let i = 0; i < rgba.length; i += 4) {
    const key = ((rgba[i] << 24) | (rgba[i + 1] << 16) | (rgba[i + 2] << 8) | rgba[i + 3]) >>> 0;
    if (!seen.has(key)) seen.set(key, seen.size);
  }
  return seen;
}

/** Palette route: only when every colour is opaque and there are 256 of them at most. */
function asPalette(rgba, width, height) {
  const seen = coloursOf(rgba);
  if (seen.size > 256) return null;
  for (const key of seen.keys()) if ((key & 0xff) !== 255) return null;
  const indices = new Uint8Array(width * height);
  for (let p = 0, i = 0; i < rgba.length; i += 4, p++) {
    const key = ((rgba[i] << 24) | (rgba[i + 1] << 16) | (rgba[i + 2] << 8) | rgba[i + 3]) >>> 0;
    indices[p] = seen.get(key);
  }
  const palette = Buffer.alloc(seen.size * 3);
  for (const [key, at] of seen) {
    palette[at * 3] = key >>> 24;
    palette[at * 3 + 1] = (key >>> 16) & 0xff;
    palette[at * 3 + 2] = (key >>> 8) & 0xff;
  }
  // two ways to lay the indices down; both are exact, so keep whichever compresses shorter
  const bySum = finish(ihdr(width, height, 8, 3), palette, null, prepack(filterImage(indices, width, height, 1, 'minsum')));
  const byNone = finish(ihdr(width, height, 8, 3), palette, null, prepack(filterImage(indices, width, height, 1, 0)));
  return bySum.length <= byNone.length ? bySum : byNone;
}

/** RGBA route: the filter with the smallest signed sum on every row. */
function asRgba(rgba, width, height) {
  const raw = filterImage(rgba, width, height, 4, 'minsum');
  return finish(ihdr(width, height, 8, 6), null, null, prepack(raw));
}

/** Write a candidate beside the target and return its path. */
function writeVariant(target, name, bytes) {
  const path = join(OUT, name);
  writeFileSync(path, bytes);
  return path;
}

/** Optimise one candidate in place and return its path. */
function optimiseVariants(path) {
  optimise(path);
  return path;
}

/** Keep the shorter candidate as image.png and drop the others. */
function pickSmallest(target, paths) {
  const live = paths.filter(Boolean);
  if (!live.length) return;
  let best = live[0];
  for (const p of live) if (statSync(p).size < statSync(best).size) best = p;
  if (best !== target) {
    renameSync(best, target);
    for (const p of live) if (p !== best && p !== target) {
      try {
        unlinkSync(p);
      } catch {
        /* already gone */
      }
    }
  }
}

/** Run oxipng over a file when it is installed; keep the shorter of the two. */
function optimise(path) {
  const before = statSync(path).size;
  const copy = `${path}.oxi`;
  try {
    writeFileSync(copy, readFileSync(path));
    // every filter is tried, not only the one we guessed: oxipng knows the per-row cost better
    execFileSync('oxipng', ['-o', '4', '--filters', '0-9', '--strip', 'all', '-q', copy], {
      stdio: 'ignore',
      timeout: 90_000,
    });
    if (statSync(copy).size < before) renameSync(copy, path);
    else unlinkSync(copy);
  } catch {
    try {
      unlinkSync(copy);
    } catch {
      /* nothing to clean */
    }
  }
}

function main() {
  mkdirSync(OUT, { recursive: true });
  const ids = readdirSync(IN).sort();
  for (const id of ids) {
    const source = readFileSync(join(IN, id, 'image.png'));
    const image = decodePng(source);
    if (!image || image.error) throw new Error(`${id}: ${image && image.error}`);
    const { width, height } = image;
    const rgba = image.rgba ?? image.samples;

    mkdirSync(join(OUT, id), { recursive: true });
    const target = join(OUT, id, 'image.png');
    const palette = asPalette(rgba, width, height);
    const rgbaFile = writeVariant(target, `${id}.rgba.png`, asRgba(rgba, width, height));
    const paletteFile = palette ? writeVariant(target, `${id}.pal.png`, palette) : null;
    [rgbaFile, paletteFile].filter(Boolean).forEach(optimiseVariants);
    pickSmallest(target, [rgbaFile, paletteFile]);
    if (isatty(process.stdout.fd)) process.stdout.write(`\r${id} ${statSync(target).size}b   `);
  }
  if (isatty(process.stdout.fd)) process.stdout.write('\n');
}

main();
