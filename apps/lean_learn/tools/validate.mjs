/**
 * Course validator. Dev-only, zero dependencies.
 *
 *     node tools/validate.mjs            # all units
 *     node tools/validate.mjs u4         # one unit
 *
 * Loads course/course.js and every course/u*.js in a sandbox exactly as the
 * browser would, then checks each unit against the schema in README.md. It
 * cannot tell whether the Lean is *true* - that is what tools/build-check.mjs
 * and a real Lean + Mathlib install are for - but it catches every structural
 * mistake that would break a lesson on a phone: a blank with no tile, an answer
 * index out of range, a code line too wide for a 360px screen, and so on.
 *
 * Exit code 1 on any error. Warnings are printed but do not fail.
 */

import { readFileSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const COURSE = join(ROOT, 'course');

// Widest code line that fits a 360px phone at the app's code size without
// scrolling. Code blocks do scroll sideways, but a proof you have to pan
// across is a proof you cannot read.
const MAX_CODE = 40;
const MAX_TITLE = 28;
const MAX_LESSON_TITLE = 26;

export function loadCourse(only) {
  const sandbox = { window: {}, console };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  const run = (file) => vm.runInContext(readFileSync(file, 'utf8'), sandbox, { filename: file });
  run(join(COURSE, 'course.js'));
  const files = readdirSync(COURSE)
    .filter((f) => /^u\d+\.js$/.test(f))
    // With a unit named, load just that file, so a half-written neighbour
    // (another author mid-edit) cannot break this unit's check.
    .filter((f) => !only || f === `${only}.js`)
    .sort((a, b) => parseInt(a.slice(1)) - parseInt(b.slice(1)));
  for (const f of files) run(join(COURSE, f));
  const units = [...sandbox.LeanCourse.units].sort((a, b) => a.order - b.order);
  return { units, files };
}

const BLANK = /___/g;

function codeLines(s) {
  return String(s ?? '').split('\n');
}

export function validate(units, only) {
  const errors = [];
  const warnings = [];
  const ids = new Set();

  const err = (where, msg) => errors.push(`${where}: ${msg}`);
  const warn = (where, msg) => warnings.push(`${where}: ${msg}`);

  const isStr = (x) => typeof x === 'string' && x.trim().length > 0;

  const checkMarkup = (where, field, s) => {
    if (s == null) return;
    if (typeof s !== 'string') return err(where, `${field} must be a string`);
    // Inline code is `...`; an odd number of backticks leaves one unclosed and
    // the rest of the sentence renders as code.
    const ticks = (s.match(/`/g) || []).length;
    if (ticks % 2) err(where, `${field} has an unbalanced backtick: ${JSON.stringify(s)}`);
    const stars = (s.match(/\*\*/g) || []).length;
    if (stars % 2) err(where, `${field} has an unbalanced ** : ${JSON.stringify(s)}`);
    if (/<[a-z/]/i.test(s)) err(where, `${field} contains raw HTML; use \`code\` or **bold** markup`);
  };

  const checkCode = (where, field, s) => {
    if (s == null) return;
    if (typeof s !== 'string') return err(where, `${field} must be a string`);
    if (/\t/.test(s)) err(where, `${field} contains a tab; indent with spaces`);
    codeLines(s).forEach((line, i) => {
      if ([...line].length > MAX_CODE)
        err(where, `${field} line ${i + 1} is ${[...line].length} chars (max ${MAX_CODE}): ${line}`);
    });
  };

  const checkLean = (where, item, required) => {
    if (item.lean == null) {
      if (required) err(where, `missing \`lean\` snippet (required for ${item.type})`);
      else if (item.type !== 'match' && item.type !== 'learn' && !item.noLean)
        warn(where, `no \`lean\` snippet; add one, or set noLean: "reason"`);
      return;
    }
    if (typeof item.lean !== 'string') return err(where, '`lean` must be a string');
    if (/\bsorry\b/.test(item.lean)) err(where, '`lean` snippet contains sorry');
    if (/^\s*import\b/m.test(item.lean)) err(where, '`lean` snippet must not import (Mathlib is added for you)');
    if (/\badmit\b/.test(item.lean)) err(where, '`lean` snippet contains admit');
    if (/^\s*(begin|end)\s*$/m.test(item.lean) && !/^\s*end\s+\S/m.test(item.lean))
      err(where, '`lean` snippet looks like Lean 3 (begin ... end)');
  };

  for (const u of units) {
    if (only && u.id !== only) continue;
    const uw = `${u.id ?? '?'}`;
    if (!/^u\d+$/.test(u.id ?? '')) err(uw, 'unit id must look like u1, u2, ...');
    if (typeof u.order !== 'number') err(uw, 'unit needs a numeric `order`');
    if (!isStr(u.title)) err(uw, 'unit needs a title');
    else if (u.title.length > MAX_TITLE) err(uw, `unit title longer than ${MAX_TITLE} chars`);
    if (!isStr(u.blurb)) err(uw, 'unit needs a blurb');
    else if (u.blurb.length > 90) warn(uw, 'blurb longer than 90 chars');

    if (!Array.isArray(u.guide) || u.guide.length < 2) err(uw, 'guide needs at least 2 sections');
    for (const [i, g] of (u.guide || []).entries()) {
      const gw = `${uw} guide[${i}]`;
      if (!isStr(g.title)) err(gw, 'guide section needs a title');
      if (!isStr(g.text)) err(gw, 'guide section needs text');
      checkMarkup(gw, 'text', g.text);
      checkCode(gw, 'code', g.code);
    }

    if (!Array.isArray(u.cheats) || !u.cheats.length) err(uw, 'cheats must list the tactics/commands this unit introduces');
    for (const [i, c] of (u.cheats || []).entries()) {
      const cw = `${uw} cheats[${i}]`;
      if (!isStr(c.name)) err(cw, 'cheat needs a name');
      if (!isStr(c.use)) err(cw, 'cheat needs a `use` line');
      if (!isStr(c.text)) err(cw, 'cheat needs text');
      checkMarkup(cw, 'text', c.text);
      checkCode(cw, 'use', c.use);
    }

    if (!Array.isArray(u.lessons) || u.lessons.length < 1) err(uw, 'unit needs lessons');
    for (const [li, l] of (u.lessons || []).entries()) {
      const lw = `${l.id ?? `${uw} lesson[${li}]`}`;
      if (l.id !== `${u.id}l${li + 1}`) err(lw, `lesson id should be ${u.id}l${li + 1}`);
      if (!isStr(l.title)) err(lw, 'lesson needs a title');
      else if (l.title.length > MAX_LESSON_TITLE) err(lw, `lesson title longer than ${MAX_LESSON_TITLE} chars`);
      const items = l.items || [];
      const graded = items.filter((x) => x.type !== 'learn');
      if (graded.length < 8) err(lw, `only ${graded.length} graded items (need at least 8)`);
      if (items.length > 16) warn(lw, `${items.length} items is long for one sitting on a phone`);
      const kinds = new Set(graded.map((x) => x.type));
      if (kinds.size < 3) err(lw, `graded items use only ${kinds.size} exercise type(s); mix at least 3`);
      if (!items.length || items[0].type !== 'learn') warn(lw, 'lessons usually open with a learn card');

      for (const [ii, it] of items.entries()) {
        const w = `${it.id ?? `${lw}[${ii}]`}`;
        if (!it.id || !it.id.startsWith(`${l.id}-`)) err(w, `item id should start with ${l.id}-`);
        if (ids.has(it.id)) err(w, 'duplicate item id');
        ids.add(it.id);

        checkCode(w, 'code', it.code);
        checkCode(w, 'goal', it.goal);
        if (it.goal != null && !/⊢|No goals/.test(it.goal)) err(w, 'goal must contain ⊢ (or read "No goals")');
        checkMarkup(w, 'prompt', it.prompt);
        checkMarkup(w, 'explain', it.explain);
        checkMarkup(w, 'text', it.text);

        if (it.type !== 'learn') {
          if (!isStr(it.prompt)) err(w, 'graded item needs a prompt');
          else if (it.prompt.length > 200) warn(w, `prompt is ${it.prompt.length} chars; keep it under 200 for a phone`);
          if (it.type !== 'match' && !isStr(it.explain)) err(w, 'graded item needs an explain');
          if (isStr(it.explain) && it.explain.length > 320) warn(w, `explain is ${it.explain.length} chars; keep it under 320`);
        }

        switch (it.type) {
          case 'learn': {
            if (!isStr(it.title)) err(w, 'learn card needs a title');
            if (!isStr(it.text)) err(w, 'learn card needs text');
            if (it.lean != null) checkLean(w, it, false);
            break;
          }
          case 'choice': {
            const o = it.options;
            if (!Array.isArray(o) || o.length < 2 || o.length > 4) err(w, 'choice needs 2-4 options');
            else {
              o.forEach((x, k) => {
                if (!isStr(x)) err(w, `option ${k} is empty`);
                checkMarkup(w, `option ${k}`, x);
                if (typeof x === 'string' && x.replace(/`/g, '').length > 48) warn(w, `option ${k} is long for a phone`);
              });
              if (new Set(o).size !== o.length) err(w, 'duplicate options');
              if (!Number.isInteger(it.answer) || it.answer < 0 || it.answer >= o.length) err(w, 'answer index out of range');
            }
            checkLean(w, it, false);
            break;
          }
          case 'blank': {
            const n = (String(it.code ?? '').match(BLANK) || []).length;
            if (!n) err(w, 'blank needs ___ in its code');
            if (!Array.isArray(it.answer) || it.answer.length !== n) err(w, `answer must list ${n} tile(s), one per ___`);
            if (!Array.isArray(it.bank)) err(w, 'blank needs a bank of tiles');
            else {
              const pool = [...it.bank];
              for (const a of [it.answer || [], ...(it.accept || [])]) {
                const p = [...pool];
                for (const t of a) {
                  const k = p.indexOf(t);
                  if (k < 0) err(w, `tile ${JSON.stringify(t)} is needed but not in the bank (as many times as it is used)`);
                  else p.splice(k, 1);
                }
              }
              if (it.bank.length < n + 2) err(w, 'bank needs at least two distractor tiles');
              if (it.bank.length > 8) warn(w, 'more than 8 tiles crowds a phone screen');
              it.bank.forEach((t) => {
                if (!isStr(t)) err(w, 'empty tile');
                else if ([...t].length > 22) warn(w, `tile ${JSON.stringify(t)} is long`);
              });
            }
            for (const a of it.accept || []) if (!Array.isArray(a) || a.length !== n) err(w, 'each accept entry must list one tile per ___');
            checkLean(w, it, true);
            break;
          }
          case 'order': {
            const lines = it.lines;
            if (!Array.isArray(lines) || lines.length < 2 || lines.length > 7) err(w, 'order needs 2-7 lines');
            else {
              checkCode(w, 'lines', lines.join('\n'));
              const trimmed = lines.map((s) => s.trim());
              if (new Set(trimmed).size !== trimmed.length) err(w, 'two lines are identical once trimmed; the learner cannot tell them apart');
              for (const d of it.distractors || []) if (trimmed.includes(String(d).trim())) err(w, `distractor ${JSON.stringify(d)} equals a real line`);
              for (const a of it.alt || []) {
                const at = a.map((s) => s.trim());
                if (at.length !== trimmed.length || [...at].sort().join('\n') !== [...trimmed].sort().join('\n'))
                  err(w, 'each alt must be a reordering of the same lines');
              }
            }
            if ((it.distractors || []).length > 3) warn(w, 'more than 3 distractors crowds a phone screen');
            checkCode(w, 'given', it.given);
            checkCode(w, 'distractors', (it.distractors || []).join('\n'));
            checkLean(w, it, true);
            break;
          }
          case 'match': {
            const p = it.pairs;
            if (!Array.isArray(p) || p.length < 3 || p.length > 5) err(w, 'match needs 3-5 pairs');
            else {
              if (p.some((x) => !Array.isArray(x) || x.length !== 2 || !isStr(x[0]) || !isStr(x[1]))) err(w, 'each pair must be [left, right]');
              const L = p.map((x) => x[0]);
              const R = p.map((x) => x[1]);
              if (new Set(L).size !== L.length) err(w, 'duplicate left side');
              if (new Set(R).size !== R.length) err(w, 'duplicate right side');
              p.flat().forEach((x, k) => {
                checkMarkup(w, `pair item ${k}`, x);
                if (typeof x === 'string' && x.replace(/`/g, '').length > 26) warn(w, `pair item ${JSON.stringify(x)} is long for half a phone screen`);
              });
            }
            break;
          }
          case 'type': {
            if (!isStr(it.answer)) err(w, 'type needs an answer string');
            else if ([...it.answer].length > 40) warn(w, 'typed answers over 40 chars are painful on a phone keyboard');
            if (it.accept != null && !Array.isArray(it.accept)) err(w, 'accept must be an array of strings');
            checkLean(w, it, false);
            break;
          }
          default:
            err(w, `unknown item type ${JSON.stringify(it.type)}`);
        }
      }
    }
  }
  return { errors, warnings };
}

/* The December calendar (course/december.js): one door per day, 1 to 31, each
   with a title, a short text in the course markup and Lean code that fits a
   phone. Its own small schema; see the comment at the top of that file. */
export function loadDecember() {
  const sandbox = { console };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  const file = join(COURSE, 'december.js');
  vm.runInContext(readFileSync(file, 'utf8'), sandbox, { filename: file });
  return sandbox.LeanDecember?.doors;
}
const MAX_DOOR_TEXT = 330;
// A door's code sits in a bottom sheet, a little narrower than a lesson.
const MAX_DOOR_CODE = MAX_CODE - 1;
export function validateDecember(doors) {
  const errors = [];
  const err = (where, msg) => errors.push(`${where}: ${msg}`);
  if (!Array.isArray(doors) || doors.length !== 31) return { errors: [`december: expected 31 doors, found ${doors?.length ?? 'none'}`] };
  doors.forEach((d, i) => {
    const w = `december door ${i + 1}`;
    if (d.n !== i + 1) err(w, `n is ${d.n}; doors must be numbered 1 to 31 in order`);
    for (const f of ['title', 'text', 'code'])
      if (typeof d[f] !== 'string' || !d[f].trim()) err(w, `missing ${f}`);
    if ([...(d.title || '')].length > MAX_TITLE) err(w, `title is longer than ${MAX_TITLE} chars`);
    if ([...(d.text || '')].length > MAX_DOOR_TEXT) err(w, `text is ${[...d.text].length} chars (max ${MAX_DOOR_TEXT})`);
    if (((d.text || '').match(/`/g) || []).length % 2) err(w, 'text has an unbalanced backtick');
    if (((d.text || '').match(/\*\*/g) || []).length % 2) err(w, 'text has an unbalanced **');
    if (/<[a-z/]/i.test(d.text || '')) err(w, 'text contains raw HTML');
    for (const f of ['code', 'lean']) {
      if (d[f] == null) continue;
      if (typeof d[f] !== 'string') {
        err(w, `${f} must be a string`);
        continue;
      }
      if (/\bsorry\b|\badmit\b|^\s*import\b/m.test(d[f])) err(w, `${f} contains sorry, admit or import`);
      if (f === 'code')
        codeLines(d[f]).forEach((line, k) => {
          if ([...line].length > MAX_DOOR_CODE) err(w, `code line ${k + 1} is ${[...line].length} chars (max ${MAX_DOOR_CODE}): ${line}`);
        });
    }
  });
  return { errors };
}

// Run as a script.
if (import.meta.url === `file://${process.argv[1]}`) {
  const only = process.argv[2];
  let units;
  try {
    ({ units } = loadCourse(only));
  } catch (e) {
    console.error(`Could not load the course: ${e.stack || e}`);
    process.exit(1);
  }
  const { errors, warnings } = validate(units, only);
  if (!only) {
    try {
      errors.push(...validateDecember(loadDecember()).errors);
    } catch (e) {
      errors.push(`december: could not load course/december.js: ${e.message}`);
    }
  }
  const scope = units.filter((u) => !only || u.id === only);
  const lessons = scope.reduce((n, u) => n + (u.lessons?.length || 0), 0);
  const items = scope.reduce((n, u) => n + (u.lessons || []).reduce((m, l) => m + (l.items?.length || 0), 0), 0);
  for (const w of warnings) console.log(`warn  ${w}`);
  for (const e of errors) console.log(`ERROR ${e}`);
  console.log(`\n${scope.length} unit(s), ${lessons} lessons, ${items} items: ${errors.length} error(s), ${warnings.length} warning(s)`);
  process.exit(errors.length ? 1 : 0);
}
