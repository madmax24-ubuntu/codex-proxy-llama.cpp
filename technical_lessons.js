"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { createHash, randomBytes } = require("node:crypto");

const hash = value => createHash("sha256").update(value).digest("hex").slice(0, 24);
const day = 86400000;
const rules = {
  patch: [/verification failed|failed to find expected lines|invalid (?:patch|hunk)|patch does not apply/i, /apply.patch|патч|правк.{0,12}файл/i, "Patch context mismatch. Check the current target lines and line endings, adjust the hunk and verify the resulting diff."],
  schema: [/invalid (?:arguments|params)|invalid_type|missing required|unknown field|schema validation|unexpected keyword argument/i, /mcp|схем. аргумент|tool arguments/i, "Tool arguments did not match the schema. Inspect the currently exposed parameters and types before changing the call."],
  dependency: [/ModuleNotFoundError|Cannot find (?:module|package)|ERR_MODULE_NOT_FOUND|ImportError|could not resolve dependency/i, /importerror|modulenotfound|cannot find module|зависимост|dependencies|dependency/i, "Module resolution failed. Compare the active runtime, imports, lockfile and installed dependencies before retrying the original check."],
  syntax: [/SyntaxError|unexpected token|parse error|unterminated string|invalid syntax/i, /синтакс|syntax|parse error/i, "Parsing failed. Inspect the reported location and enclosing block, then rerun the same parser or test after the edit."],
  types: [/error TS\d{4}|type mismatch|incompatible types|TypeError|cannot be assigned to/i, /typeerror|type mismatch|несовместим.{0,12}тип|TS\d{4}/i, "Type mismatch. Compare actual inputs with the declared contract at the failure site, then verify the affected path."],
  assertion: [/AssertionError|assertion failed|expected .{1,100}(?:received|got|actual)|\bassert .*==/i, /assertion|падают тесты|failing tests|регресси/i, "Assertion failed. Reproduce the failing input, compare expected and actual output and rerun the original check without weakening its assertions."],
  build: [/build failed|compilation failed|failed to compile|error (?:CS|E)\d+/i, /сборк|компиляц|build failed|compile error/i, "Build failed. Inspect the first compiler diagnostic. After the fix rerun the original build separately and check its exit status."]
};
const fixes = {
  imports: "A change to import statements preceded a passing check.",
  guard: "A conditional or input guard changed before the check passed.",
  manifest: "A dependency manifest changed before the check passed.",
  source: "After a source edit the same check passed.",
  hunk: "A revised patch on the same target passed a subsequent check.",
  arguments: "The same tool succeeded after its arguments changed."
};
const runners = {
  python: /(?:pytest|python|\.py\b|питон)/iu,
  node: /(?:\b(?:node|npm|pnpm|yarn|javascript|typescript|vitest)\b|\.[cm]?[jt]sx?\b)/iu,
  cargo: /\b(?:rust|cargo)\b/i,
  dotnet: /\b(?:dotnet|nuget)\b|\.cs\b/i,
  go: /\b(?:go test|go build|golang)\b/i
};
const runType = text => Object.keys(runners).find(key => runners[key].test(text)) || "other";
const valid = value => typeof value === "string" && /^[a-f0-9]{24}$/.test(value);

function checkKey(call, command) {
  let a = call.arguments;
  if (typeof a === "string") {
    try { a = JSON.parse(a); } catch { a = null; }
  }
  const wd = String(a?.workdir ?? a?.cwd ?? "").replace(/\\/g,"/").replace(/\/\.$/,"").replace(/^\.$/,"");
  return hash(JSON.stringify([command || [call.namespace,call.name,a], wd, a?.env && Object.entries(a.env).sort(), a?.shell]));
}

const probeOnly = cmd => /(?:^|\s)(?:--(?:help|version|collect-only|list-tests|listTests|dry-run|no-run|list)|-h|-list|--co)(?:\s|=|$)/.test(cmd);
const suiteCommand = cmd => /^(?:(?:npm|pnpm|yarn|bun)(?:\.cmd)?\s+(?:run\s+)?test(?::[\w-]+)*|(?:cargo|go|dotnet|deno)\s+test|(?:python3?|py)\s+-m\s+(?:pytest|unittest)|pytest|node\s+(?:--test|[^\s]*?(?:test|spec)[^\s]*\.[cm]?js)|(?:(?:npx|pnpm exec|yarn)\s+)?(?:jest|vitest|mocha|playwright\s+test))(?=[\s;&|]|$)/i.test(cmd);
const emptySuite = text => /(?:\bno tests (?:ran|found|collected)|\b(?:ran 0 tests|0 tests collected|0 passed)\b|^(?:ℹ |# )?(?:tests|pass)\s+0\s*$|^\s*(?:=+\s*)?\d+ skipped(?: in [\d.]+s)?(?:\s*=+)?\s*$|\[no test files\])/im.test(text) &&
  !/(?:\b[1-9]\d* passed\b|^ok\s+\S|^(?:ℹ |# )?pass\s+[1-9]\d*\s*$)/im.test(text);
function toolStatus(text) {
  if (!text.includes("{")) return "";
  const marker = /^Output:[ \t]*\r?\n/m.exec(text.slice(0,700));
  const raw = (marker ? text.slice(marker.index + marker[0].length) : text).trim();
  if (!raw.startsWith("{") || !raw.endsWith("}")) return "";
  try {
    const data = JSON.parse(raw);
    const state = String(data.status ?? data.state ?? "");
    const code = data.exit_code ?? data.exitCode;
    if (data.isError === true || data.failed === true || data.ok === false || data.success === false || data.passed === false ||
        [data.errors,data.failed,data.failures].some(n => typeof n === "number" && n > 0) ||
        typeof code === "number" && code !== 0 || /^(?:failed|failure|error|cancelled|aborted)$/i.test(state)) return "fail";
    if (/^(?:pending|running|queued|in_progress)$/i.test(state)) return "pending";
    if (code === 0) return "exit";
    if (data.ok === true || data.success === true || data.isError === false || data.passed === true || /^(?:completed|success|passed)$/i.test(state)) return "ok";
  } catch {}
  return "";
}
const passedExit = text => /^(?:Process exited with code|Exit code:)\s*0\s*$/im.test(text.slice(0,700).split(/^Output:.*$/m,1)[0]) || toolStatus(text) === "exit";
const unavailable = text => /command not found|CommandNotFoundException|is not recognized as|не распознан[ао]? как имя|не является внутренней или внешней командой/i.test(text);

function diagnostic(call, text, api) {
  const name = call.name || "";
  const header = text.slice(0,700).split(/^Output:.*$/m,1)[0];
  if (!text.trim() || /Process running with session|user cancel|tool call cancel|interrupted by user/i.test(header)) return "";
  const mcp = name.startsWith("mcp__") || call.namespace?.startsWith("mcp__");
  if (mcp) {
    if (toolStatus(text) !== "fail" && !/^(?:\s*error\b|MCP error|tool call failed|unknown MCP|transport closed)/im.test(text)) return "";
    if (/transport closed|not connected|unknown MCP server/i.test(text)) return "MCP unavailable. Check the connection and attached tools. Use an allowed fallback if needed. Changing arguments cannot restore transport.";
    if (rules.schema[0].test(text)) return rules.schema[2];
  } else if (name === "apply_patch") {
    return rules.patch[0].test(text) && !/^Success\. Updated/im.test(text) ? rules.patch[2] : "";
  } else {
    if (!/^(?:shell_command|exec_command|write_stdin|run_tests|test_runner)$/.test(name)) return "";
    const cmd = api.shellCommandText(typeof call.arguments === "string" ? call.arguments : JSON.stringify(call.arguments)).trim();
    if (probeOnly(cmd) || toolStatus(text) === "pending") return "";
    const check = /^(?:run_tests|test_runner)$/.test(name) || suiteCommand(cmd) || /^(?:(?:npm|pnpm|yarn|cargo|dotnet|go)\s+(?:run\s+)?(?:build|check|lint)|node\s+--check)(?=\s|$)/i.test(cmd);
    if (check && emptySuite(text)) return "No passing test observed. Check discovery, working directory and filters before claiming verification.";
    if (!api.failedCheck(header) && !(check && api.failedCheck(text))) return "";
    if (unavailable(text)) return "Command unavailable. Check the active shell, PATH and project-local executables before choosing a supported alternative.";
    if (/No such file or directory|Cannot find path|FileNotFoundError|ENOENT|не удается найти путь/i.test(text)) return "Path unavailable. Verify the working directory and exact target before changing the command.";
    for (const kind of ["dependency","syntax","types","assertion","build"]) if (rules[kind][0].test(text)) return rules[kind][2];
    if (check && !/timed out|permission denied|access denied/i.test(text)) return "Check failed. Identify the first failing case and verify the same target after correction. An unrelated successful command cannot resolve this failure.";
  }
  if (/timed out|timeout exceeded/i.test(text)) return "Check whether the operation is still running or already took effect before retrying. Avoid duplicate side effects.";
  if (/access denied|permission denied|requires approval/i.test(text)) return "Respect the access boundary. Use an authorized alternative or report the exact blocked operation.";
  return "";
}

function operation(call, api) {
  const name = String(call.name || "").toLowerCase();
  const args = call.input || call.arguments || "";
  const raw = typeof args === "string" ? args : JSON.stringify(args);
  if (name === "apply_patch") {
    const patch = call.input || api.decodeCustomArgs(name, raw) || raw;
    const files = api.extractPatchTargets(patch);
    const delta = patch.split(/\r?\n/).filter(line => /^[+-]/.test(line)).join("\n");
    const unsafe = files.some(f => /(?:^|[\\/. _-])(?:tests?|specs?|__tests__)(?:[\\/. _-]|$)/i.test(f)) ||
      /^\+.*(?:\.skip\b|\.only\b|xfail|@Ignore|skipTest|\.todo\b|@ts-ignore|noqa|eslint-disable|#\s*type:\s*ignore)/im.test(delta);
    const change = /^(?:\+|-)\s*(?:import |from |(?:const|let|var) .*require\()/m.test(delta) ? "imports"
      : /^\+.*(?:\btypeof\b|\bif\b|\bis None\b|\?\?|\?\.)/m.test(delta) ? "guard"
      : files.some(f => /(?:package\.json|requirements.*\.txt|pyproject\.toml|Cargo\.toml|go\.mod)$/i.test(f)) ? "manifest" : "source";
    return files.length ? { unsafe, change, key: hash("patch:" + files.sort().join("\n")), runner: "other", mode: "patch", args: hash(patch) } : null;
  }
  if (name.startsWith("mcp__") || call.namespace?.startsWith("mcp__")) {
    const tool = call.namespace ? api.flatNs(call.namespace, name) : name;
    return { key: hash(tool), runner: "other", mode: "schema", args: hash(raw) };
  }
  if (!["exec_command","shell_command"].includes(name)) return null;
  const cmd = api.shellCommandText(raw).trim();
  if (/[;&|<>\r\n]/.test(cmd) || !suiteCommand(cmd) && !/^(?:(?:npm|pnpm|yarn)(?:\.cmd)?\s+(?:run\s+)?(?:build|check|lint)|(?:cargo|dotnet|go)\s+(?:build|check)|(?:python3?|py)\s+-m\s+py_compile|node\s+(?:--check|[^\s]*?check[^\s]*\.m?js))(?=\s|$)/i.test(cmd)) return null;
  if (probeOnly(cmd)) return null;
  return { key: checkKey(call, cmd), runner: runType(cmd), mode: "check", args: hash(cmd) };
}

function inspect(scope, prior, api) {
  let edits = prior?.edits || 0;
  let unsafe = Boolean(prior?.unsafe);
  let change = prior?.change || "source";
  let lastCheck = prior?.lastCheck ?? -1;
  const records = new Map((prior?.records || []).map(x => [x.key, { ...x }]));
  const sessions = new Map(prior?.sessions || []);
  const calls = new Map();
  let issue = null;
  let index = 0;
  for (const item of scope.turn) {
    index++;
    if (!item?.call_id) continue;
    if (item.type === "function_call" || item.type === "custom_tool_call") {
      if (item.name === "write_stdin") {
        try {
          const args = typeof item.arguments === "string" ? JSON.parse(item.arguments) : item.arguments;
          const session = String(args.session_id);
          if (args.chars) sessions.delete(session);
          else if (sessions.has(session)) calls.set(item.call_id, { ...sessions.get(session), session });
        } catch {}
        continue;
      }
      const op = operation(item, api);
      if (op) calls.set(item.call_id, { ...op, editAtCall: edits });
      continue;
    }
    const op = calls.get(item.call_id);
    if (!op || !["function_call_output","custom_tool_call_output"].includes(item.type)) continue;
    calls.delete(item.call_id);
    const out = api.toolOutputText(item);
    const text = out.length > 24000 ? out.slice(0, 10000) + "\n" + out.slice(-14000) : out;
    const head = text.split(/^Output:.*$/m, 1)[0].slice(0, 700);
    if (op.session) sessions.delete(op.session);
    const active = /^Process running with session ID (\d+)\s*$/im.exec(head);
    if (active && op.mode === "check") {
      sessions.set(active[1], { ...op, failed: op.failed || api.failedCheck(text) });
      continue;
    }
    if (!text.trim() || /Process running with session|permission denied|access denied|transport closed|requires approval|timed out|user cancelled|tool call cancelled/i.test(head)) continue;
    const priorFail = records.get(op.key);
    if (toolStatus(out) === "pending") continue;
    const failure = op.failed || api.failedCheck(out) || /(?:patch rejected|invalid patch|MCP error|tool call failed|^\s*error\b)/im.test(text);
    const passed = !failure && (op.mode === "check" ? passedExit(out)
      : op.mode === "patch" ? /success\.\s+updated|patch applied|updated the following files/i.test(text)
      : !/error|invalid arguments|unavailable|not connected|"(?:status|state)"\s*:\s*"(?:pending|running|failed)"/i.test(text) && text.length > 2);
    if (op.mode === "patch" && passed) {
      edits++;
      unsafe ||= op.unsafe;
      change = op.change;
    }
    if (op.mode === "check" && passed && op.editAtCall === edits) lastCheck = edits;
    if (failure) {
      const kind = op.mode === "check" ? Object.keys(rules).slice(2).find(k => rules[k][0].test(text)) : rules[op.mode][0].test(text) && op.mode;
      if (!kind) {
        records.delete(op.key);
        continue;
      }
      const record = { key: op.key, kind, runner: op.runner, args: op.args, at: edits, solved: false };
      if (priorFail?.kind === kind && (priorFail.solved || priorFail.relapsed || (op.mode === "check" ? priorFail.at < edits : priorFail.args !== op.args))) record.relapsed = true;
      records.set(op.key, record);
      issue = { kind, index, runner: op.runner };
    } else if (passed && priorFail && (op.mode === "check" ? edits > priorFail.at && op.editAtCall === edits : priorFail.args !== op.args)) {
      priorFail.solved = true;
      priorFail.action = op.mode === "patch" ? "hunk" : op.mode === "schema" ? "arguments" : change;
      priorFail.fixedAt = edits;
      if (issue?.kind === priorFail.kind) issue = null;
    }
  }
  return { edits, unsafe, change, lastCheck, sessions: [...sessions].slice(-12), records: [...records.values()].slice(-24), issue };
}

class LessonBook {
  constructor(dir, log, now = Date.now) {
    this.file = path.join(dir, "technical-lessons.json");
    this.log = log;
    this.now = now;
    this.pins = new Map();
  }

  read() {
    if (!fs.existsSync(this.file)) return [];
    if (fs.statSync(this.file).size > 2000000) throw Error("size");
    const data = JSON.parse(fs.readFileSync(this.file, "utf8"));
    if (data.version !== 1 || !Array.isArray(data.events)) throw Error("format");
    return data.events.filter(e => valid(e?.project) && valid(e.task) && valid(e.run) && Object.hasOwn(rules, e.kind) &&
      (e.runner === "other" || Object.hasOwn(runners, e.runner)) && [1,-1].includes(e.vote) &&
      Number.isFinite(e.time) && e.time <= this.now() && this.now() - e.time < 90 * day).slice(-1024);
  }

  update(fn) {
    let tmp;
    try {
      const events = this.read();
      if (!fn(events)) return;
      fs.mkdirSync(path.dirname(this.file), { recursive: true, mode: 0o700 });
      tmp = this.file + "." + randomBytes(8).toString("hex") + ".tmp";
      fs.writeFileSync(tmp, JSON.stringify({ version: 1, events: events.slice(-1024) }), { mode: 0o600, flag: "wx" });
      fs.renameSync(tmp, this.file);
      this.pins.clear();
      this.log("LESSONS updated count=" + events.length);
    } catch { this.log("LESSONS write skipped"); }
    finally { if (tmp && fs.existsSync(tmp)) try { fs.unlinkSync(tmp); } catch {} }
  }

  reject(project, task) {
    this.update(events => {
      let changed = false;
      for (const e of events) if (e.project === hash(project) && e.task === task && e.vote === 1) {
        e.vote = -1;
        e.time = this.now();
        changed = true;
      }
      return changed;
    });
  }

  finish(meta, accepted) {
    const state = meta?.learning;
    if (!state?.records.length) return;
    this.update(events => {
      const before = events.length;
      for (const r of state.records) {
        if (state.records.some(other => other.kind === r.kind && other.runner === r.runner && !other.solved) && r.solved) continue;
        const verified = accepted && !state.unsafe && r.solved && (r.kind === "schema" || state.lastCheck === state.edits &&
          (r.kind === "patch" || r.fixedAt === state.edits));
        if (!verified && (r.solved || !r.relapsed)) continue;
        const project = hash(meta.project);
        const run = state.run;
        if (!valid(run) || !valid(meta.projectJournalId) || !Object.hasOwn(rules, r.kind)) continue;
        if (events.some(e => e.project === project && e.run === run && e.kind === r.kind && e.runner === r.runner)) continue;
        events.push({ project, run, task: meta.projectJournalId, kind: r.kind, action: verified ? r.action : "unresolved", runner: r.runner, vote: verified ? 1 : -1, time: this.now() });
      }
      return before !== events.length;
    });
  }

  hint(meta, query) {
    const state = meta.learning;
    if (!state) return "";
    const issue = state.issue;
    const runner = issue?.runner || runType(query);
    const project = hash(meta.project);
    const pin = hash(meta.project) + ":" + Math.floor(this.now()/day) + ":" + state.run + ":" + (issue ? issue.index + issue.kind : "initial");
    if (this.pins.has(pin)) return this.pins.get(pin);
    let events;
    try { events = this.read(); } catch { this.log("LESSONS read skipped"); return ""; }
    const ranked = [];
    for (const [kind,[,match,advice]] of Object.entries(rules)) {
      if (issue ? kind !== issue.kind : !match.test(query)) continue;
      const scores = new Map();
      const actions = new Map();
      for (const e of events) {
        if (e.kind !== kind || e.runner !== "other" && e.runner !== runner && (runner !== "other" || e.project !== project)) continue;
        const score = e.vote * (e.vote < 0 ? 2 : 1) * Math.pow(0.5, (this.now() - e.time) / (30 * day));
        if (e.vote > 0 && Object.hasOwn(fixes,e.action)) actions.set(e.project, e.action);
        scores.set(e.project, (scores.get(e.project) || 0) + score);
      }
      const local = scores.get(project);
      const shared = [...scores.values()].filter(s => s >= 0.45).length >= 2;
      if (local != null ? local < 0.45 : !shared) continue;
      const action = actions.get(project);
      ranked.push([local || 0, advice + (action ? " " + fixes[action] : "")]);
    }
    const text = ranked.sort((a,b) => b[0]-a[0]).slice(0,2).map(x => x[1]).join(" ");
    const hint = text ? "[Prior technical evidence. Verify against current constraints. " + text + "]" : "";
    if (this.pins.size >= 256) this.pins.delete(this.pins.keys().next().value);
    this.pins.set(pin, hint);
    return hint;
  }
}

module.exports = { LessonBook, inspect, hash, checkKey, suiteCommand, probeOnly, emptySuite, toolStatus, passedExit, unavailable, diagnostic };
