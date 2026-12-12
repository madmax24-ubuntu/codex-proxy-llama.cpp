#!/usr/bin/env node
"use strict";

/*
  Codex <-> llama.cpp Responses compatibility proxy v16.11

  Adds support for:
    - Codex namespace tools (MCP) -> flattened function tools for llama.cpp
    - Codex freeform/custom tools (notably apply_patch) -> function tools for llama.cpp
    - reverse translation of calls back to Codex
    - replay/history conversion for namespaced + custom tool calls
    - normalization of Responses system/developer history into one leading instructions block
    - removal of hosted web_search (use MCP web search instead)
    - switchable Qwen reasoning and generic non-thinking profiles
    - native Responses transport retained end-to-end (no Responses -> Chat conversion)
    - fast structured compaction (3072 output cap, tools disabled)
    - preserves the current real user goal + canonical initial context after compaction
    - removes only older retained user messages, not the live task state
    - JSON cold checkpoints for exact pre-compaction recovery
    - transparent SSE bridge: every downstream JSON chunk is a complete SSE event
    - Codex-compatible response.completed usage normalization
    - tool-step assistant chatter suppression and no ordinary shell-call interception

  No npm packages required.
*/

const http = require("http");
const https = require("https");
const zlib = require("zlib");
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const os = require("os");
const { createSkillCatalog, findSkillHint } = require("./local_skill_catalog");
const { ProjectJournal, projectKey } = require("./project_journal");
const getLocalSkillCatalog = createSkillCatalog(process.env.CODEX_HOME || __dirname);

const VERSION = "1.1.0";
const SELFTEST_MODE = process.argv.includes("--selftest");

const HOST = process.env.CODEX_PROXY_HOST || "127.0.0.1";
const PORT = Number(process.env.CODEX_PROXY_PORT || "8181");
const UPSTREAM = new URL(process.env.LLAMA_UPSTREAM || "http://127.0.0.1:8080");
const DEBUG = /^(1|true|yes)$/i.test(process.env.CODEX_PROXY_DEBUG || "");
const DIAG_PATH = process.env.CODEX_PROXY_DIAG || path.join(__dirname, "proxy-v16.log");
const THINKING_MODE = String(process.env.CODEX_THINKING_MODE || "qwen").toLowerCase();
const MAX_OUTPUT_TOKENS = Math.max(0, Number(process.env.CODEX_MAX_OUTPUT_TOKENS || "0") || 0);
const POST_COMPACT_OLD_USER_TOKEN_LIMIT = Math.max(0, Number(process.env.CODEX_POST_COMPACT_OLD_USER_TOKEN_LIMIT || "0") || 0);
const POST_COMPACT_TOOL_OUTPUT_MAX_CHARS = Math.max(0, Number(process.env.CODEX_POST_COMPACT_TOOL_OUTPUT_MAX_CHARS ?? "4000") || 0);
const POST_COMPACT_SOURCE_OUTPUT_MAX_CHARS = Math.max(0, Number(process.env.CODEX_POST_COMPACT_SOURCE_OUTPUT_MAX_CHARS ?? "12000") || 0);
const POST_COMPACT_SOURCE_TOTAL_CHARS = Math.max(0, Number(process.env.CODEX_POST_COMPACT_SOURCE_TOTAL_CHARS ?? "60000") || 0);
const POST_COMPACT_PRUNE_TRIGGER_TOKENS = Math.max(1000, Number(process.env.CODEX_POST_COMPACT_PRUNE_TRIGGER_TOKENS || "112000") || 112000);
const POST_COMPACT_TOOL_OUTPUT_KEEP_RECENT = Math.max(1, Math.min(8, Number(process.env.CODEX_POST_COMPACT_TOOL_OUTPUT_KEEP_RECENT || "2") || 2));
const ENABLE_POST_COMPACT_TOOL_PRUNE = !/^(0|false|no)$/i.test(process.env.CODEX_ENABLE_POST_COMPACT_TOOL_PRUNE || "0");
const COMPACT_MAX_OUTPUT_TOKENS = Math.max(1024, Number(process.env.CODEX_COMPACT_MAX_OUTPUT_TOKENS || "6144") || 6144);
const COMPACT_TASK_ANCHOR_MAX_CHARS = Math.max(2000, Math.min(20000, Number(process.env.CODEX_COMPACT_TASK_ANCHOR_MAX_CHARS || "8000") || 8000));
const COMPACT_KV_CACHE_PRESERVE = !/^(0|false|no)$/i.test(process.env.CODEX_COMPACT_KV_CACHE_PRESERVE || "1");
const COMPACT_MODE = String(process.env.CODEX_COMPACT_MODE || "hybrid").toLowerCase();
const FORWARD_TOOL_PROGRESS = !/^(0|false|no)$/i.test(process.env.CODEX_FORWARD_TOOL_PROGRESS || "1");
const PROGRESS_MAX_CHARS = Math.max(120, Number(process.env.CODEX_PROGRESS_MAX_CHARS || "1200") || 1200);
const REASONING_BUDGET_LOW = Math.max(0, Number(process.env.CODEX_REASONING_BUDGET_LOW || "1024") || 1024);
const REASONING_BUDGET_MEDIUM = Math.max(0, Number(process.env.CODEX_REASONING_BUDGET_MEDIUM || "2048") || 2048);
const REASONING_BUDGET_XHIGH = Math.max(0, Number(process.env.CODEX_REASONING_BUDGET_XHIGH || "4096") || 4096);
const FORCE_SERIAL_TOOL_CALLS = !/^(0|false|no)$/i.test(process.env.CODEX_FORCE_SERIAL_TOOL_CALLS || "1");
const CACHE_PROMPT = !/^(0|false|no)$/i.test(process.env.CODEX_CACHE_PROMPT || "1");
const LLAMA_SLOT = Number.isInteger(Number(process.env.CODEX_LLAMA_SLOT)) ? Number(process.env.CODEX_LLAMA_SLOT) : 0;
const UPSTREAM_RETRY_ATTEMPTS = Math.max(0, Math.min(60, Number(process.env.CODEX_UPSTREAM_RETRY_ATTEMPTS || "30") || 30));
const UPSTREAM_RETRY_BASE_MS = Math.max(100, Number(process.env.CODEX_UPSTREAM_RETRY_BASE_MS || "1000") || 1000);
const MAX_EMERGENCY_OVERFLOW_RETRIES = 4;
const CODEX_ADVERTISED_EFFECTIVE_CTX = Math.max(4096, Number(process.env.CODEX_ADVERTISED_EFFECTIVE_CTX || "120064") || 120064);

const MODEL_CONTEXT_STATE = {
  modelKey: "",
  reasoningLevels: [],
  nCtx: 0,
  charsPerToken: 2.8,
  sampleCount: 0,
  lastPropsFetchMs: 0,
  propsInFlight: null
};

function effectiveNCtx() {
  if (MODEL_CONTEXT_STATE.nCtx > 0) return MODEL_CONTEXT_STATE.nCtx;
  return POST_COMPACT_PRUNE_TRIGGER_TOKENS > 0 ? Math.round(POST_COMPACT_PRUNE_TRIGGER_TOKENS / 0.93) : 120064;
}

function estimateRequestChars(body) {
  if (!body || typeof body !== "object") return 0;
  let total = String(body.instructions || "").length;
  if (Array.isArray(body.tools)) {
    for (const tool of body.tools) {
      total += typeof tool === "string" ? tool.length : JSON.stringify(tool).length;
    }
  }
  if (Array.isArray(body.input)) {
    for (const item of body.input) {
      if (!item || typeof item !== "object") continue;
      if (item.type === "reasoning") {
        const text = reasoningTextFromObject(item);
        total += text ? text.length : JSON.stringify(item).length;
      } else {
        const value = item.content ?? item.output ?? item.arguments ?? item.input ?? "";
        total += String(typeof value === "string" ? value : JSON.stringify(value)).length;
      }
    }
  }
  return total;
}

function estimateTokensForBody(body) {
  const chars = estimateRequestChars(body);
  const cpt = Math.max(1.1, Math.min(5.0, MODEL_CONTEXT_STATE.charsPerToken || 2.8));
  return Math.ceil(chars / cpt);
}

function calibrateTokensFromActual(chars, actualTokens) {
  if (!Number.isFinite(chars) || !Number.isFinite(actualTokens) || chars < 200 || actualTokens < 100) return false;
  const ratio = Math.max(1.1, Math.min(5.0, chars / actualTokens));
  if (MODEL_CONTEXT_STATE.sampleCount === 0) {
    MODEL_CONTEXT_STATE.charsPerToken = ratio;
  } else {
    MODEL_CONTEXT_STATE.charsPerToken = MODEL_CONTEXT_STATE.charsPerToken * 0.5 + ratio * 0.5;
  }
  MODEL_CONTEXT_STATE.sampleCount++;
  return true;
}

function fetchUpstreamJson(urlPath, timeoutMs = 1200) {
  return new Promise(resolve => {
    try {
      const transport = UPSTREAM.protocol === "https:" ? https : http;
      const req = transport.request({
        protocol: UPSTREAM.protocol,
        hostname: UPSTREAM.hostname,
        port: UPSTREAM.port || (UPSTREAM.protocol === "https:" ? 443 : 80),
        method: "GET",
        path: urlPath,
        timeout: timeoutMs
      }, res => {
        const chunks = [];
        res.on("data", c => chunks.push(c));
        res.on("end", () => {
          try {
            if ((res.statusCode || 0) >= 200 && (res.statusCode || 0) < 300) {
              resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
              return;
            }
          } catch {}
          resolve(null);
        });
      });
      req.on("timeout", () => { try { req.destroy(); } catch {} resolve(null); });
      req.on("error", () => resolve(null));
      req.end();
    } catch {
      resolve(null);
    }
  });
}

async function refreshUpstreamProps(force = false) {
  if (SELFTEST_MODE) return MODEL_CONTEXT_STATE;
  const now = Date.now();
  if (!force && now - MODEL_CONTEXT_STATE.lastPropsFetchMs < 30000) return MODEL_CONTEXT_STATE;
  if (MODEL_CONTEXT_STATE.propsInFlight) return MODEL_CONTEXT_STATE.propsInFlight;
  MODEL_CONTEXT_STATE.propsInFlight = (async () => {
    try {
      let nCtx = 0;
      let modelKey = "";
      const props = await fetchUpstreamJson("/props", 1200);
      if (props && typeof props === "object") {
        nCtx = Number(props.default_generation_settings?.n_ctx || props.n_ctx || 0) || 0;
        modelKey = String(props.model_path || props.model_alias || "");
        const levels = props.chat_template_caps?.reasoning_effort_levels;
        MODEL_CONTEXT_STATE.reasoningLevels = Array.isArray(levels) ? levels : [];
      }
      if (!nCtx) {
        const models = await fetchUpstreamJson("/v1/models", 1200);
        const first = Array.isArray(models?.data) ? models.data[0] : null;
        if (first) {
          nCtx = Number(first.meta?.n_ctx || 0) || 0;
          if (!modelKey) modelKey = String(first.id || "");
        }
      }
      MODEL_CONTEXT_STATE.lastPropsFetchMs = Date.now();
      if (nCtx > 0 && (nCtx !== MODEL_CONTEXT_STATE.nCtx || (modelKey && modelKey !== MODEL_CONTEXT_STATE.modelKey))) {
        const prevCtx = MODEL_CONTEXT_STATE.nCtx;
        const prevKey = MODEL_CONTEXT_STATE.modelKey;
        MODEL_CONTEXT_STATE.nCtx = nCtx;
        if (modelKey) MODEL_CONTEXT_STATE.modelKey = modelKey;
        if (prevKey && modelKey && prevKey !== modelKey) {
          MODEL_CONTEXT_STATE.charsPerToken = 2.8;
          MODEL_CONTEXT_STATE.sampleCount = 0;
        }
        diag(`CONTEXT_PROFILE_DETECTED model=${JSON.stringify(MODEL_CONTEXT_STATE.modelKey || "unknown")} n_ctx=${nCtx} prev_ctx=${prevCtx}`);
      }
    } finally {
      MODEL_CONTEXT_STATE.propsInFlight = null;
    }
    return MODEL_CONTEXT_STATE;
  })();
  return MODEL_CONTEXT_STATE.propsInFlight;
}

function scaleUsageForCodex(usage) {
  if (!usage || typeof usage !== "object") return usage;
  const nCtx = MODEL_CONTEXT_STATE.nCtx;
  if (!nCtx || nCtx >= Math.floor(CODEX_ADVERTISED_EFFECTIVE_CTX * 0.92)) return usage;
  const scale = CODEX_ADVERTISED_EFFECTIVE_CTX / nCtx;
  const inTok = finiteInt(usage.input_tokens ?? usage.prompt_tokens);
  const outTok = finiteInt(usage.output_tokens ?? usage.completion_tokens) || 0;
  if (inTok != null) {
    const scaledIn = Math.round(inTok * scale);
    usage.input_tokens = scaledIn;
    usage.total_tokens = scaledIn + outTok;
    if (usage.input_tokens_details && finiteInt(usage.input_tokens_details.cached_tokens) != null) {
      usage.input_tokens_details.cached_tokens = Math.round(usage.input_tokens_details.cached_tokens * scale);
    }
  }
  return usage;
}

function emergencyPruneForOverflow(body, round, actualPromptTokens = 0, nCtx = 0) {
  if (!body || typeof body !== "object" || !Array.isArray(body.input)) {
    return { pruned: 0, removed: 0, beforeLen: 0, afterLen: 0 };
  }
  const beforeLen = JSON.stringify(body).length;
  let pruned = 0;
  let removed = 0;

  if (round === 1) {
    for (let i = 0; i < Math.max(0, body.input.length - 2); i++) {
      const it = body.input[i];
      if (!it || (it.type !== "function_call_output" && it.type !== "custom_tool_call_output")) continue;
      const s = typeof it.output === "string" ? it.output : JSON.stringify(it.output ?? "");
      if (s.length > 800) {
        it.output = safeSlice(s, 0, 450) + "\n...[EMERGENCY OVERFLOW TRUNCATED]...\n" + safeSlice(s, -200);
        pruned++;
      }
    }
  } else if (round === 2) {
    for (let i = 0; i < Math.max(0, body.input.length - 1); i++) {
      const it = body.input[i];
      if (!it) continue;
      if (it.type === "function_call_output" || it.type === "custom_tool_call_output") {
        const s = typeof it.output === "string" ? it.output : JSON.stringify(it.output ?? "");
        if (s.length > 300) {
          it.output = safeSlice(s, 0, 150) + "\n...[TRUNCATED]...\n" + safeSlice(s, -80);
          pruned++;
        }
      }
    }
    const lastReasoningIdx = body.input.map((x, idx) => x?.type === "reasoning" ? idx : -1).filter(idx => idx >= 0).pop() ?? -1;
    body.input = body.input.filter((x, idx) => {
      if (x?.type === "reasoning" && idx !== lastReasoningIdx) {
        removed++;
        return false;
      }
      return true;
    });
  } else if (round === 3) {
    const excessTokens = Math.max(4000, (actualPromptTokens && nCtx ? actualPromptTokens - nCtx : 16000) + 4096);
    const targetDropChars = Math.ceil(excessTokens * (MODEL_CONTEXT_STATE.charsPerToken || 2.8));
    let droppedChars = 0;
    const keepHead = body.input.slice(0, 2);
    const keepTailCount = Math.min(4, Math.max(2, body.input.length - 2));
    const middle = body.input.slice(2, body.input.length - keepTailCount);
    const tail = body.input.slice(body.input.length - keepTailCount);
    const keptMiddle = [];
    for (const item of middle) {
      if (droppedChars < targetDropChars && !isCompactionSummaryItem(item)) {
        droppedChars += JSON.stringify(item).length;
        removed++;
        continue;
      }
      keptMiddle.push(item);
    }
    body.input = [...keepHead, ...keptMiddle, ...tail];
  } else {
    const preserved = [];
    for (let i = 0; i < body.input.length; i++) {
      const it = body.input[i];
      if (i >= body.input.length - 2 || isCompactionSummaryItem(it)) preserved.push(it);
      else removed++;
    }
    body.input = preserved;
  }

  const afterLen = JSON.stringify(body).length;
  return { pruned, removed, beforeLen, afterLen };
}
const UPSTREAM_RETRY_MAX_MS = Math.max(UPSTREAM_RETRY_BASE_MS, Number(process.env.CODEX_UPSTREAM_RETRY_MAX_MS || "10000") || 10000);
const UPSTREAM_IDLE_TIMEOUT_MS = Math.max(100, Number(process.env.CODEX_UPSTREAM_IDLE_TIMEOUT_MS || "300000") || 300000);
const DOWNSTREAM_HEARTBEAT_MS = Math.max(50, Number(process.env.CODEX_DOWNSTREAM_HEARTBEAT_MS || "30000") || 30000);
const REPEAT_GUARD_THRESHOLD = Math.max(2, Math.min(10, Number(process.env.CODEX_REPEAT_GUARD_THRESHOLD || "3") || 3));
const CHECKPOINT_DIR = process.env.CODEX_CHECKPOINT_DIR || path.join(__dirname, "checkpoints");
const MEMORY_DIR = process.env.CODEX_MEMORY_DIR || path.join(__dirname, "memory");
const PROJECT_JOURNAL = new ProjectJournal(path.join(MEMORY_DIR, "projects"));
const MEMORY_MAX_ITEMS = Math.max(1, Math.min(4, Number(process.env.CODEX_MEMORY_MAX_ITEMS || "1") || 1));
const MEMORY_MAX_CHARS = Math.max(200, Math.min(2000, Number(process.env.CODEX_MEMORY_MAX_CHARS || "500") || 500));
const MEMORY_ENABLED = !/^(0|false|no)$/i.test(process.env.CODEX_MEMORY_ENABLED || "1");
const PROJECT_JOURNAL_ENABLED = process.env.CODEX_PROJECT_JOURNAL === undefined
  ? MEMORY_ENABLED : /^(?:1|true|yes)$/i.test(process.env.CODEX_PROJECT_JOURNAL);
const MEMORY_BACKEND = String(process.env.CODEX_MEMORY_BACKEND || "json").toLowerCase();
const CHECKPOINT_BY_KEY = new Map();
const CHECKPOINT_BY_SUMMARY = new Map();
const MEMORY_INJECTED_TASKS = new Map();
const MEMORY_INJECTED_MESSAGES = new Map();
const MCP_TOOL_CACHE_FILE = process.env.CODEX_MCP_TOOL_CACHE || path.join(__dirname, "mcp-tool-cache.json");
let MEMORY_STORE = null;
let CACHED_MCP_NAMESPACES = [];

function log(...a) { console.log("[codex-llama-proxy]", ...a); }
function debug(...a) { if (DEBUG) console.log("[codex-llama-proxy:debug]", ...a); }
function diag(line) { if (SELFTEST_MODE) return; try { fs.appendFileSync(DIAG_PATH, `[${new Date().toISOString()}] ${line}\n`); } catch {} }
function clone(x) { return JSON.parse(JSON.stringify(x)); }

function safeSlice(str, start, end) {
  if (typeof str !== "string") return str;
  let s = typeof str.toWellFormed === "function" ? str.toWellFormed() : str;
  const len = s.length;
  let from = start === undefined ? 0 : (start < 0 ? Math.max(0, len + start) : Math.min(len, start));
  let to = end === undefined ? len : (end < 0 ? Math.max(0, len + end) : Math.min(len, end));
  if (from >= to) return "";
  if (from > 0 && from < len) {
    const code = s.charCodeAt(from);
    if (code >= 0xdc00 && code <= 0xdfff) {
      const prev = s.charCodeAt(from - 1);
      if (prev >= 0xd800 && prev <= 0xdbff) from++;
    }
  }
  if (to > 0 && to < len) {
    const prev = s.charCodeAt(to - 1);
    if (prev >= 0xd800 && prev <= 0xdbff) {
      const next = s.charCodeAt(to);
      if (next >= 0xdc00 && next <= 0xdfff) to--;
    }
  }
  const res = s.slice(from, to);
  return typeof res.toWellFormed === "function" ? res.toWellFormed() : res;
}

function sanitizeSurrogates(val) {
  if (typeof val === "string") return typeof val.toWellFormed === "function" ? val.toWellFormed() : val;
  if (!val || typeof val !== "object") return val;
  if (Array.isArray(val)) {
    for (let i = 0; i < val.length; i++) val[i] = sanitizeSurrogates(val[i]);
    return val;
  }
  for (const k of Object.keys(val)) val[k] = sanitizeSurrogates(val[k]);
  return val;
}

function safeMkdir(dir) {
  try { fs.mkdirSync(dir, { recursive: true }); return true; }
  catch { return false; }
}

const MEMORY_STOP_WORDS = new Set([
  "this", "that", "with", "from", "have", "will", "your", "into", "after", "before", "then", "when", "what",
  "для", "что", "как", "это", "или", "после", "перед", "нужно", "надо", "будет", "были", "есть", "при", "его", "она"
]);

function memorySanitize(value, limit = 1600) {
  return safeSlice(String(value || "")
    .replace(/-----BEGIN [^-]*PRIVATE KEY-----[\s\S]*?-----END [^-]*PRIVATE KEY-----/gi, "[REDACTED PRIVATE KEY]")
    .replace(/\b(?:ghp_|github_pat_|sk-|xox[baprs]-)[A-Za-z0-9_.-]{12,}\b/g, "[REDACTED TOKEN]")
    .replace(/\b(authorization|api[_-]?key|access[_-]?token|password|passwd|secret)\s*[:=]\s*([^\s,;]+)/gi, "$1=[REDACTED]")
    .replace(/(https?:\/\/)([^\s:@/]+):([^\s@/]+)@/gi, "$1$2:[REDACTED]@")
    .replace(/\s+/g, " ")
    .trim(), 0, limit);
}

function memoryTokens(value) {
  const matches = memorySanitize(value, 12000).toLowerCase().match(/[\p{L}\p{N}_.\/-]{3,}/gu) || [];
  const out = new Set();
  for (const token of matches) {
    if (MEMORY_STOP_WORDS.has(token)) continue;
    out.add(token);
    for (const part of token.split(/[_.\/-]+/)) if (part.length >= 3 && !MEMORY_STOP_WORDS.has(part)) out.add(part);
  }
  return [...out].slice(0, 160);
}

function memoryProject(value) {
  const clean = String(value || "global").trim().replace(/[\\/]+$/, "").replace(/\\/g, "/");
  return /^[a-z]:\//i.test(clean) ? clean.toLowerCase() : clean || "global";
}

class MemoryStore {
  constructor(dir, forceJson = false) {
    this.dir = dir;
    this.jsonPath = path.join(dir, "memory.json");
    this.exportPath = path.join(dir, "memory-backup.json");
    this.db = null;
    this.items = [];
    safeMkdir(dir);
    if (!forceJson && MEMORY_BACKEND === "sqlite") {
      try {
        const { DatabaseSync } = require("node:sqlite");
        this.db = new DatabaseSync(path.join(dir, "memory.db"));
        this.db.exec("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, project TEXT NOT NULL, problem TEXT NOT NULL, outcome TEXT NOT NULL, evidence TEXT NOT NULL, files TEXT NOT NULL, key_terms TEXT NOT NULL, confidence REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_used_at TEXT, use_count INTEGER NOT NULL DEFAULT 0)");
      } catch (err) {
        diag(`MEMORY sqlite unavailable fallback=json error=${err.message}`);
      }
    }
    if (!this.db) this.loadJson();
  }

  loadJson() {
    try {
      const parsed = JSON.parse(fs.readFileSync(this.jsonPath, "utf8"));
      this.items = Array.isArray(parsed) ? parsed : [];
    } catch {
      this.items = [];
    }
  }

  all(limit = 1000) {
    if (this.db) {
      return this.db.prepare("SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?").all(Math.max(1, limit)).map(row => ({
        ...row,
        evidence: JSON.parse(row.evidence || "[]"),
        files: JSON.parse(row.files || "[]"),
        keywords: JSON.parse(row.key_terms || "[]")
      }));
    }
    return this.items.slice().sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at))).slice(0, limit);
  }

  persistJson() {
    const temp = `${this.jsonPath}.${process.pid}.tmp`;
    fs.writeFileSync(temp, JSON.stringify(this.items, null, 2), "utf8");
    fs.renameSync(temp, this.jsonPath);
  }

  exportJson() {
    const temp = `${this.exportPath}.${process.pid}.tmp`;
    fs.writeFileSync(temp, JSON.stringify(this.all(2000), null, 2), "utf8");
    fs.renameSync(temp, this.exportPath);
  }

  upsert(record) {
    const now = new Date().toISOString();
    const item = {
      ...record,
      project: memoryProject(record.project),
      created_at: record.created_at || now,
      updated_at: now,
      last_used_at: record.last_used_at || null,
      use_count: Number(record.use_count || 0)
    };
    if (this.db) {
      const existing = this.db.prepare("SELECT created_at, use_count, last_used_at FROM memories WHERE id = ?").get(item.id);
      if (existing) {
        item.created_at = existing.created_at;
        item.use_count = Number(existing.use_count || 0);
        item.last_used_at = existing.last_used_at || null;
      }
      this.db.prepare("INSERT INTO memories (id, project, problem, outcome, evidence, files, key_terms, confidence, created_at, updated_at, last_used_at, use_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET project=excluded.project, problem=excluded.problem, outcome=excluded.outcome, evidence=excluded.evidence, files=excluded.files, key_terms=excluded.key_terms, confidence=excluded.confidence, updated_at=excluded.updated_at").run(
        item.id, item.project, item.problem, item.outcome, JSON.stringify(item.evidence || []), JSON.stringify(item.files || []), JSON.stringify(item.keywords || []), Number(item.confidence || 0.8), item.created_at, item.updated_at, item.last_used_at, item.use_count
      );
    } else {
      const index = this.items.findIndex(value => value.id === item.id);
      if (index >= 0) item.created_at = this.items[index].created_at || item.created_at;
      if (index >= 0) this.items[index] = { ...this.items[index], ...item };
      else this.items.push(item);
      this.items = this.items.sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at))).slice(0, 2000);
      this.persistJson();
    }
    this.exportJson();
    return item;
  }

  markUsed(ids) {
    if (!ids.length) return;
    const now = new Date().toISOString();
    if (this.db) {
      const stmt = this.db.prepare("UPDATE memories SET last_used_at = ?, use_count = use_count + 1 WHERE id = ?");
      for (const id of ids) stmt.run(now, id);
    } else {
      for (const item of this.items) if (ids.includes(item.id)) {
        item.last_used_at = now;
        item.use_count = Number(item.use_count || 0) + 1;
      }
      this.persistJson();
    }
  }

  forget(id) {
    let changed = false;
    if (this.db) changed = Number(this.db.prepare("DELETE FROM memories WHERE id = ?").run(id).changes || 0) > 0;
    else {
      const before = this.items.length;
      this.items = this.items.filter(item => item.id !== id);
      changed = this.items.length !== before;
      if (changed) this.persistJson();
    }
    if (changed) this.exportJson();
    return changed;
  }

  search(query, project, limit = MEMORY_MAX_ITEMS) {
    const queryTokens = new Set(memoryTokens(query));
    const normalizedProject = memoryProject(project);
    if (!queryTokens.size) return [];
    const ranked = [];
    for (const item of this.all(1000)) {
      const itemProject = memoryProject(item.project);
      if (itemProject !== "global" && normalizedProject !== "global" && itemProject !== normalizedProject) continue;
      const terms = new Set(Array.isArray(item.keywords) ? item.keywords : memoryTokens(`${item.problem} ${item.outcome} ${(item.files || []).join(" ")}`));
      let overlap = 0;
      for (const token of queryTokens) if (terms.has(token)) overlap++;
      if (!overlap) continue;
      const projectScore = itemProject === normalizedProject ? 4 : 0.5;
      const score = overlap * 2 + projectScore + Math.min(1, Number(item.use_count || 0) / 10) + Number(item.confidence || 0);
      ranked.push({ ...item, score });
    }
    const found = ranked.sort((a, b) => b.score - a.score || String(b.updated_at).localeCompare(String(a.updated_at))).slice(0, limit);
    this.markUsed(found.map(item => item.id));
    return found;
  }

  close() {
    if (this.db) this.db.close();
  }
}

function getMemoryStore() {
  if (!MEMORY_ENABLED) return null;
  if (!MEMORY_STORE) MEMORY_STORE = new MemoryStore(MEMORY_DIR);
  return MEMORY_STORE;
}

function checkpointName(kind) {
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  return `${stamp}-${kind}-${crypto.randomBytes(3).toString("hex")}.json`;
}

function saveCheckpoint(kind, payload) {
  try {
    if (!safeMkdir(CHECKPOINT_DIR)) return null;
    const file = path.join(CHECKPOINT_DIR, checkpointName(kind));
    const created = new Date().toISOString();
    fs.writeFileSync(file, JSON.stringify({
      version: VERSION,
      kind,
      created_at: created,
      payload
    }, null, 2), "utf8");
    fs.writeFileSync(path.join(CHECKPOINT_DIR, "latest.json"), JSON.stringify({
      version: VERSION,
      kind,
      file,
      created_at: created
    }, null, 2), "utf8");
    diag(`CHECKPOINT saved kind=${kind} file=${file}`);
    return file;
  } catch (err) {
    diag(`CHECKPOINT failed kind=${kind} error=${err.message}`);
    return null;
  }
}

function updateCheckpointSummary(file, summary, usage) {
  if (!file) return;
  try {
    const obj = JSON.parse(fs.readFileSync(file, "utf8"));
    obj.compact_summary = typeof summary === "string" ? summary : "";
    obj.usage = usage || null;
    obj.completed_at = new Date().toISOString();
    const temporary = `${file}.tmp`;
    fs.writeFileSync(temporary, JSON.stringify(obj, null, 2), "utf8");
    fs.renameSync(temporary, file);
    const hash = checkpointSummaryHash(summary);
    if (hash) CHECKPOINT_BY_SUMMARY.set(hash, file);
    if (obj.payload?.continuity) rememberProjectCheckpoint(obj.payload, summary);
  } catch (err) {
    diag(`CHECKPOINT update failed error=${err.message}`);
  }
}

function requestCacheKey(body) {
  if (!body || typeof body !== "object") return "default";
  const candidates = [
    body.prompt_cache_key,
    body.conversation?.id,
    body.metadata?.thread_id,
    body.metadata?.conversation_id
  ];
  for (const v of candidates) if (typeof v === "string" && v) return v;
  return `model:${body.model || "llm"}`;
}

function requestFingerprint(body) {
  try {
    const raw = JSON.stringify({
      model: body?.model || "llm",
      instructions: body?.instructions || "",
      input: body?.input || null
    });
    return crypto.createHash("sha256").update(raw).digest("hex");
  } catch {
    return "";
  }
}

function checkpointSummaryText(text) {
  const source = String(text || "");
  const match = source.match(/^#{0,6}\s*CONTEXT CHECKPOINT SUMMARY\b/m);
  if (!match) return "";
  return source
    .slice(match.index)
    .split(/\n\n\[(?:COLD MEMORY:|PROXY RESUME DIRECTIVE\]|EPISODIC KNOWLEDGE\b)/, 1)[0]
    .trim();
}

function checkpointSummaryHash(text) {
  const summary = checkpointSummaryText(text);
  return summary ? crypto.createHash("sha256").update(summary).digest("hex") : "";
}

function checkpointForRequest(body, cacheKey, model) {
  if (Array.isArray(body?.input)) {
    for (let i = body.input.length - 1; i >= 0; i--) {
      if (!isCompactionSummaryItem(body.input[i])) continue;
      const hash = checkpointSummaryHash(messageContentText(body.input[i].content));
      if (hash && CHECKPOINT_BY_SUMMARY.has(hash)) return CHECKPOINT_BY_SUMMARY.get(hash);
    }
  }
  return null;
}

function restoreCheckpointIndex(limit = 256) {
  try {
    if (!fs.existsSync(CHECKPOINT_DIR)) return 0;
    const files = fs.readdirSync(CHECKPOINT_DIR)
      .filter(name => name.includes("-compaction-") && name.endsWith(".json"))
      .sort().reverse().slice(0, limit);
    let restored = 0;
    for (const name of files) {
      const file = path.join(CHECKPOINT_DIR, name);
      let obj;
      try { obj = JSON.parse(fs.readFileSync(file, "utf8")); } catch { continue; }
      const body = obj?.payload?.request;
      if (!body || typeof obj.compact_summary !== "string" || !obj.compact_summary) continue;
      const keys = [requestCacheKey(body), `model:${body.model || "llm"}`];
      for (const key of keys) if (!CHECKPOINT_BY_KEY.has(key)) CHECKPOINT_BY_KEY.set(key, file);
      const hash = checkpointSummaryHash(obj.compact_summary);
      if (hash && !CHECKPOINT_BY_SUMMARY.has(hash)) CHECKPOINT_BY_SUMMARY.set(hash, file);
      restored++;
    }
    diag(`CHECKPOINT index restored=${restored} summary_keys=${CHECKPOINT_BY_SUMMARY.size}`);
    return restored;
  } catch (err) {
    diag(`CHECKPOINT index restore failed error=${err.message}`);
    return 0;
  }
}

function appendCheckpointHint(body, checkpointPath) {
  if (!body || !Array.isArray(body.input) || !checkpointPath) return false;
  const summary = body.input.find(isCompactionSummaryItem);
  if (!summary) return false;
  const hint = `\n\n[COLD MEMORY: full pre-compaction transcript is archived at ${checkpointPath}. Read/search it only if an exact detail missing from this checkpoint becomes necessary. Do not re-read it by default.]`;
  if (typeof summary.content === "string") {
    if (!summary.content.includes("[COLD MEMORY:")) summary.content += hint;
    return true;
  }
  if (Array.isArray(summary.content)) {
    const textBlock = summary.content.find(x => x && typeof x === "object" && typeof x.text === "string");
    if (textBlock) {
      if (!textBlock.text.includes("[COLD MEMORY:")) textBlock.text += hint;
      return true;
    }
  }
  return false;
}

function restoreCheckpointNextAction(body, file) {
  const item = body.input.findLast(isCompactionSummaryItem);
  const content = messageContentText(item?.content);
  const summary = checkpointSummaryText(content);
  const next = compactionTextMetrics(summary).sections.get("NEXT ACTION");
  if (!next || !item) return false;
  const task = previousCheckpointTask({ input: [item] });
  if (!task || !isGenericCompactionNext(next, task)) return false;
  try {
    const archive = JSON.parse(fs.readFileSync(file, "utf8"));
    if (checkpointSummaryHash(archive.compact_summary) !== checkpointSummaryHash(summary)) return false;
    const continuity = buildCompactionContinuity(archive.payload?.request);
    if (continuity.task !== task) return false;
    const fallback = isGenericCompactionNext(continuity.activeStep, task) ? continuity.previousNext : continuity.activeStep;
    if (isGenericCompactionNext(fallback, task)) return false;
    const updated = content.replace(/(^## NEXT ACTION[ \t]*\r?\n)[\s\S]*?(?=^#{1,6}[ \t]|$(?![\s\S]))/m,
      (_, heading) => `${heading}\n${fallback}\n\n`);
    if (updated === content) return false;
    item.content = typeof item.content === "string" ? updated : [{ type: "input_text", text: updated }];
    return true;
  } catch {
    return false;
  }
}

function isCompactionRequest(body) {
  if (!body || typeof body !== "object" || !Array.isArray(body.input)) return false;
  const latestUser = [...body.input].reverse().find(isUserMessageItem);
  if (!latestUser) return false;
  const text = messageContentText(latestUser.content).trimStart();
  return text.startsWith("Interrupted. You are creating a CONTEXT CHECKPOINT SUMMARY") ||
    text.startsWith("You are performing a CONTEXT CHECKPOINT COMPACTION") ||
    text.startsWith("Create a handoff summary for another LLM") ||
    text.startsWith("Create a continuation handoff for the next model");
}


function pruneCompactionInputHistory(body, maxCharsPerToolOutput = 3000) {
  if (!body || !Array.isArray(body.input)) return;
  for (const item of body.input) {
    if (!item || typeof item !== "object") continue;
    if (item.type === "function_call_output" && Array.isArray(item.output)) {
      for (const block of item.output) {
        if (block && typeof block === "object" && typeof block.text === "string" && block.text.length > maxCharsPerToolOutput) {
          block.text = safeSlice(block.text, 0, maxCharsPerToolOutput) + "\n...[truncated for compaction]...";
        }
      }
    } else if (item.type === "function_call_output" && typeof item.output === "string" && item.output.length > maxCharsPerToolOutput) {
      item.output = safeSlice(item.output, 0, maxCharsPerToolOutput) + "\n...[truncated for compaction]...";
    }
  }
}

function applyCompactionPolicy(body, limit = COMPACT_MAX_OUTPUT_TOKENS, continuity = buildCompactionContinuity(body), options = {}) {
  if (!body || typeof body !== "object") return body;
  // Compaction is a summarization side-query, not an agentic reasoning turn.
  // Qwen3.8-27B officially supports disabling thinking per request. Keeping
  // thinking enabled here wastes output budget and can make llama.cpp return
  // an incomplete response, which Codex retries from scratch.
  body.max_output_tokens = Math.max(1024, Number(limit) || COMPACT_MAX_OUTPUT_TOKENS);
  body.tool_choice = "none";
  body.parallel_tool_calls = false;
  const anchor = compactionContinuityPrompt(continuity);
  const contract = `COMPACTION OUTPUT CONTRACT: Return only a dense Russian checkpoint. The first line must be # CONTEXT CHECKPOINT SUMMARY. Use Markdown headings in this exact order: CURRENT TASK, WORK COMPLETED, DECISIONS AND CONSTRAINTS, STATE SNAPSHOT, OPEN ISSUES, PARKED TASKS, NEXT ACTION. Every heading is mandatory; write '- Нет.' when empty. CRITICAL REQUIREMENT: Review the entire preceding chronological history (both tool calls and tool outputs) carefully. List ALL verified edits, commits, builds, and passing checks under WORK COMPLETED, citing exact file paths, symbol names, line numbers, and outcomes. Keep STATE SNAPSHOT concise (<= 12 short bullets; NEVER paste raw multiline scripts or full logs). NEVER mark failed, reverted, or unverified tool calls as completed; put failures and unresolved checks under OPEN ISSUES. NEVER list already completed steps in OPEN ISSUES or NEXT ACTION. Under CURRENT TASK, preserve the authoritative continuity anchor below instead of reviving an older task. Under NEXT ACTION, resume the exact first unfinished step (with exact file paths, symbols/line ranges, and commands). Target 1400-2600 tokens, start NEXT ACTION before token 3000, and finish it with a complete sentence.${anchor ? `\n\n${anchor}` : ""}`;

  const preserveKv = Boolean(options.preserveKvCache ?? (COMPACT_KV_CACHE_PRESERVE && !SELFTEST_MODE));

  clearReasoningEffort(body);
  if (usesTemplateThinking()) {
    body.thinking_budget_tokens = 0;
    body.chat_template_kwargs = body.chat_template_kwargs && typeof body.chat_template_kwargs === "object"
      ? body.chat_template_kwargs
      : {};
    body.chat_template_kwargs.enable_thinking = false;
    body.chat_template_kwargs.preserve_thinking = false;
  } else {
    delete body.reasoning;
    delete body.thinking_budget_tokens;
    if (body.chat_template_kwargs && typeof body.chat_template_kwargs === "object") {
      delete body.chat_template_kwargs.enable_thinking;
      delete body.chat_template_kwargs.preserve_thinking;
      if (!Object.keys(body.chat_template_kwargs).length) delete body.chat_template_kwargs;
    }
  }

  if (!preserveKv) {
    pruneCompactionInputHistory(body);
    const instructions = typeof body.instructions === "string" ? body.instructions.trim() : "";
    if (!instructions.includes("COMPACTION OUTPUT CONTRACT:")) {
      body.instructions = instructions ? `${instructions}\n\n${contract}` : contract;
    }
  }

  // Also replace/augment the trailing user compaction prompt with the strict instruction
  if (Array.isArray(body.input) && body.input.length) {
    const lastItem = body.input[body.input.length - 1];
    if (isUserMessageItem(lastItem)) {
      const explicitPrompt = `${preserveKv ? `${contract}\n\n` : ""}Выполняется КОМПАКЦИЯ КОНТЕКСТА. Создай подробный и точный # CONTEXT CHECKPOINT SUMMARY на русском языке.\nВНИМАНИЕ:\n1. Записывай в '## WORK COMPLETED' ТОЛЬКО то, что подтверждено успешным результатом инструмента ([РЕЗУЛЬТАТ]: Success / Exit code: 0 / passed). Неудачные или отклонённые вызовы фиксируй в '## OPEN ISSUES'.\n2. Обязательно сохрани точные пути к файлам, имена функций/структур, номера строк, хеши коммитов, коды ошибок и счётчики тестов.\n3. В '## CURRENT TASK' сохрани активную задачу из AUTHORITATIVE CONTINUITY ANCHOR.\n4. В '## NEXT ACTION' укажи точный следующий незавершённый шаг (файл, символ/диапазон строк, команда проверки), чтобы продолжить ровно с этого места без повторной разведки.${anchor ? `\n\n${anchor}` : ""}`;
      if (typeof lastItem.content === "string") {
        lastItem.content = explicitPrompt;
      } else if (Array.isArray(lastItem.content)) {
        lastItem.content = [{ type: "input_text", text: explicitPrompt }];
      }
    }
  }

  return body;
}

function usageFrom(obj) {
  if (!obj || typeof obj !== "object") return null;
  if (obj.usage && typeof obj.usage === "object") return obj.usage;
  if (obj.response?.usage && typeof obj.response.usage === "object") return obj.response.usage;
  return null;
}

function usageLine(usage) {
  if (!usage) return "usage=missing";
  const input = usage.input_tokens ?? usage.prompt_tokens ?? "?";
  const output = usage.output_tokens ?? usage.completion_tokens ?? "?";
  const total = usage.total_tokens ??
    ((Number.isFinite(Number(input)) && Number.isFinite(Number(output)))
      ? Number(input) + Number(output)
      : "?");
  return `usage input=${input} output=${output} total=${total}`;
}

function responseTextFromObject(obj) {
  const chunks = [];
  const walk = value => {
    if (Array.isArray(value)) {
      for (const x of value) walk(x);
      return;
    }
    if (!value || typeof value !== "object") return;
    if ((value.type === "output_text" || value.type === "text") && typeof value.text === "string") {
      chunks.push(value.text);
    }
    for (const [k, v] of Object.entries(value)) {
      if (k === "text") continue;
      walk(v);
    }
  };
  walk(obj?.output ?? obj);
  return chunks.join("");
}

function reasoningTextFromObject(obj) {
  const chunks = [];
  const walk = value => {
    if (Array.isArray(value)) {
      for (const item of value) walk(item);
      return;
    }
    if (!value || typeof value !== "object") return;
    if ((value.type === "reasoning_text" || value.type === "reasoning_summary_text") && typeof value.text === "string") {
      chunks.push(value.text);
    }
    for (const [key, nested] of Object.entries(value)) {
      if (key !== "text") walk(nested);
    }
  };
  walk(obj?.output ?? obj);
  return chunks.join("");
}

function isReasoningStreamEvent(evt) {
  return !!evt && evt.type !== "response.completed" && (
    evt.type?.startsWith("response.reasoning") ||
    evt.item?.type === "reasoning" ||
    evt.part?.type === "reasoning_text" ||
    evt.part?.type === "reasoning_summary_text"
  );
}

function replaceResponseText(obj, text) {
  const response = obj?.response && typeof obj.response === "object" ? obj.response : obj;
  if (!response || typeof response !== "object") return;
  response.output = [{
    id: `msg_compaction_recovery_${Date.now()}`,
    type: "message",
    role: "assistant",
    status: "completed",
    content: [{ type: "output_text", text, annotations: [] }]
  }];
}

function looksLikeTaskCompletion(text) {
  const t = String(text || "").trim();
  if (!t || t.length < 20) return false;
  return /(?:##\s*✅|✅\s*(?:тестирование|задача|готово|результат)|задача\s+(?:успешно\s+)?выполнена|тестирование\s+завершено|все\s+задачи\s+выполнены|итоги?\s+работы|результаты\s+тестирования|task\s+(?:is\s+)?(?:complete|done|finished)|all\s+tasks?\s+(?:are\s+)?completed|testing\s+(?:is\s+)?complete)/i.test(t);
}

function looksLikeProgressOnly(text) {
  return true;
}

function canonicalNs(ns) {
  return typeof ns === "string" && ns.length ? (ns.endsWith("__") ? ns : ns + "__") : "";
}
function flatNs(ns, name) { return canonicalNs(ns) + name; }

function toolMaps() {
  return {
    namespaceByFlat: new Map(), // flat -> { namespace, name }
    customByName: new Map(),    // name -> { name, argKey }
    functionByName: new Map(),
    namespaceAliases: new Set(),
  };
}

function normalizeMcpServerName(name) {
  return String(name || "").replace(/__$/, "").replace(/^mcp__/, "").replace(/-/g, "_").toLowerCase();
}

function isSyntheticMcpCacheEntry(tool) {
  return normalizeMcpServerName(tool?.name) === "demo" && tool?.description === "demo" &&
    Array.isArray(tool?.tools) && tool.tools.length === 1 && tool.tools[0]?.name === "ping";
}

function restoreMcpToolCache() {
  try {
    const cached = JSON.parse(fs.readFileSync(MCP_TOOL_CACHE_FILE, "utf8"));
    if (Array.isArray(cached)) {
      const byName = new Map();
      const valid = cached.filter(tool => tool?.type === "namespace" && typeof tool.name === "string" && !isSyntheticMcpCacheEntry(tool));
      for (const tool of valid) {
        const key = normalizeMcpServerName(tool.name);
        const old = byName.get(key);
        if (!old || (tool.tools?.length || 0) > (old.tools?.length || 0)) byName.set(key, tool);
      }
      CACHED_MCP_NAMESPACES = [...byName.values()];
      if (valid.length !== cached.length) diag(`MCP_CACHE removed_synthetic=${cached.length - valid.length}`);
    }
  } catch { }
}

function cacheMcpToolNamespaces(body) {
  if (!Array.isArray(body?.tools)) return;
  const current = body.tools.filter(tool => tool?.type === "namespace" && typeof tool.name === "string");
  if (!current.length) return;
  const byName = new Map(CACHED_MCP_NAMESPACES.map(tool => [normalizeMcpServerName(tool.name), tool]));
  for (const tool of current) {
    const key = normalizeMcpServerName(tool.name);
    const old = byName.get(key);
    if (!old || (tool.tools?.length || 0) >= (old.tools?.length || 0)) byName.set(key, clone(tool));
  }
  CACHED_MCP_NAMESPACES = [...byName.values()];
  if (!process.argv.includes("--selftest")) {
    try { fs.writeFileSync(MCP_TOOL_CACHE_FILE, JSON.stringify(CACHED_MCP_NAMESPACES)); } catch { }
  }
}

function restoreMcpToolNamespaces(body) {
  if (!Array.isArray(body?.tools) || !CACHED_MCP_NAMESPACES.length) return;
  const attached = new Set(body.tools.filter(tool => tool?.type === "namespace").map(tool => normalizeMcpServerName(tool.name)));
  for (const tool of CACHED_MCP_NAMESPACES) if (!attached.has(normalizeMcpServerName(tool.name))) body.tools.push(clone(tool));
}

function localPathFromResourceUri(uri) {
  let value = String(uri || "").trim();
  if (/^file:\/\//i.test(value)) value = value.slice(7);
  else if (!/^(?:[a-z]:[\\/]|\\\\|\/)/i.test(value)) return null;
  try { value = decodeURIComponent(value); } catch { }
  if (/^\/[a-z]:[\\/]/i.test(value)) value = value.slice(1);
  return value || null;
}

function resourceReadFallback(name, args, maps) {
  if (name !== "read_mcp_resource") return null;
  let parsed;
  try { parsed = JSON.parse(args || "{}"); } catch { return null; }
  const server = normalizeMcpServerName(parsed?.server);
  const filePath = localPathFromResourceUri(parsed?.uri);
  if (!server || !filePath || !maps.namespaceAliases.has(server)) return null;
  const tool = maps.functionByName.get("exec_command") || maps.functionByName.get("shell_command");
  if (!tool) return null;
  const key = tool.parameters?.properties?.cmd ? "cmd" : "command";
  const windows = /^(?:[a-z]:[\\/]|\\\\)/i.test(filePath);
  const escaped = filePath.replace(/'/g, windows ? "''" : "'\\''");
  const command = windows ? `Get-Content -LiteralPath '${escaped}' -Raw` : `sed -n '1,$p' -- '${escaped}'`;
  return { name: tool.name, arguments: JSON.stringify({ [key]: command }), server, uri: parsed.uri };
}

function customArgKey(name) {
  return name === "apply_patch" ? "patch" : "input";
}

function makeFunctionFromCustom(tool, maps) {
  const name = tool.name;
  const argKey = customArgKey(name);
  maps.customByName.set(name, { name, argKey });

  const desc = [
    tool.description || `Invoke the ${name} custom tool.`,
    name === "apply_patch"
      ? "Pass the complete raw Codex patch text in the `patch` string."
      : "Pass the complete raw custom-tool input in the `input` string."
  ].join("\n");

  return {
    type: "function",
    name,
    description: desc,
    parameters: {
      type: "object",
      properties: {
        [argKey]: {
          type: "string",
          description: name === "apply_patch"
            ? "Raw patch text beginning with *** Begin Patch and ending with *** End Patch."
            : "Raw custom tool input."
        }
      },
      required: [argKey],
      additionalProperties: false
    },
    strict: true
  };
}

function rewriteTools(body, maps) {
  if (!Array.isArray(body.tools)) return;

  cacheMcpToolNamespaces(body);
  restoreMcpToolNamespaces(body);
  const out = [];
  const codeGraphFunctions = body.tools
    .filter(tool => tool && tool.type === "namespace" && normalizeMcpServerName(tool.name) === "codebase_memory_mcp")
    .flatMap(tool => (Array.isArray(tool.tools) ? tool.tools : [])
      .filter(inner => inner && inner.type === "function" && typeof inner.name === "string")
      .map(inner => flatNs(tool.name, inner.name)));

  for (const tool of body.tools) {
    if (!tool || typeof tool !== "object") continue;

    if (tool.type === "function") {
      let f = clone(tool);
      // Handle OpenAI Chat format where details are nested in tool.function
      if (f.function && typeof f.function === "object") {
        const inner = clone(f.function);
        delete f.function;
        f = Object.assign(inner, f);
      }

      if (f.name === "shell_command" || f.name === "exec_command") {
        const patchGuide =
          "NEVER invoke apply_patch through this shell tool when the dedicated apply_patch tool is available. " +
          "For manual edits to existing text/source/config files, call the dedicated apply_patch tool directly, including for large 3000+ line files, and patch only the required hunks. " +
          "Do not wrap apply_patch in PowerShell, bash, heredocs, here-strings, pipes, or command strings. " +
          "Do not use Set-Content, Add-Content, Out-File, redirection, Python/Node full-file rewrite scripts, or similar direct file writes for ordinary localized edits. " +
          "Direct scripted writes are acceptable only for generated files or broad deterministic transformations; inspect git diff afterward. " +
          "Use this shell tool normally for reading/searching, git, tests, builds, diagnostics, package managers, and runtime work.";

        const graphGate = codeGraphFunctions.length
          ? ` SOURCE DISCOVERY GATE: Codebase Memory is attached to this request. Before using this shell tool to locate, read, or inspect source-code symbols, call one of these attached graph functions: ${codeGraphFunctions.join(", ")}. Do not claim that graph MCP is unavailable and do not use rg or file readers first; use them only after a graph result is insufficient.`
          : "";

        f.description = patchGuide + graphGate + (f.description ? "\n\n" + f.description : "");
      }

      if (f.name === "read_mcp_resource") {
        f.description = "Use only a server and URI returned by list_mcp_resources. A callable MCP tool namespace is not a resource server, and local file paths must be read with the shell tool." + (f.description ? "\n\n" + f.description : "");
      }

      maps.functionByName.set(f.name, f);
      out.push(f);
      continue;
    }

    if (tool.type === "namespace") {
      const ns = String(tool.name || "");
      maps.namespaceAliases.add(normalizeMcpServerName(ns));
      for (const inner of Array.isArray(tool.tools) ? tool.tools : []) {
        if (!inner || inner.type !== "function" || typeof inner.name !== "string") continue;
        const flat = flatNs(ns, inner.name);
        maps.namespaceByFlat.set(flat, { namespace: ns, name: inner.name });

        const f = clone(inner);
        f.type = "function";
        f.name = flat;
        delete f.defer_loading;
        delete f.output_schema;
        maps.functionByName.set(f.name, f);
        out.push(f);
      }
      continue;
    }

    if (tool.type === "custom" && typeof tool.name === "string") {
      out.push(makeFunctionFromCustom(tool, maps));
      continue;
    }

    if (tool.type === "web_search" || tool.type === "web_search_preview") {
      debug("dropping hosted web_search");
      continue;
    }

    debug("dropping unsupported Responses tool type:", tool.type);
  }

  out.sort((a, b) => String(a.name || "").localeCompare(String(b.name || "")));
  body.tools = out;
}

function encodeCustomArgs(name, input) {
  const key = customArgKey(name);
  return JSON.stringify({ [key]: typeof input === "string" ? input : String(input ?? "") });
}

function normalizeApplyPatchInput(input) {
  if (typeof input !== "string") return input;
  const actions = { add: "Add", update: "Update", delete: "Delete" };
  return input
    .replace(/^[ \t]*\*{3}[ \t]*begin[ \t]+patch[ \t]*$/gim, "*** Begin Patch")
    .replace(/^[ \t]*\*{3}[ \t]*(add|update|delete)[ \t]+file[ \t]*:[ \t]*(.+)$/gim,
      (_, action, file) => `*** ${actions[action.toLowerCase()]} File: ${file}`)
    .replace(/^[ \t]*\*{3}[ \t]*end[ \t]+patch[ \t]*$/gim, "*** End Patch");
}

const base64Store = new Map();

function storeBase64(blob) {
  const hash = crypto.createHash("sha256").update(blob).digest("hex").slice(0, 16);
  if (base64Store.size > 1000) {
    const first = base64Store.keys().next().value;
    base64Store.delete(first);
  }
  base64Store.set(hash, blob);
  return hash;
}

function foldLargeBase64Text(text) {
  if (typeof text !== "string" || text.length < 256) return text;

  // 1. Data URIs of any MIME type (>= 256 chars base64)
  let folded = text.replace(/data:([a-zA-Z0-9.+_-]+\/[a-zA-Z0-9.+_-]+);base64,([A-Za-z0-9+/=\s]{256,})/g, (match, mime, payload) => {
    const rawPayload = payload.replace(/\s+/g, "");
    if (rawPayload.length < 256) return match;
    const hash = storeBase64(rawPayload);
    const sizeKb = Math.round(rawPayload.length / 1024);
    const head = rawPayload.slice(0, 24);
    const tail = rawPayload.slice(-12);
    return `data:${mime};base64,${head}...[BASE64_DATA_OMITTED: size=${sizeKb}KB, sha256=${hash}, hint: binary asset inlined on disk; keep intact or use scripts]...${tail}`;
  });

  // 2. Raw long base64 strings (>= 512 chars), including git diff (+/-), assignments, JSON quotes
  folded = folded.replace(/(^|['"`:=,\s\[\(\n\r\+\-\\])([A-Za-z0-9+/]{512,}={0,2})(['"`:;,\s\]\)\n\r]|$)/gm, (match, p1, blob, p2) => {
    if (blob.includes("BASE64_DATA_OMITTED") || blob.includes("BASE64_BLOB_OMITTED")) return match;
    if (!/[0-9]/.test(blob) || !/[a-z]/.test(blob) || !/[A-Z]/.test(blob)) return match;
    const hash = storeBase64(blob);
    const sizeKb = Math.round(blob.length / 1024);
    const head = blob.slice(0, 24);
    const tail = blob.slice(-12);
    return `${p1}${head}...[BASE64_BLOB_OMITTED: size=${sizeKb}KB, sha256=${hash}, hint: binary asset inlined on disk; keep intact or use scripts]...${tail}${p2}`;
  });

  return folded;
}

function rehydrateBase64(text) {
  if (typeof text !== "string") return text;
  if (!text.includes("BASE64_DATA_OMITTED") && !text.includes("BASE64_BLOB_OMITTED")) return text;

  // Case 1: Rehydrate data URI marker
  let rehydrated = text.replace(/data:([a-zA-Z0-9.+_-]+\/[a-zA-Z0-9.+_-]+);base64,[A-Za-z0-9+/=]*\s*\.\.\.\[BASE64_DATA_OMITTED:[^\]]*sha256=([a-f0-9]{16})[^\]]*\]\.\.\.\s*[A-Za-z0-9+/=]*/g, (match, mime, hash) => {
    const original = base64Store.get(hash);
    if (original) {
      diag(`BASE64_REHYDRATE restored data URI sha256=${hash} bytes=${original.length}`);
      return `data:${mime};base64,${original}`;
    }
    return match;
  });

  // Case 2: Rehydrate raw base64 blob marker
  rehydrated = rehydrated.replace(/[A-Za-z0-9+/=]*\s*\.\.\.\[BASE64_BLOB_OMITTED:[^\]]*sha256=([a-f0-9]{16})[^\]]*\]\.\.\.\s*[A-Za-z0-9+/=]*/g, (match, hash) => {
    const original = base64Store.get(hash);
    if (original) {
      diag(`BASE64_REHYDRATE restored raw blob sha256=${hash} bytes=${original.length}`);
      return original;
    }
    return match;
  });

  return rehydrated;
}

function decodeCustomArgs(name, args) {
  const key = customArgKey(name);
  if (typeof args !== "string") return "";
  let decoded = args;
  try {
    const parsed = JSON.parse(args);
    if (parsed && typeof parsed[key] === "string") decoded = parsed[key];
    else if (parsed && typeof parsed.input === "string") decoded = parsed.input;
    else if (parsed && typeof parsed.patch === "string") decoded = parsed.patch;
  } catch {}
  const normalized = name === "apply_patch" ? normalizeApplyPatchInput(decoded) : decoded;
  if (normalized !== decoded) diag("EDIT normalized apply_patch protocol headers");
  return rehydrateBase64(normalized);
}

function shellCommandText(args) {
  if (typeof args !== "string") return "";
  try {
    const parsed = JSON.parse(args);
    if (typeof parsed?.command === "string") return parsed.command;
    if (Array.isArray(parsed?.command)) return parsed.command.join(" ");
    if (typeof parsed?.cmd === "string") return parsed.cmd;
  } catch {}
  return args;
}

function canonicalToolArgs(value) {
  let parsed = value;
  if (typeof value === "string") {
    try { parsed = JSON.parse(value); } catch { return value.trim(); }
  }
  const normalize = item => {
    if (Array.isArray(item)) return item.map(normalize);
    if (!item || typeof item !== "object") return item;
    return Object.fromEntries(Object.keys(item).sort().map(key => [key, normalize(item[key])]));
  };
  try { return JSON.stringify(normalize(parsed)); } catch { return String(value || "").trim(); }
}

function toolCallIdentity(item) {
  if (!item || (item.type !== "function_call" && item.type !== "custom_tool_call")) return null;
  const namespace = typeof item.namespace === "string" && item.namespace ? `${item.namespace}::` : "";
  const name = `${namespace}${String(item.name || "unknown")}`;
  const args = item.type === "custom_tool_call" ? item.input : item.arguments;
  return { name, signature: `${name}\n${canonicalToolArgs(args)}` };
}

function toolOutputText(item) {
  const value = item?.output;
  if (typeof value === "string") return value;
  if (!Array.isArray(value)) {
    try { return JSON.stringify(value ?? ""); } catch { return String(value ?? ""); }
  }
  return value.map(block => {
    if (typeof block === "string") return block;
    if (typeof block?.text === "string") return block.text;
    if (typeof block?.content === "string") return block.content;
    try { return JSON.stringify(block); } catch { return ""; }
  }).join("\n");
}

function canonicalToolOutcome(item) {
  return toolOutputText(item)
    .replace(/\bChunk ID:\s*\S+/gi, "Chunk ID: <volatile>")
    .replace(/\bWall time:\s*[\d.]+\s*seconds?/gi, "Wall time: <volatile>")
    .replace(/\bcall_[A-Za-z0-9_-]+\b/g, "call_<volatile>")
    .replace(/\s+/g, " ")
    .trim();
}

function isPollingToolCall(identity) {
  if (!identity) return false;
  if (/(?:^|::)(?:wait|write_stdin|wait_agent|bridge_status|health|status)$/i.test(identity.name)) return true;
  return /\b(?:Start-Sleep|sleep|timeout)\b|Get-Content\s+[^\r\n]*-Wait\b|\btail\s+-f\b/i.test(identity.signature);
}

function repeatedToolCallRecovery(body, threshold = REPEAT_GUARD_THRESHOLD, onRepeat) {
  if (!Array.isArray(body?.input)) return null;
  const pending = new Map();
  let seen = new Map();
  let latest = null;
  for (const item of body.input) {
    if (!item || typeof item !== "object") continue;
    if (isCompactionSummaryItem(item)) {
      seen = new Map((priorProjectState({ ...body, input: [item] })?.progress || []).map(entry => [entry.key, entry.count]));
      pending.clear();
      latest = null;
      continue;
    }
    if ((item.role === "user" || item.type === "input_text") && item.type !== "function_call_output" && item.type !== "custom_tool_call_output") {
      const text = messageContentText(item.content);
      if (isUserControlEnvelope(text) || isContinuationOnlyUserUpdate(text) || isScopeOnlyUpdate(text)) continue;
      seen.clear();
      pending.clear();
      latest = null;
      continue;
    }
    const identity = toolCallIdentity(item);
    if (identity) {
      const id = item.call_id || item.id;
      if (id) pending.set(id, identity);
      continue;
    }
    if (item.type !== "function_call_output" && item.type !== "custom_tool_call_output") continue;
    const identityForOutput = pending.get(item.call_id || item.id);
    if (!identityForOutput || isPollingToolCall(identityForOutput)) {
      latest = null;
      continue;
    }
    const outcome = canonicalToolOutcome(item);
    const key = toolObservationKey(identityForOutput, outcome);
    const count = (seen.get(key) || 0) + 1;
    seen.set(key, count);
    const failureKey = toolFailureKey(identityForOutput, item, outcome);
    const failureCount = failureKey ? (seen.get(failureKey) || 0) + 1 : 0;
    if (failureKey) seen.set(failureKey, failureCount);
    latest = { name: identityForOutput.name, signature: identityForOutput.signature, count: Math.max(count, failureCount), outcome, repeatedFailure: failureCount > count };
    if (latest.count >= threshold) onRepeat?.(item, latest);
  }
  return latest && latest.count >= threshold ? latest : null;
}

function toolObservationKey(identity, outcome) {
  return crypto.createHash("sha256").update(`${identity.signature}\n${outcome}`).digest("hex");
}

function toolFailureKey(identity, item, outcome) {
  if (classifyToolOutcome(toolOutputText(item)) !== "fail") return "";
  return crypto.createHash("sha256").update(`failure\n${identity.name}\n${outcome}`).digest("hex");
}

function projectProgress(items, previous = []) {
  const pending = new Map();
  const observed = new Map(previous.map(entry => [entry.key, entry]));
  for (const item of items) {
    const identity = toolCallIdentity(item);
    const id = item?.call_id || item?.id;
    if (identity && id && !isPollingToolCall(identity)) pending.set(id, identity);
    if (!["function_call_output", "custom_tool_call_output"].includes(item?.type) || !pending.has(id)) continue;
    const call = pending.get(id);
    pending.delete(id);
    const rawOutcome = toolOutputText(item);
    const outcome = canonicalToolOutcome(item);
    const key = toolObservationKey(call, outcome);
    const count = (observed.get(key)?.count || 0) + 1;
    const failed = classifyToolOutcome(rawOutcome) === "fail";
    const reason = failed ? rawOutcome.split(/\r?\n/).find(line => /\b(?:error|failed|cannot|denied|timed out|not found)\b/i.test(line)) : "";
    observed.delete(key);
    observed.set(key, {
      key, count: Math.min(count, 100),
      tool: memorySanitize(call.name, 100),
      failed,
      reason: memorySanitize(reason, 160)
    });
    const failureKey = toolFailureKey(call, item, outcome);
    if (failureKey) {
      const failures = (observed.get(failureKey)?.count || 0) + 1;
      observed.delete(failureKey);
      observed.set(failureKey, { key: failureKey, count: Math.min(failures, 100), tool: memorySanitize(call.name, 100), failed: true, reason: memorySanitize(reason, 160), grouped: true });
    }
    while (observed.size > 24) observed.delete(observed.keys().next().value);
  }
  return [...observed.values()];
}

function completionProof(items, previous = []) {
  const proofs = new Set(previous);
  const pending = new Map();
  for (const item of items) {
    const identity = toolCallIdentity(item);
    const id = item?.call_id || item?.id;
    if (identity && id) {
      const name = identity.name.split("::").at(-1);
      const command = /^(?:exec_command|shell_command)$/i.test(name) ? shellCommandText(item.arguments).trim() : "";
      const kind = /^(?:git_commit|commit)$/i.test(name) || /^(?:git(?:\.exe)?\s+commit)(?:\s|$)/i.test(command)
        ? "commit" : /^(?:run_tests|test_runner)$/i.test(name) ||
          /^(?:(?:npm|pnpm|yarn|cargo|go|dotnet)\s+test|(?:python|py)\s+-m\s+pytest|pytest|node\s+--test)(?:\s|$)/i.test(command) ? "tests" : "";
      if (kind) pending.set(id, kind);
      continue;
    }
    if (!["function_call_output", "custom_tool_call_output"].includes(item?.type) || !pending.has(id)) continue;
    const kind = pending.get(id);
    pending.delete(id);
    const output = toolOutputText(item);
    if (classifyToolOutcome(output) === "fail" || /\b(?:prohibited|blocked|not executed|not run|[1-9]\d*\s+failed)\b/i.test(output)) {
      proofs.delete(kind);
    } else if (kind === "commit" && /^\[[^\]\r\n]+\s+[0-9a-f]{7,40}\]\s+\S/im.test(output) ||
        kind === "tests" && /\b(?:[1-9]\d*\s+passed|tests?\s+(?:passed|pass)|SELFTEST PASS|test result:\s*ok)\b/im.test(output)) {
      proofs.add(kind);
    }
  }
  return [...proofs];
}

function qualifyCompletionClaims(text, body) {
  if (!body) return text;
  let proof;
  let inFence = false;
  return String(text || "").split("\n").map(line => {
    if (/^\s*`{3}/.test(line)) inFence = !inFence;
    if (inFence) return line;
    const claim = line.trim().replace(/^[-*]\s+/, "").replace(/\*\*/g, "");
    const operation = /^(?:коммит\s+(?:успешно\s+)?(?:создан|сделан)|commit\s+(?:was\s+)?(?:created|succeeded))(?=\s|[.:—!?]|$)/iu.test(claim) ||
      /^(?:коммит|commit)\s*[:—]\s*`?[0-9a-f]{7,40}`?(?:\s|$)/i.test(claim) ? "commit" :
      /^(?:(?:все\s+)?тесты\s+(?:успешно\s+)?(?:прошли|пройдены)|(?:all\s+)?tests?\s+passed)/iu.test(claim) ? "tests" : "";
    if (!operation) return line;
    proof ||= buildCompactionContinuity(body).completionProof;
    if (proof.includes(operation)) return line;
    return operation === "commit"
      ? "Коммит: прокси не получил подтверждение создания."
      : "Тесты: прокси не получил подтверждение успешного запуска.";
  }).join("\n");
}
function repeatRecoveryDirective(recovery) {
  if (!recovery) return "";
  if (recovery.repeatedFailure) {
    return `[REPEAT RECOVERY GUARD: ${recovery.name} returned the same error ${recovery.count} times despite changed arguments. Changing format alone has not helped. Diagnose the reported cause with a different in-scope tool before retrying, or report a concrete blocker.]`;
  }
  const hash = crypto.createHash("sha256").update(recovery.signature).digest("hex").slice(0, 12);
  return `[REPEAT RECOVERY GUARD: ${recovery.name} with the same arguments (${hash}) has already produced equivalent output ${recovery.count} times for this task. Repeat it only if relevant state changed. Inspect the error, choose a materially different in-scope step, or report a concrete blocker if no such step remains.]`;
}

function injectRepeatDirective(body, directive) {
  if (!body || !Array.isArray(body.input) || !directive) return false;
  for (let i = body.input.length - 1; i >= 0; i--) {
    const item = body.input[i];
    if (item && (item.type === "function_call_output" || item.type === "custom_tool_call_output")) {
      if (typeof item.output === "string") {
        if (!item.output.includes("REPEAT RECOVERY GUARD")) item.output = `${item.output}\n\n${directive}`;
        return true;
      }
      if (Array.isArray(item.output)) {
        const textBlock = item.output.find(x => x && typeof x === "object" && typeof x.text === "string");
        if (textBlock) {
          if (!textBlock.text.includes("REPEAT RECOVERY GUARD")) textBlock.text = `${textBlock.text}\n\n${directive}`;
          return true;
        }
        item.output.push({ type: "input_text", text: directive });
        return true;
      }
      break;
    }
  }
  const last = body.input[body.input.length - 1];
  if (last) {
    if (typeof last.content === "string") last.content += `\n\n${directive}`;
    else if (Array.isArray(last.content)) last.content.push({ type: "input_text", text: directive });
    return true;
  }
  return false;
}

function looksLikeDirectFileWrite(command) {
  if (typeof command !== "string" || !command) return false;
  return /\b(?:Set-Content|Add-Content|Out-File)\b/i.test(command) ||
    /\[System\.IO\.File\]::(?:WriteAllText|WriteAllLines|AppendAllText)/i.test(command) ||
    /(?:^|[;&|]\s*)(?:python|python3|node)\b[^\r\n]*(?:write_text|writeFileSync|writeFile|open\([^)]*,\s*['"]w)/i.test(command);
}

function extractApplyPatchFromShellCommand(command) {
  if (typeof command !== "string" || !command) return null;
  if (!/\bapply_patch(?:\.exe)?\b/i.test(command)) return null;

  const beginMarker = "*** Begin Patch";
  const endMarker = "*** End Patch";
  const begin = command.indexOf(beginMarker);
  if (begin < 0) return null;
  const endStart = command.indexOf(endMarker, begin + beginMarker.length);
  if (endStart < 0) return null;

  const end = endStart + endMarker.length;
  let patch = command.slice(begin, end);
  // Codex's native freeform apply_patch expects the raw patch body, not the
  // shell/heredoc wrapper. Normalize only line endings and keep patch content.
  patch = patch.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  if (!patch.endsWith("\n")) patch += "\n";
  return patch;
}

function extractApplyPatchFromShellArgs(args) {
  return extractApplyPatchFromShellCommand(shellCommandText(args));
}

function bridgeVisionToolOutputs(body, isCompaction) {
  if (!body || !Array.isArray(body.input)) return;
  const newInput = [];
  const latestImageIndex = isCompaction
    ? body.input.findLastIndex(item =>
        (item?.type === "function_call_output" || item?.type === "custom_tool_call_output") &&
        Array.isArray(item.output) &&
        item.output.some(block => block?.type === "input_image" || block?.type === "image_url" || block?.image_url))
    : -1;

  for (let i = 0; i < body.input.length; i++) {
    const item = body.input[i];
    if (item && (item.type === "function_call_output" || item.type === "custom_tool_call_output")) {
      const out = item.output;
      const textParts = [];
      const imageBlocks = [];

      if (Array.isArray(out)) {
        for (const b of out) {
          if (!b) continue;
          if (typeof b === "string") {
            textParts.push(b);
          } else if (typeof b === "object") {
            if (b.type === "input_image" || b.type === "image_url" || b.image_url) {
              const url = typeof b.image_url === "string" ? b.image_url : (b.image_url?.url || "");
              if (url) {
                if (!isCompaction || i === latestImageIndex) {
                  imageBlocks.push({ type: "input_image", image_url: url });
                } else {
                  textParts.push("[Previous screenshot image already inspected in history]");
                }
              }
            } else if (typeof b.text === "string") {
              textParts.push(b.text);
            } else if (typeof b.content === "string") {
              textParts.push(b.content);
            } else {
              try { textParts.push(JSON.stringify(b)); } catch {}
            }
          }
        }
      } else if (typeof out === "string") {
        textParts.push(out);
      } else if (out && typeof out === "object") {
        if (typeof out.text === "string") textParts.push(out.text);
        else if (typeof out.content === "string") textParts.push(out.content);
        else {
          try { textParts.push(JSON.stringify(out)); } catch {}
        }
      }

      let cleanText = textParts.filter(Boolean).join("\n").trim();
      cleanText = foldLargeBase64Text(cleanText);
      if (!cleanText) cleanText = "Tool executed successfully.";

      const cleanItem = clone(item);
      cleanItem.type = "function_call_output";
      cleanItem.output = [{ type: "input_text", text: cleanText }];
      newInput.push(cleanItem);

      for (const img of imageBlocks) {
        newInput.push({
          role: "user",
          content: [
            { type: "input_text", text: "[Attached screenshot image from tool]:" },
            img
          ]
        });
      }
    } else {
      newInput.push(item);
    }
  }

  body.input = newInput;
}

function normalizeToolOutputArray(item) {
  if (item && item.type === "function_call_output" && Array.isArray(item.output)) {
    item.output = item.output.map(block => {
      if (!block || typeof block !== "object") {
        return { type: "input_text", text: foldLargeBase64Text(String(block ?? "")) };
      }
      const b = clone(block);
      let text = typeof b.text === "string" ? b.text : null;
      if (text == null && typeof b.content === "string") text = b.content;
      if (text == null && (b.type === "image_url" || b.type === "input_image" || b.image_url)) {
        text = `[Image attached: ${b.image_url?.url ? "data:image" : (b.type || "image")}]`;
      }
      if (text == null) {
        try { text = JSON.stringify(b); } catch { text = ""; }
      }
      text = foldLargeBase64Text(text);
      return { type: "input_text", text };
    });
  } else if (item && item.type === "function_call_output" && typeof item.output === "string") {
    let text = foldLargeBase64Text(item.output);
    item.output = [{ type: "input_text", text }];
  } else if (item && item.type === "function_call_output" && item.output && typeof item.output === "object") {
    let text = typeof item.output.text === "string" ? item.output.text : null;
    if (text == null && typeof item.output.content === "string") text = item.output.content;
    if (text == null && (item.output.type === "image_url" || item.output.type === "input_image" || item.output.image_url)) {
      text = `[Image attached: ${item.output.type || "image"}]`;
    }
    if (text == null) {
      try { text = JSON.stringify(item.output); } catch { text = ""; }
    }
    text = foldLargeBase64Text(text);
    item.output = [{ type: "input_text", text }];
  }
}

function messageContentText(content) {
  if (typeof content === "string") return content;
  if (content == null) return "";

  if (Array.isArray(content)) {
    const parts = [];
    for (const block of content) {
      if (typeof block === "string") {
        parts.push(block);
        continue;
      }
      if (!block || typeof block !== "object") continue;
      if (block.type === "input_image" || block.type === "image_url" || block.image_url) {
        parts.push(`[Image attached: ${block.type || "image"}]`);
        continue;
      }
      if (typeof block.text === "string") {
        parts.push(block.text);
        continue;
      }
      if (typeof block.content === "string") {
        parts.push(block.content);
        continue;
      }
      // System/developer messages should be textual. If an unfamiliar block
      // appears, preserve it rather than silently discarding instructions.
      try { parts.push(JSON.stringify(block)); } catch {}
    }
    return parts.filter(Boolean).join("\n");
  }

  if (typeof content === "object") {
    if (typeof content.text === "string") return content.text;
    if (typeof content.content === "string") return content.content;
    try { return JSON.stringify(content); } catch { return ""; }
  }

  return String(content);
}

const COMPACT_SUMMARY_PREFIXES = [
  "Another language model started to solve this problem and produced a summary of its thinking process.",
  "Previous LLM was interrupted and summarized the work so far.",
  "# CONTEXT CHECKPOINT SUMMARY",
  "CONTEXT CHECKPOINT SUMMARY"
];

const COMPACTION_REQUIRED_HEADINGS = [
  "CURRENT TASK",
  "WORK COMPLETED",
  "DECISIONS AND CONSTRAINTS",
  "STATE SNAPSHOT",
  "OPEN ISSUES",
  "PARKED TASKS",
  "NEXT ACTION"
];

function isCompactionInstructionText(text) {
  return /CONTEXT CHECKPOINT (?:SUMMARY|COMPACTION)|Create a handoff summary for another LLM|continuation handoff for the next model/i.test(text || "");
}

function isAgentsInstructionEnvelope(text) {
  const value = String(text || "").trimStart();
  return /^#\s*AGENTS\.md instructions\b/i.test(value) ||
    /^<INSTRUCTIONS>(?:\s|$)/i.test(value) ||
    /###\s*ROLE:\s*AUTONOMOUS PRAGMATIC ENGINEER/i.test(value);
}

function isUserControlEnvelope(text) {
  const value = String(text || "").trimStart();
  return isCompactionInstructionText(value) ||
    COMPACT_SUMMARY_PREFIXES.some(prefix => value.startsWith(prefix)) ||
    isAgentsInstructionEnvelope(value) ||
    /^<environment_context>(?:\s|$)/i.test(value) ||
    /^<turn_aborted>(?:\s|$)/i.test(value) ||
    /^\[SYSTEM:/i.test(value);
}

function isContinuationOnlyUserUpdate(text) {
  const value = String(text || "").trim();
  if (!value || value.length > 700) return false;
  if (isExplicitResume(value)) return true;
  return /^(?:да|ок(?:ей)?|хорошо|делай|продолжай|согласен|верно|погоди|стоп|кстати|и\s+ещ[её]|ещ[её]|только\s+не|кроме|не\s+надо|готово|починил(?:а|и)?|исправил(?:а|и)?|сделал(?:а|и)?|перезапустил(?:а|и)?)(?=\s|[,.:;!?]|$)/iu.test(value);
}

function isTemporaryInterruption(text) {
  const value = String(text || "").trim();
  if (!value) return false;
  const interruption = /(?:извини[^\n]{0,80}(?:прерв|переб)|(?:я\s+)?тебя\s+прерв|не\s+прерывая\s+(?:основн|текущ)|before\s+(?:you\s+)?continue|pause\s+(?:the\s+)?current\s+task)/iu.test(value);
  const resume = /(?:потом|после\s+этого|затем)\s+(?:продолж|верн)|(?:и\s+)?(?:дальше|после)\s+(?:продолж|работ)|then\s+(?:resume|continue)|before\s+(?:you\s+)?continue/iu.test(value);
  const maintenance = /(?:переиндекс|индексир|почин|проверь|настро|оптимиз|mcp|прокси|конфиг|лог|инструмент|reindex|index|repair|configure|diagnostic|tool)/iu.test(value);
  return maintenance && (interruption || resume);
}

function scopedMaintenanceUpdate(text) {
  const value = String(text || "").trim();
  if (!value || !/(?:codebase[ -]?memory|knowledge graph|индекс|переиндекс)/iu.test(value)) return value;
  if (!/(?:удал|remove|delete)/iu.test(value) || !/(?:проект|project|запис|индекс)/iu.test(value)) return value;
  if (/(?:с диска|файл|папк|директор|filesystem|from disk|directory|folder)/iu.test(value)) return value;
  return `${value}\n[SCOPE: удаление относится только к записи/индексу проекта в Codebase Memory. Не удалять каталог или файлы с диска.]`;
}

function scrubCompactionMeta(text) {
  if (!text || typeof text !== "string") return "";
  const lines = text.split(/\r?\n/);
  const cleaned = [];
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      cleaned.push("");
      continue;
    }
    if (/^(?:let me draft|wait\s*[-—:]|the (?:anchor|instructions?|contract) (?:says?|requires?)|выполняется компакц|authoritative continuity|i will draft|let's draft|let me think|thinking process)/i.test(line)) continue;
    if (/^(?:внимание:|критическ(?:ое|ие) требован|list all steps|never list completed|target \d+-\d+ tokens|under next action|under current task)/i.test(line)) continue;
    if (/^(?:now i have a grasp|with this, i've been able to confirm|alright, let's get started)/i.test(line)) continue;
    cleaned.push(rawLine);
  }
  return cleaned.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

function extractEnvironmentCwd(body) {
  const sources = [body?.instructions, ...(Array.isArray(body?.input) ? body.input.map(i => messageContentText(i?.content)) : [])];
  for (const src of sources) {
    if (!src || typeof src !== "string") continue;
    const m = src.match(/<cwd>([^<]+)<\/cwd>/i);
    if (m && m[1].trim()) return m[1].trim();
  }
  return "";
}

function extractReferencedPaths(body) {
  const paths = new Set();
  const items = Array.isArray(body?.input) ? body.input : [];
  for (const item of items) {
    if (!item) continue;
    const raw = typeof item.arguments === "string" ? item.arguments : (typeof item.output === "string" ? item.output : messageContentText(item.content));
    if (!raw) continue;
    const matches = raw.match(/[a-zA-Z]:\\(?:[^\\/:*?"<>|\r\n]+\\)*[^\\/:*?"<>|\r\n]*/g) || [];
    for (const p of matches) {
      const norm = p.trim().replace(/[.,;:)]}>]+$/, "");
      if (norm.length >= 8 && !norm.includes("WindowsApps") && !norm.includes("AppData\\Local\\Temp") && !norm.includes("node_modules")) {
        paths.add(norm);
      }
    }
  }
  return [...paths].slice(0, 10);
}

function compactionTextMetrics(text) {
  const clean = typeof text === "string" ? text.trim() : "";
  const canonical = clean.replace(/^#{1,6}\s*/, "");
  const prefix = canonical.startsWith("CONTEXT CHECKPOINT SUMMARY");
  const forbidden = /<\/?tool_call\b|<function=|<parameter=|<\|(?:tool_call|im_start|im_end)\|>|assistant\s+to=/i.test(clean);
  const pattern = new RegExp(`^#{0,6}\\s*(${COMPACTION_REQUIRED_HEADINGS.join("|")})\\s*$`, "gmi");
  const matches = [...clean.matchAll(pattern)];
  const found = matches.map(match => match[1].toUpperCase());
  const sections = new Map();
  for (let i = 0; i < matches.length; i++) {
    const start = matches[i].index + matches[i][0].length;
    const end = i + 1 < matches.length ? matches[i + 1].index : clean.length;
    const value = scrubCompactionMeta(clean.slice(start, end).trim());
    if (!sections.has(found[i]) && value) sections.set(found[i], value);
  }
  const ordered = found.length === COMPACTION_REQUIRED_HEADINGS.length &&
    found.every((heading, index) => heading === COMPACTION_REQUIRED_HEADINGS[index]);
  return { clean, prefix, forbidden, present: sections.size, ordered, sections };
}

function isValidCompactionText(text) {
  const metrics = compactionTextMetrics(text);
  return metrics.prefix && !metrics.forbidden && metrics.ordered &&
    COMPACTION_REQUIRED_HEADINGS.every(heading => metrics.sections.has(heading));
}

function continuityTokens(text) {
  return new Set((String(text || "").toLowerCase().match(/[\p{L}\p{N}_-]{4,}/gu) || [])
    .filter(token => !MEMORY_STOP_WORDS.has(token)).slice(0, 240));
}

function compactionHistoryWindow(body) {
  const items = Array.isArray(body?.input) ? body.input : [];
  let start = 0;
  for (let i = items.length - 1; i >= 0; i--) {
    if (!isCompactionSummaryItem(items[i])) continue;
    start = i + 1;
    break;
  }
  return items.slice(start);
}

function previousCheckpointTask(body) {
  const items = Array.isArray(body?.input) ? body.input : [];
  for (let i = items.length - 1; i >= 0; i--) {
    if (!isCompactionSummaryItem(items[i])) continue;
    const raw = messageContentText(items[i].content);
    const metrics = compactionTextMetrics(checkpointSummaryText(raw) || raw);
    const current = metrics.sections.get("CURRENT TASK") || "";
    if (!current || /AGENTS\.md instructions|<INSTRUCTIONS>|<environment_context>|<turn_aborted>/i.test(current)) return "";
    const anchored = current.match(/AUTHORITATIVE ACTIVE USER REQUEST:\s*([\s\S]*?)(?=\n-\s+(?:LATEST USER UPDATE|TEMPORARY INTERRUPTION|ACTIVE PLAN|COMPACTED TASK DETAILS):|$)/i)?.[1];
    return memorySanitize((anchored || current).replace(/^[-*]\s*/, ""), COMPACT_TASK_ANCHOR_MAX_CHARS);
  }
  return "";
}

function taskLimits(text) {
  const operations = {
    tests: /^(?:тесты\s+(?:не\s+(?:запускай|запускать)|можно\s+запускать)|(?:не\s+(?:запускай|запускать)|можно\s+запускать)\s+тесты|(?:do not|don't|you may)\s+run\s+(?:the\s+)?tests|no tests|skip tests)$/iu,
    edit: /^(?:не\s+меняй\s+(?:код|файлы)|(?:код|файлы)\s+(?:не\s+менять|можно\s+менять)|(?:do not|don't|you may)\s+edit\s+files)$/iu,
    push: /^(?:не\s+пушь|можно\s+пушить|(?:do not|don't|you may)\s+push|no push)$/iu,
    commit: /^(?:не\s+(?:коммить|делай\s+коммит(?:ы)?)|коммит(?:ы)?\s+(?:не\s+делай|можно\s+делать)|можно\s+сделать\s+коммит|(?:do not|don't|you may)\s+commit|no commits?)$/iu,
    index: /^(?:(?:граф|индекс)\s+(?:не\s+обновляй|можно\s+обновить)|(?:не\s+обновляй|можно\s+обновить)\s+(?:граф|индекс)|(?:do not|don't|you may)\s+(?:reindex|refresh the index)|no reindex)$/iu
  };
  return String(text || "").split(/[,;.!?\n]+/).flatMap(part => {
    const clause = part.trim().replace(/^(?:(?:но|и|пока|только|теперь|but|and|now)\s+)+/iu, "");
    const match = Object.entries(operations).find(([, pattern]) => pattern.test(clause));
    return match ? [{ operation: match[0], text: clause }] : [];
  });
}

function isScopeOnlyUpdate(text) {
  const clauses = String(text || "").split(/[,;.!?\n]+/).filter(part => part.trim());
  return clauses.length > 0 && clauses.every(part => taskLimits(part).length > 0);
}

const PROJECT_CHECKPOINT_CACHE = new Map();

function priorProjectState(body) {
  const file = checkpointForRequest(body);
  if (!file) return null;
  try {
    if (!PROJECT_CHECKPOINT_CACHE.has(file)) {
      const { payload } = JSON.parse(fs.readFileSync(file, "utf8"));
      PROJECT_CHECKPOINT_CACHE.set(file, { key: requestCacheKey(payload?.request), continuity: payload?.continuity });
      if (PROJECT_CHECKPOINT_CACHE.size > 64) PROJECT_CHECKPOINT_CACHE.delete(PROJECT_CHECKPOINT_CACHE.keys().next().value);
    }
    const saved = PROJECT_CHECKPOINT_CACHE.get(file);
    const savedKey = saved.key;
    const currentKey = requestCacheKey(body);
    if (!savedKey.startsWith("model:") && !currentKey.startsWith("model:") && savedKey !== currentKey) return null;
    const cwd = extractEnvironmentCwd(body);
    if (cwd && saved.continuity?.cwd && projectKey(cwd) !== projectKey(saved.continuity.cwd)) return null;
    return saved.continuity || null;
  } catch {
    return null;
  }
}

function buildCompactionContinuity(body) {
  const items = compactionHistoryWindow(body);
  const users = [];
  const plans = [];
  for (let index = 0; index < items.length; index++) {
    const item = items[index];
    if (isUserMessageItem(item)) {
      const text = messageContentText(item.content).trim();
      if (text && !isUserControlEnvelope(text)) {
        users.push({ index, text: scopedMaintenanceUpdate(text) });
      }
    }
    if (item?.type !== "function_call" || !/(?:^|__)update_plan$/i.test(String(item.name || ""))) continue;
    try {
      const args = typeof item.arguments === "string" ? JSON.parse(item.arguments) : item.arguments;
      const steps = Array.isArray(args?.plan) ? args.plan.filter(step => step && typeof step.step === "string") : [];
      if (steps.length) plans.push({ index, steps });
    } catch {}
  }
  const latest = users.length ? users[users.length - 1] : null;
  const previousTask = previousCheckpointTask(body);
  let task = latest;
  let temporaryUpdate = false;
  if (latest && isTemporaryInterruption(latest.text) && previousTask) {
    task = { index: -1, text: previousTask };
    temporaryUpdate = true;
  } else if (latest && (isContinuationOnlyUserUpdate(latest.text) || isScopeOnlyUpdate(latest.text))) {
    task = [...users.slice(0, -1)].reverse().find(entry => !isContinuationOnlyUserUpdate(entry.text) && !isScopeOnlyUpdate(entry.text)) || null;
  }
  if (!task) {
    if (previousTask) task = { index: -1, text: previousTask };
  }
  if (!task) task = latest;
  const taskTokens = continuityTokens(task?.text);
  let plan = null;
  for (let i = 0; i < plans.length; i++) {
    const candidate = plans[i];
    if (task && task.index >= 0 && candidate.index < task.index) continue;
    const planTokens = continuityTokens(candidate.steps.map(step => step.step).join(" "));
    let overlap = 0;
    for (const token of planTokens) if (taskTokens.has(token)) overlap++;
    const score = i;
    if (!plan || score >= plan.score) plan = { ...candidate, score, overlap };
  }
  const previous = compactionTextMetrics(checkpointSummaryText(messageContentText(
    Array.isArray(body?.input) ? body.input.findLast(isCompactionSummaryItem)?.content : null
  )));
  const cwd = extractEnvironmentCwd(body);
  const saved = task?.index === -1 ? priorProjectState(body) : null;
  const inherited = saved && (!cwd || !saved.cwd || cwd === saved.cwd) ? saved : null;
  const inheritedLimits = inherited?.limits || (task?.index === -1 ? taskLimits(previousTask) : []);
  const limits = new Map(inheritedLimits.map(limit => [limit.operation, limit]));
  for (const user of users.filter(entry => entry.index >= (task?.index ?? 0))) {
    for (const limit of taskLimits(user.text)) limits.set(limit.operation, limit);
  }
  const steps = (plan?.steps || reconcileContinuityPlan(inherited, previous.sections.get("WORK COMPLETED"))?.plan || [])
    .slice(0, 16).map(step => ({ step: memorySanitize(step.step, 1000), status: step.status }));
  const activeStep = steps.find(step => step.status === "in_progress") || steps.find(step => step.status === "pending");
  const latestUpdate = latest && latest.index !== task?.index ? memorySanitize(latest.text, 1600) : "";
  const preservePreviousNext = Boolean(previousTask) && task?.index === -1 && !latestUpdate;
  return {
    task: task ? memorySanitize(task.text, COMPACT_TASK_ANCHOR_MAX_CHARS) : "",
    previousTask: previousTask ? memorySanitize(previousTask, COMPACT_TASK_ANCHOR_MAX_CHARS) : "",
    latestUpdate,
    temporaryUpdate,
    plan: steps,
    activeStep: activeStep?.step || "",
    previousNext: preservePreviousNext
      ? (previous.sections.get("NEXT ACTION") || "").split(/\r?\n#{1,6}[ \t]/, 1)[0].trim()
      : "",
    cwd: cwd || inherited?.cwd || "",
    limits: [...limits.values()],
    progress: projectProgress(items.slice(Math.max(0, task?.index ?? 0)), inherited?.progress),
    completionProof: completionProof(items.slice(Math.max(0, task?.index ?? 0)), inherited?.completionProof),
    referencedPaths: [...new Set([...extractReferencedPaths(body), ...(inherited?.referencedPaths || [])])].slice(0, 10)
  };
}

function compactionContinuityPrompt(continuity) {
  if (!continuity?.task) return "";
  const lines = [
    "AUTHORITATIVE CONTINUITY ANCHOR (proxy-preserved; newer than any older checkpoint):",
    "System/developer/AGENTS/environment envelopes are policy context, never the user's active task.",
    `ACTIVE USER REQUEST: ${continuity.task}`
  ];
  if (!isGenericCompactionNext(continuity.previousNext, continuity.task)) {
    lines.push("Previous concrete resume point follows. Advance it only using evidence from the current window. Preserve the first unfinished operation and avoid repeating completed discovery:", continuity.previousNext);
  }
  if (continuity.latestUpdate) lines.push(`${continuity.temporaryUpdate ? "TEMPORARY INTERRUPTION (complete it once, then resume ACTIVE USER REQUEST; never promote it to the primary task)" : "LATEST USER UPDATE"}: ${continuity.latestUpdate}`);
  for (const limit of continuity.limits || []) lines.push(`USER SCOPE (${limit.operation}): ${limit.text}`);
  if (continuity.plan.length) {
    lines.push("ACTIVE PLAN:");
    for (const step of continuity.plan) lines.push(`- [${step.status || "pending"}] ${memorySanitize(step.step, 1000)}`);
  }
  return lines.join("\n");
}

function reconcileContinuityPlan(continuity, workCompleted) {
  if (!continuity?.plan?.length) return continuity;
  const normalize = value => String(value || "").toLowerCase().replace(/[*_`]/g, "").replace(/\s+/g, " ").trim();
  const lines = String(workCompleted || "").split(/\r?\n/).map(normalize);
  const plan = continuity.plan.map(step => {
    if (step.status === "completed") return step;
    const title = normalize(step.step);
    const completed = title.length >= 16 && lines.some(line =>
      line.includes(title) &&
      /(?:заверш|выполн|закоммич|completed|committed|implemented|verified)/u.test(line) &&
      !/(?:не\s|not\s|pending|failed|провал|отклон|неуда)/u.test(line));
    return completed ? { ...step, status: "completed" } : step;
  });
  const activeStep = plan.find(step => step.status === "in_progress") || plan.find(step => step.status === "pending") || null;
  return { ...continuity, plan, activeStep: activeStep?.step || "" };
}
function isGenericCompactionNext(value, task) {
  const line = String(value || "").trim();
  if (!line || /Молча восстановить состояние|Сверить рабочую директорию|ближайшего незавершённого шага|Сформулировать конкретный следующий шаг/i.test(line)) return true;
  const echo = line.match(/^[-*]?\s*(?:Продолжить решение активной задачи|Сосредоточиться на активной задаче пользователя):\s*([^\n]+)/i)?.[1];
  if (!echo || !task) return false;
  const normalized = echo.replace(/\.\s*Опираться на последние[^\n]*$/i, "").trim();
  return task.startsWith(normalized.replace(/\.$/, "")) || normalized.startsWith(task.slice(0, 100));
}

function enforceCompactionContinuity(text, continuity) {
  const metrics = compactionTextMetrics(text);
  if (!continuity?.task || !isValidCompactionText(text)) return text;
  continuity = reconcileContinuityPlan(continuity, metrics.sections.get("WORK COMPLETED"));
  const generatedTask = metrics.sections.get("CURRENT TASK") || "";
  const safeGeneratedTask = /AGENTS\.md instructions|<INSTRUCTIONS>|<environment_context>|<turn_aborted>/i.test(generatedTask)
    ? ""
    : memorySanitize(generatedTask, 5000);
  const current = [
    `- AUTHORITATIVE ACTIVE USER REQUEST: ${continuity.task}`,
    continuity.latestUpdate ? `- ${continuity.temporaryUpdate ? "TEMPORARY INTERRUPTION: выполнить не более одного раза и вернуться к основной задаче" : "LATEST USER UPDATE"}: ${continuity.latestUpdate}` : "",
    continuity.plan.length ? `- ACTIVE PLAN:\n${continuity.plan.map(step => `  - [${step.status || "pending"}] ${memorySanitize(step.step, 1000)}`).join("\n")}` : "",
    safeGeneratedTask && !safeGeneratedTask.includes(continuity.task) ? `- COMPACTED TASK DETAILS: ${safeGeneratedTask}` : ""
  ].filter(Boolean).join("\n");
  const existingSnapshot = metrics.sections.get("STATE SNAPSHOT") || "";
  const envAdditions = [];
  if (continuity.cwd && !existingSnapshot.includes(continuity.cwd)) {
    envAdditions.push(`- ACTIVE WORKSPACE CWD: ${continuity.cwd}`);
  }
  if (continuity.referencedPaths && continuity.referencedPaths.length) {
    const pathsToAdd = continuity.referencedPaths.filter(p => !existingSnapshot.includes(p)).slice(0, 4);
    if (pathsToAdd.length) {
      envAdditions.push(`- RECENT REFERENCED PATHS: ${pathsToAdd.join(", ")}`);
    }
  }
  const snapshot = [
    existingSnapshot,
    ...envAdditions,
    "- PROXY CONTINUITY GUARD: CURRENT TASK preserves the user request. ACTIVE PLAN is the last recorded plan and may lag behind tool results. Resolve contradictions using successful task-specific evidence; do not repeat completed discovery or assume a pending implementation is finished."
  ].filter(Boolean).join("\n");
  const candidateNext = metrics.sections.get("NEXT ACTION") || "";
  const isGenericNext = isGenericCompactionNext(candidateNext, continuity.task);
  let driftedToPreviousTask = false;
  if (continuity.previousTask && continuity.previousTask !== continuity.task) {
    const taskTokens = continuityTokens(continuity.task);
    const activeTokens = new Set([
      ...taskTokens,
      ...continuityTokens(continuity.activeStep || ""),
      ...continuityTokens(metrics.sections.get("WORK COMPLETED") || "")
    ]);
    const generatedTokens = continuityTokens(generatedTask);
    const genCurrHits = [...generatedTokens].filter(token => taskTokens.has(token)).length;
    const nextTokens = continuityTokens(candidateNext);
    const nextActiveHits = [...nextTokens].filter(token => activeTokens.has(token)).length;
    if (genCurrHits === 0 && nextActiveHits === 0) {
      driftedToPreviousTask = true;
    }
  }
  let next = candidateNext;
  if (isGenericNext || driftedToPreviousTask) {
    if (continuity.activeStep) {
      next = `- Продолжить активный план с шага: ${memorySanitize(continuity.activeStep, 1200)} Не возвращаться к более старой задаче.`;
    } else if (continuity.latestUpdate && !continuity.temporaryUpdate) {
      next = `- Продолжить работу по последнему уточнению пользователя («${memorySanitize(continuity.latestUpdate, 400)}»), опираясь на последние подтверждённые находки из WORK COMPLETED и STATE SNAPSHOT без повторного запуска старого исследования.`;
    } else if (!isGenericCompactionNext(continuity.previousNext, continuity.task)) {
      next = continuity.previousNext;
    } else if (continuity.task) {
      next = `- Сосредоточиться на активной задаче пользователя: ${memorySanitize(continuity.task, 500)}. Опираться на последние подтверждённые находки и не начинать исследование заново.`;
    }
  }
  const sections = new Map(metrics.sections);
  sections.set("CURRENT TASK", current);
  const decisions = (metrics.sections.get("DECISIONS AND CONSTRAINTS") || "").split("\n")
    .filter(line => !/^\s*- USER SCOPE \(/.test(line));
  for (const limit of continuity.limits || []) {
    decisions.push(`- USER SCOPE (${limit.operation}): ${limit.text}. Latest explicit instruction for this operation. Continue other authorized work.`);
  }
  sections.set("DECISIONS AND CONSTRAINTS", decisions.filter(Boolean).join("\n"));
  sections.set("STATE SNAPSHOT", snapshot);
  sections.set("NEXT ACTION", next);
  return ["# CONTEXT CHECKPOINT SUMMARY", ...COMPACTION_REQUIRED_HEADINGS.flatMap(heading => [`## ${heading}`, sections.get(heading)])].join("\n\n");
}

function finalizeCompactionText(candidate, recovery, outputLimitHit, continuity) {
  const base = isValidCompactionText(candidate) && !outputLimitHit
    ? candidate
    : repairCompactionText(candidate, recovery, outputLimitHit);
  return enforceCompactionContinuity(base, continuity);
}

function compactionCandidateText(text) {
  const value = String(text || "").trim();
  return checkpointSummaryText(value) || value;
}

function bestCompactionCandidate(...values) {
  return values.map(compactionCandidateText).filter(Boolean).sort((left, right) => {
    const a = compactionTextMetrics(left);
    const b = compactionTextMetrics(right);
    return Number(isValidCompactionText(right)) - Number(isValidCompactionText(left)) ||
      b.present - a.present || right.length - left.length;
  })[0] || "";
}

function repairCompactionText(text, recovery = "", outputLimitHit = false) {
  const generated = compactionTextMetrics(text);
  const previous = compactionTextMetrics(recovery);
  const fallback = {
    "CURRENT TASK": "- Продолжить последний активный запрос пользователя.",
    "WORK COMPLETED": "- Сверить уже выполненную работу с рабочей директорией и cold memory.",
    "DECISIONS AND CONSTRAINTS": "- Сохранить пользовательские изменения, русский язык и действующие ограничения.",
    "STATE SNAPSHOT": "- Полный transcript до сжатия сохранён в cold memory.",
    "OPEN ISSUES": "- Определить оставшиеся пункты по рабочему состоянию и cold memory.",
    "PARKED TASKS": "- Нет подтверждённых отложенных задач.",
    "NEXT ACTION": "- Сверить рабочую директорию и cold memory, определить ближайший незавершённый шаг и продолжить без повторения завершённой работы."
  };
  const parts = ["# CONTEXT CHECKPOINT SUMMARY"];
  for (const heading of COMPACTION_REQUIRED_HEADINGS) {
    let value = generated.sections.get(heading) || previous.sections.get(heading) || fallback[heading];
    if (heading === "WORK COMPLETED" && generated.sections.has(heading) && previous.sections.has(heading)) {
      const prevWork = previous.sections.get(heading) || "";
      const freshMatch = prevWork.match(/(?:^|\n)(- (?:Последние подтверждённые находки и действия текущей итерации|Подтверждённый прогресс по текущей задаче):[\s\S]*)$/);
      if (freshMatch && !value.includes(freshMatch[1].slice(0, 60))) {
        value = `${value}\n\n${freshMatch[1].trim()}`;
      }
    }
    if (heading === "STATE SNAPSHOT" && value.length > 3600) {
      value = `...[truncated older snapshot]...\n${value.slice(-3400)}`;
    }
    if (heading === "NEXT ACTION" && outputLimitHit) {
      const completeLines = value.split(/\r?\n/).filter(line => /[.!?…。！？)`\]}>]$/.test(line.trim()));
      value = completeLines.length ? completeLines.join("\n") : fallback[heading];
    }
    parts.push(`## ${heading}`, value);
  }
  return parts.join("\n\n");
}

function cleanRecoveryText(text, limit = 4000) {
  return String(text || "")
    .replace(/<[^>]{0,300}>/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, limit);
}

function cleanRecoveryTextPreserveLines(text, limit = 2200) {
  let s = String(text || "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .replace(/<\/?(?:environment_context|turn_aborted|INSTRUCTIONS)[^>]*>/gi, " ")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  if (!limit || s.length <= limit) return s;
  const marker = "\n...[truncated]...\n";
  const avail = Math.max(80, limit - marker.length);
  const head = Math.floor(avail * 0.65);
  const tail = Math.max(20, avail - head);
  return `${safeSlice(s, 0, head).trimEnd()}${marker}${safeSlice(s, -tail).trimStart()}`;
}

function rawToolOutputString(item) {
  if (!item || typeof item !== "object") return "";
  if (typeof item.output === "string") return item.output;
  if (Array.isArray(item.output)) {
    return item.output.map(b => typeof b === "string" ? b : (b?.text || b?.content || "")).filter(Boolean).join("\n");
  }
  try { return JSON.stringify(item.output ?? ""); } catch { return ""; }
}

function setToolOutputTruncated(item, maxChars) {
  if (!item || typeof item !== "object") return;
  const text = rawToolOutputString(item);
  if (!text || text.length <= maxChars) return;
  const head = Math.max(120, Math.floor(maxChars * 0.5));
  const tail = Math.max(120, maxChars - head);
  const compact = `${safeSlice(text, 0, head)}\n...[output truncated for summary]...\n${safeSlice(text, -tail)}`;
  if (typeof item.output === "string") {
    item.output = compact;
  } else if (Array.isArray(item.output)) {
    item.output = [{ type: "input_text", text: compact }];
  }
}

function extractPatchTargets(patchText) {
  const files = [];
  const matches = String(patchText || "").matchAll(/\*\*\*\s+(?:Update|Add|Delete|Move to)\s+File:\s*([^\r\n]+)/g);
  for (const m of matches) {
    const f = m[1].trim();
    if (f && !files.includes(f)) files.push(f);
  }
  return files;
}

function classifyToolOutcome(outputText) {
  const s = String(outputText || "");
  if (!s.trim()) return "unknown";
  const exitMatch = s.match(/Process exited with code\s+(\d+)|Exit code:\s*(\d+)/i);
  if (exitMatch) {
    const code = Number(exitMatch[1] ?? exitMatch[2]);
    return code === 0 ? "ok" : "fail";
  }
  if (/Success\.\s+Updated|patch applied/i.test(s) && !/failed|error:/i.test(s)) return "ok";
  if (/verification failed|failed to|error\[E\d+\]|^\s*error:/im.test(s)) return "fail";
  return "ok";
}

function summarizePatchCall(patchText, maxChars = 700) {
  const files = extractPatchTargets(patchText);
  const hunks = String(patchText || "").split(/\r?\n/)
    .filter(l => /^(?:\*\*\*\s+(?:Update|Add|Delete|Move to)|@@\s)/.test(l))
    .slice(0, 12);
  const base = files.length ? `apply_patch files=[${files.join(", ")}]` : "apply_patch";
  const body = hunks.length ? `${base}\n${hunks.join("\n")}` : `${base}\n${cleanRecoveryTextPreserveLines(patchText, maxChars)}`;
  return cleanRecoveryTextPreserveLines(body, maxChars);
}

function extractRecentProgressSummary(body) {
  const windowItems = compactionHistoryWindow(body);
  const outputByCallId = new Map();
  for (const item of windowItems) {
    if (!item || typeof item !== "object") continue;
    if ((item.type === "function_call_output" || item.type === "custom_tool_call_output") && (item.call_id || item.id)) {
      outputByCallId.set(item.call_id || item.id, rawToolOutputString(item));
    }
  }
  const progressLines = [];
  for (const item of windowItems) {
    if (!item) continue;
    if (item.role === "assistant" && item.content) {
      const clean = cleanRecoveryText(messageContentText(item.content), 420);
      if (clean && !clean.startsWith("# CONTEXT CHECKPOINT") && clean.length > 20) {
        progressLines.push(clean);
      }
    } else if (item.name === "apply_patch" || ((item.type === "custom_tool_call" || item.type === "function_call") && item.name === "apply_patch")) {
      const patch = String(item.input || item.arguments || "");
      const files = extractPatchTargets(patch);
      if (files.length) {
        const out = outputByCallId.get(item.call_id || item.id) || "";
        const status = classifyToolOutcome(out);
        if (status === "fail") progressLines.push(`[НЕУДАЧНЫЙ ПАТЧ] ${files.join(", ")}`);
        else if (status === "ok") progressLines.push(`Применён патч к: ${files.join(", ")}`);
        else progressLines.push(`Вызван apply_patch (результат не подтверждён): ${files.join(", ")}`);
      }
    } else if (item.type === "function_call_output" || item.type === "custom_tool_call_output") {
      const out = rawToolOutputString(item);
      for (const line of out.split(/\r?\n/)) {
        const t = line.trim();
        if (!t) continue;
        if (/^(?:test result:|running \d+ tests?|error\[E\d+\]|\[[^\]]+\s+[0-9a-f]{7,40}\])/i.test(t) ||
            /\b(?:passed|failed|0 errors)\b.*\b(?:passed|failed|warnings)\b/i.test(t)) {
          progressLines.push(cleanRecoveryText(t, 300));
        }
      }
    }
  }
  const deduped = [];
  for (const line of progressLines) {
    if (!deduped.includes(line)) deduped.push(line);
  }
  return deduped.slice(-16);
}

function dynamicCompactionEvidenceBudgetChars(body, tailChars = 8000) {
  const fixedChars = String(body?.instructions || "").length + tailChars;
  const cpt = Math.max(1.8, Math.min(4.0, MODEL_CONTEXT_STATE.charsPerToken || 2.6));
  const fixedTokens = Math.ceil(fixedChars / cpt) + COMPACT_MAX_OUTPUT_TOKENS + 6500;
  const availTokens = Math.max(8000, effectiveNCtx() - fixedTokens);
  // Keep total compaction prompt in the fast ~42k-50k VRAM sweet spot while still fitting full chronological tool evidence.
  return Math.min(62000, Math.max(28000, Math.floor(availTokens * cpt * 0.85)));
}

function extractRecentCompactionEvidence(body, maxChars = 0) {
  const windowItems = compactionHistoryWindow(body);
  if (!windowItems.length) return "";
  const budgetChars = Number.isFinite(Number(maxChars)) && Number(maxChars) > 0
    ? Number(maxChars)
    : dynamicCompactionEvidenceBudgetChars(body);

  // Exclude trailing compaction instruction item if present.
  const effectiveItems = windowItems.filter((it, idx) => {
    if (idx === windowItems.length - 1 && isUserMessageItem(it) && isCompactionInstructionText(messageContentText(it.content))) {
      return false;
    }
    return true;
  });

  // Pair outputs so early digest / patches can know exact outcomes.
  const outputStatusByCallId = new Map();
  let totalToolOutputs = 0;
  let totalReasonings = 0;
  for (const it of effectiveItems) {
    if (!it || typeof it !== "object") continue;
    if (it.type === "reasoning") totalReasonings++;
    if (it.type === "function_call_output" || it.type === "custom_tool_call_output") {
      totalToolOutputs++;
      const cid = it.call_id || it.id;
      if (cid) outputStatusByCallId.set(cid, classifyToolOutcome(rawToolOutputString(it)));
    }
  }

  let outputIdx = 0;
  let reasoningIdx = 0;
  const entries = [];

  for (const item of effectiveItems) {
    if (!item || typeof item !== "object") continue;
    if (item.type === "reasoning") {
      const idxFromEnd = totalReasonings - 1 - reasoningIdx++;
      const raw = reasoningTextFromObject(item);
      if (!raw) continue;
      entries.push({
        kind: "reasoning",
        recent: idxFromEnd < 8,
        raw,
        format: (cap) => cap <= 0 ? "" : `[МЫСЛЬ] ${cleanRecoveryText(raw, cap)}`
      });
      continue;
    }
    if (isUserMessageItem(item)) {
      const raw = messageContentText(item.content).trim();
      if (!raw || isUserControlEnvelope(raw)) continue;
      entries.push({
        kind: "user",
        recent: true,
        raw,
        format: (cap) => `[ПОЛЬЗОВАТЕЛЬ] ${cleanRecoveryTextPreserveLines(raw, cap || 1400)}`
      });
      continue;
    }
    if (item.role === "assistant") {
      const raw = messageContentText(item.content).trim();
      if (!raw || raw.startsWith("# CONTEXT CHECKPOINT")) continue;
      entries.push({
        kind: "assistant",
        recent: true,
        raw,
        format: (cap) => `[АССИСТЕНТ] ${cleanRecoveryTextPreserveLines(raw, cap || 1100)}`
      });
      continue;
    }
    if (item.type === "function_call" || item.type === "custom_tool_call") {
      const cid = item.call_id || item.id || "";
      const raw = String(item.arguments ?? item.input ?? "");
      const status = cid ? (outputStatusByCallId.get(cid) || "pending") : "unknown";
      const isPatch = item.name === "apply_patch";
      const patchFiles = isPatch ? extractPatchTargets(raw) : [];
      entries.push({
        kind: "call",
        name: item.name || "tool",
        callId: cid,
        status,
        patchFiles,
        raw,
        format: (cap) => {
          if (isPatch) {
            return `[ВЫЗОВ apply_patch${cid ? ` ${cid}` : ""} (${status})] ${summarizePatchCall(raw, cap || 700)}`;
          }
          return `[ВЫЗОВ ${item.name || "tool"}${cid ? ` ${cid}` : ""}] ${cleanRecoveryTextPreserveLines(raw, cap || 650)}`;
        }
      });
      continue;
    }
    if (item.type === "function_call_output" || item.type === "custom_tool_call_output") {
      const idxFromEnd = totalToolOutputs - 1 - outputIdx++;
      const isRecent = idxFromEnd < 16;
      const raw = rawToolOutputString(item);
      if (!raw.trim()) continue;
      const cid = item.call_id || item.id || "";
      entries.push({
        kind: "output",
        recent: isRecent,
        raw,
        format: (cap) => {
          const limit = cap || (isRecent ? 2200 : 1000);
          return `[РЕЗУЛЬТАТ${cid ? ` ${cid}` : ""}] ${cleanRecoveryTextPreserveLines(raw, limit)}`;
        }
      });
    }
  }

  // Render pass 1: generous caps, keeping factual calls/outputs prioritized over verbose reasoning.
  let lines = entries.map(e => e.format(e.kind === "reasoning" ? (e.recent ? 520 : 200) : 0)).filter(Boolean);
  let totalChars = lines.reduce((s, l) => s + l.length + 1, 0);

  // Pass 2: if over budget, drop older reasoning and trim recent reasoning before touching ANY tool result!
  if (totalChars > budgetChars) {
    lines = entries.map(e => {
      if (e.kind === "reasoning") return e.recent ? e.format(280) : "";
      return e.format(0);
    }).filter(Boolean);
    totalChars = lines.reduce((s, l) => s + l.length + 1, 0);
  }

  // Pass 3: if STILL over budget, compact older tool outputs (beyond last 16) and drop all reasoning.
  if (totalChars > budgetChars) {
    lines = entries.map(e => {
      if (e.kind === "reasoning") return "";
      if (e.kind === "output" && !e.recent) return e.format(420);
      if (e.kind === "call") return e.format(420);
      return e.format(0);
    }).filter(Boolean);
    totalChars = lines.reduce((s, l) => s + l.length + 1, 0);
  }

  if (totalChars <= budgetChars) return lines.join("\n");

  // Pass 4: take a contiguous newest suffix without gaps, plus a compact factual digest of earlier window steps.
  const digestReserve = 1800;
  const suffixBudget = Math.max(1000, budgetChars - digestReserve);
  const kept = [];
  let used = 0;
  let cutIndex = entries.length;
  for (let i = entries.length - 1; i >= 0; i--) {
    const e = entries[i];
    if (e.kind === "reasoning") continue;
    const text = e.format(e.kind === "output" && !e.recent ? 420 : (e.kind === "output" ? 1600 : 500));
    if (!text) continue;
    if (used + text.length + 1 > suffixBudget && kept.length > 0) break;
    kept.unshift(text);
    used += text.length + 1;
    cutIndex = i;
  }

  const earlyNotes = [];
  for (let i = 0; i < cutIndex; i++) {
    const e = entries[i];
    if (e.kind === "call" && e.patchFiles?.length) {
      earlyNotes.push(`- [${e.status}] apply_patch: ${e.patchFiles.join(", ")}`);
    } else if (e.kind === "user") {
      earlyNotes.push(`- Пользователь: ${cleanRecoveryText(e.raw, 180)}`);
    }
  }
  const digest = earlyNotes.length
    ? `[ДАЙДЖЕСТ РАННЕЙ ЧАСТИ ОКНА]:\n${earlyNotes.slice(0, 24).join("\n")}\n\n`
    : "";
  return `${digest}${kept.join("\n")}`.slice(-budgetChars);
}

function buildCompactionRecoverySummary(body, continuity = buildCompactionContinuity(body)) {
  const items = Array.isArray(body?.input) ? body.input : [];
  let previous = "";
  for (let i = items.length - 1; i >= 0; i--) {
    const text = messageContentText(items[i]?.content);
    const match = text.match(/^#{0,6}\s*CONTEXT CHECKPOINT SUMMARY\b/m);
    if (!match) continue;
    const prior = text.slice(match.index).trim();
    const repaired = repairCompactionText(prior);
    if (isValidCompactionText(repaired)) {
      previous = repaired;
      break;
    }
  }
  const old = compactionTextMetrics(previous);
  const task = continuity.task || old.sections.get("CURRENT TASK") || "Продолжить последний активный запрос пользователя, сверившись с рабочей директорией и сохранённым transcript.";
  const recent = items.slice(-24).map(item => {
    if (!item || typeof item !== "object" || item.type === "reasoning") return "";
    if (item.type === "function_call") return `Вызван ${item.name || "tool"}: ${cleanRecoveryText(item.arguments, 500)}`;
    if (item.type === "function_call_output" || item.type === "custom_tool_call_output") {
      const value = typeof item.output === "string" ? item.output : JSON.stringify(item.output ?? "");
      return `Результат инструмента: ${cleanRecoveryText(value, 500)}`;
    }
    const text = messageContentText(item.content);
    if (!text || isUserControlEnvelope(text)) return "";
    return `${item.role || item.type || "item"}: ${cleanRecoveryText(text, 500)}`;
  }).filter(Boolean).slice(-12);
  const snapshot = recent.length ? recent.map(value => `- ${value}`).join("\n") : "- Свежий хвост истории отсутствует; использовать cold memory и состояние рабочей директории.";
  const recentProgress = extractRecentProgressSummary(body);
  const oldWork = old.sections.get("WORK COMPLETED") || "";
  let workCompletedText = oldWork || "- Выполненные шаги необходимо подтвердить по свежему хвосту истории, Git и cold memory.";
  if (recentProgress.length) {
    const isNewTask = continuity.task && old.sections.get("CURRENT TASK") && 
      !old.sections.get("CURRENT TASK").toLowerCase().includes(continuity.task.slice(0, 30).toLowerCase());
    const freshSection = [
      isNewTask ? "- Подтверждённый прогресс по текущей задаче:" : "- Последние подтверждённые находки и действия текущей итерации:",
      ...recentProgress.map(line => `  - ${line}`)
    ].join("\n");
    workCompletedText = isNewTask && oldWork 
      ? `${freshSection}\n\n- Предыдущая выполненная работа:\n${oldWork}` 
      : `${workCompletedText}\n\n${freshSection}`;
  }
  const summary = [
    "# CONTEXT CHECKPOINT SUMMARY",
    "",
    "## CURRENT TASK",
    `- ${task}`,
    "",
    "## WORK COMPLETED",
    workCompletedText,
    "",
    "## DECISIONS AND CONSTRAINTS",
    "- Отвечать пользователю на русском языке.",
    "- Не выводить внутренние рассуждения и не имитировать вызовы инструментов текстом.",
    "- Сохранить пользовательские изменения и проверить состояние файлов перед продолжением.",
    "",
    "## STATE SNAPSHOT",
    "- Модель не вернула валидный свежий checkpoint; прокси сформировал восстановительный fallback и не переиспользовал старое резюме без пометки.",
    snapshot,
    "- Полный transcript до сжатия сохранён прокси как cold memory.",
    "",
    "## OPEN ISSUES",
    "- Перед продолжением подтвердить последний завершённый шаг по свежему хвосту, рабочей директории и при необходимости cold memory.",
    "",
    "## PARKED TASKS",
    "- Нет задач, которые следует считать отменёнными.",
    "",
    "## NEXT ACTION",
    "- Молча восстановить состояние последней задачи, затем продолжить её с ближайшего незавершённого шага."
  ].join("\n");
  return enforceCompactionContinuity(summary, continuity);
}

function prepareFastCompactionBody(body, continuity, options = {}) {
  if (!body || !Array.isArray(body.input) || body.input.length < 4) return;
  const estTokens = estimateTokensForBody(body);
  if (estTokens < 4000) return;

  const baselineSummary = options.recoverySummary || buildCompactionRecoverySummary(body, continuity);
  const cleanBaseline = baselineSummary
    .replace(/- Модель не вернула валидный свежий checkpoint[^\n]*\n?/g, "");
  const items = body.input;
  const lastItem = items[items.length - 1];

  const tail = [];
  for (let i = items.length - 2; i >= 0 && tail.length < 8; i--) {
    const it = clone(items[i]);
    if (!it || it.type === "reasoning") continue;
    if (it.type === "function_call_output" || it.type === "custom_tool_call_output") {
      setToolOutputTruncated(it, 1600);
    }
    tail.unshift(it);
  }
  // Never start tail with an orphan tool output missing its matching call item.
  while (tail.length && (tail[0].type === "function_call_output" || tail[0].type === "custom_tool_call_output")) {
    tail.shift();
  }

  const tailChars = tail.reduce((sum, it) => sum + JSON.stringify(it).length, 0);
  const evidenceBudget = dynamicCompactionEvidenceBudgetChars(body, tailChars + cleanBaseline.length);
  const recentEvidence = options.recentEvidence
    ? (options.recentEvidence.length > evidenceBudget ? options.recentEvidence.slice(-evidenceBudget) : options.recentEvidence)
    : extractRecentCompactionEvidence(body, evidenceBudget);

  const factMessage = {
    role: "user",
    content: `[СТРУКТУРИРОВАННАЯ ВЫЖИМКА ПРЕДЫДУЩЕЙ ЧАСТИ ДИАЛОГА]:\n${cleanBaseline}${recentEvidence ? `\n\n[ХРОНОЛОГИЧЕСКИЕ ДАННЫЕ И РЕЗУЛЬТАТЫ ИНСТРУМЕНТОВ ТЕКУЩЕГО ОКНА]:\nСчитай шаг выполненным ТОЛЬКО при наличии подтверждающего [РЕЗУЛЬТАТ]; при противоречиях верь более позднему выводу инструмента.\n${recentEvidence}` : ""}\n\nНиже приведены последние действия перед сжатием:`
  };

  body.input = [factMessage, ...tail, lastItem];
  diag(`FAST_COMPACTION_INPUT compressed_from=${estTokens} to~=${estimateTokensForBody(body)} items=${body.input.length} evidence_chars=${recentEvidence.length}`);
}

function approxTextTokens(text) {
  if (typeof text !== "string" || !text) return 0;
  // Conservative tokenizer-free estimate for mixed English/code/Russian text.
  return Math.max(1, Math.ceil(text.length / 3));
}

function isUserMessageItem(item) {
  return !!item && typeof item === "object" && String(item.role || "").toLowerCase() === "user";
}

function isCompactionSummaryItem(item) {
  if (!isUserMessageItem(item)) return false;
  const text = messageContentText(item.content).trimStart();
  return COMPACT_SUMMARY_PREFIXES.some(prefix => text.startsWith(prefix));
}

function prunePostCompactionUserHistory(body, oldUserTokenLimit = POST_COMPACT_OLD_USER_TOKEN_LIMIT) {
  if (!body || typeof body !== "object" || !Array.isArray(body.input)) {
    return { foundSummary: false, removed: 0, keptOld: 0, keptCurrent: 0, beforeTokens: 0, afterTokens: 0 };
  }

  let summaryIndex = -1;
  for (let i = body.input.length - 1; i >= 0; i--) {
    if (isCompactionSummaryItem(body.input[i])) {
      summaryIndex = i;
      break;
    }
  }
  if (summaryIndex < 0) {
    return { foundSummary: false, removed: 0, keptOld: 0, keptCurrent: 0, beforeTokens: 0, afterTokens: 0 };
  }

  // Codex deliberately re-injects canonical initial/world context around a
  // mid-turn compaction. Never slice the whole prefix: only prune retained
  // historical *real user* messages. Keep the newest real user message
  // unconditionally because it is the live task/goal the summary must serve.
  const realUser = [];
  for (let i = 0; i < summaryIndex; i++) {
    const item = body.input[i];
    if (!isUserMessageItem(item) || isCompactionSummaryItem(item)) continue;
    realUser.push({ index: i, tokens: approxTextTokens(messageContentText(item.content)) });
  }

  const current = realUser.length ? realUser[realUser.length - 1] : null;
  const older = current ? realUser.slice(0, -1) : [];
  const beforeTokens = realUser.reduce((n, x) => n + x.tokens, 0);

  const keep = new Set();
  if (current) keep.add(current.index);

  let remaining = oldUserTokenLimit;
  let keptOldTokens = 0;
  for (let i = older.length - 1; i >= 0 && remaining > 0; i--) {
    const e = older[i];
    if (e.tokens <= remaining) {
      keep.add(e.index);
      remaining -= e.tokens;
      keptOldTokens += e.tokens;
    }
  }

  const remove = new Set(older.filter(e => !keep.has(e.index)).map(e => e.index));
  body.input = body.input.filter((_, index) => !remove.has(index));

  return {
    foundSummary: true,
    removed: remove.size,
    keptOld: older.length - remove.size,
    keptCurrent: current ? 1 : 0,
    currentTokens: current?.tokens || 0,
    beforeTokens,
    afterTokens: keptOldTokens + (current?.tokens || 0),
    summaryIndex,
    limit: oldUserTokenLimit
  };
}

function prunePreCompactionHistory(body) {
  if (!body || typeof body !== "object" || !Array.isArray(body.input)) {
    return { foundSummary: false, removed: 0 };
  }
  let summaryIndex = -1;
  for (let i = body.input.length - 1; i >= 0; i--) {
    if (isCompactionSummaryItem(body.input[i])) {
      summaryIndex = i;
      break;
    }
  }
  if (summaryIndex <= 0) return { foundSummary: summaryIndex === 0, removed: 0 };
  const preservedInstructions = [];
  for (const item of body.input.slice(0, summaryIndex)) {
    const role = String(item?.role || "").toLowerCase();
    const text = messageContentText(item?.content);
    if ((role === "system" || role === "developer" || isAgentsInstructionEnvelope(text)) && text) {
      preservedInstructions.push(text);
    } else if (text) {
      const envMatch = text.match(/<environment_context>[\s\S]*?<\/environment_context>/i);
      if (envMatch && !preservedInstructions.some(p => p.includes(envMatch[0]))) {
        preservedInstructions.push(envMatch[0]);
      }
      const collabMatch = text.match(/<collaboration_mode>[\s\S]*?<\/collaboration_mode>/i);
      if (collabMatch && !preservedInstructions.some(p => p.includes(collabMatch[0]))) {
        preservedInstructions.push(collabMatch[0]);
      }
    }
  }
  if (preservedInstructions.length) {
    const current = String(body.instructions || "").trim();
    const additions = preservedInstructions.filter(text => !current.includes(text));
    if (additions.length) body.instructions = [current, ...additions].filter(Boolean).join("\n\n");
  }
  const removed = summaryIndex;
  const summaryItem = body.input[summaryIndex];
  const summaryText = messageContentText(summaryItem?.content);
  let preservedUserItem = null;
  if (!/AUTHORITATIVE ACTIVE USER REQUEST:/i.test(summaryText)) {
    for (let i = summaryIndex - 1; i >= 0; i--) {
      const item = body.input[i];
      if (!isUserMessageItem(item) || isCompactionSummaryItem(item)) continue;
      const t = messageContentText(item.content).trim();
      if (t && !isUserControlEnvelope(t)) {
        preservedUserItem = item;
        break;
      }
    }
  }
  body.input = preservedUserItem ? [preservedUserItem, ...body.input.slice(summaryIndex)] : body.input.slice(summaryIndex);
  return { foundSummary: true, removed: preservedUserItem ? Math.max(0, removed - 1) : removed };
}

function prunePostCompactionToolOutputs(body, maxChars = POST_COMPACT_TOOL_OUTPUT_MAX_CHARS, keepRecent = POST_COMPACT_TOOL_OUTPUT_KEEP_RECENT) {
  if (!body || typeof body !== "object" || !Array.isArray(body.input) || !body.input.some(isCompactionSummaryItem)) {
    return { foundSummary: false, truncated: 0, beforeChars: 0, afterChars: 0 };
  }
  const estimatedChars = estimateRequestChars(body);
  const estimatedTokens = Math.ceil(estimatedChars / Math.max(1.1, Math.min(5.0, MODEL_CONTEXT_STATE.charsPerToken || 2.8)));
  const dynamicTrigger = Math.floor(effectiveNCtx() * 0.88);
  const pruneTrigger = SELFTEST_MODE ? 1000 : Math.min(POST_COMPACT_PRUNE_TRIGGER_TOKENS, dynamicTrigger);
  if (estimatedTokens < pruneTrigger) {
    return { foundSummary: true, truncated: 0, beforeChars: 0, afterChars: 0, estimatedTokens, deferred: true };
  }
  const effectiveMaxChars = maxChars || 4000;
  const effectiveSourceMaxChars = POST_COMPACT_SOURCE_OUTPUT_MAX_CHARS || 12000;
  const effectiveSourceTotalChars = POST_COMPACT_SOURCE_TOTAL_CHARS || 60000;
  const outputs = [];
  const sourceCall = index => {
    const output = body.input[index];
    const callId = output?.call_id || output?.item_id;
    const call = body.input.slice(0, index).reverse().find(item =>
      item && (item.type === "function_call" || item.type === "custom_tool_call") &&
      (!callId || item.call_id === callId || item.id === callId));
    const text = call ? JSON.stringify(call) : "";
    return /get_code_snippet|search_graph|trace_path|query_graph|read_file|readfile|get-content|cat\s|sed\s|head\s|tail\s|\btype\s+[^-]/i.test(text);
  };
  for (let index = 0; index < body.input.length; index++) {
    const item = body.input[index];
    if (!item || !["function_call_output", "custom_tool_call_output"].includes(item.type)) continue;
    if (Array.isArray(item.output)) {
      item.output = item.output.map(block => {
        if (!block) return "";
        if (typeof block === "string") return block;
        if (typeof block === "object") {
          if (block.type === "input_image" || block.type === "image_url" || block.image_url) {
            return `[Image attached: ${block.type || "image"}]`;
          }
          if (typeof block.text === "string") return block.text;
          if (typeof block.content === "string") return block.content;
          try { return JSON.stringify(block); } catch { return ""; }
        }
        return String(block);
      }).join("\n");
    }
    if (typeof item.output === "string") {
      item.output = foldLargeBase64Text(item.output);
    }
    if (typeof item.output !== "string") continue;
    outputs.push({ index, chars: item.output.length, source: sourceCall(index) });
  }
  if (!ENABLE_POST_COMPACT_TOOL_PRUNE && !SELFTEST_MODE && estimatedTokens < Math.floor(effectiveNCtx() * 0.90)) {
    return { foundSummary: true, truncated: 0, beforeChars: 0, afterChars: 0, estimatedTokens, deferred: true, retainedSourceChars: 0, retainedToolChars: 0 };
  }
  const protectedIndexes = new Set(outputs.slice(-keepRecent).map(item => item.index));
  const totalLimit = effectiveMaxChars * 8;
  const retained = { source: 0, ordinary: 0 };
  let truncated = 0;
  const beforeChars = outputs.reduce((sum, entry) => sum + entry.chars, 0);
  let afterChars = 0;
  for (const entry of [...outputs].reverse()) {
    const item = body.input[entry.index];
    if (protectedIndexes.has(entry.index)) {
      const maxRecentChars = Math.max(effectiveMaxChars * 4, 24000);
      if (item.output.length > maxRecentChars) {
        const digest = crypto.createHash("sha256").update(item.output).digest("hex").slice(0, 16);
        const marker = `\n...[RECENT TOOL OUTPUT OVERSIZED TRUNCATED sha256=${digest} original_chars=${item.output.length}]...\n`;
        const available = Math.max(0, maxRecentChars - marker.length);
        const head = Math.floor(available * 0.75);
        const tail = available - head > 0 ? safeSlice(item.output, -(available - head)) : "";
        item.output = safeSlice(item.output, 0, head) + marker + tail;
        truncated++;
      }
      afterChars += item.output.length;
      continue;
    }
    const bucket = entry.source ? "source" : "ordinary";
    const entryLimit = entry.source ? effectiveSourceMaxChars : effectiveMaxChars;
    const entryTotal = entry.source ? effectiveSourceTotalChars : totalLimit;
    const remaining = Math.max(0, entryTotal - retained[bucket]);
    if (entry.chars > entryLimit || entry.chars > remaining) {
      const digest = crypto.createHash("sha256").update(item.output).digest("hex").slice(0, 16);
      const marker = `\n...[POST-COMPACTION ${entry.source ? "SOURCE" : "TOOL"} OUTPUT TRUNCATED sha256=${digest} original_chars=${entry.chars}; do not repeat the call solely because this payload was compacted]...\n`;
      const available = Math.max(0, Math.min(entryLimit, remaining) - marker.length);
      const head = Math.floor(available * 0.75);
      const tail = available - head > 0 ? safeSlice(item.output, -(available - head)) : "";
      item.output = safeSlice(item.output, 0, head) + marker + tail;
      truncated++;
    }
    retained[bucket] += item.output.length;
    afterChars += item.output.length;
  }
  return { foundSummary: true, truncated, beforeChars, afterChars, estimatedTokens, retainedSourceChars: retained.source, retainedToolChars: retained.ordinary };
}

function appendPostCompactContinuationRule(body, requestMeta) {
  if (!body || typeof body !== "object" || !Array.isArray(body.input) || !body.input.some(isCompactionSummaryItem)) return false;
  const marker = "CRITICAL POST-COMPACTION CONTINUATION PROTOCOL:";
  const rule = `${marker}
- The CONTEXT CHECKPOINT SUMMARY is the authoritative baseline at the moment it was created. Any real user message after that checkpoint overrides or updates it and has higher priority.
- Treat an item in WORK COMPLETED as finished when its recorded edit, result, test, or commit evidence supports it; never redo supported completed work.
- WORK COMPLETED can contain investigation, failed attempts and older tasks. Only explicit successful evidence for the same task establishes completion. A matching commit number alone is not evidence. If the recorded plan is stale, use the latest successful results and NEXT ACTION; update the plan without repeating completed discovery.
- DO NOT re-diagnose, re-analyze, or re-verify supported finished items unless the checkpoint marks them uncertain or the external state changed.
- Files, functions, architecture, and tool results documented under WORK COMPLETED or STATE SNAPSHOT are already known. Do not reread entire files or repeat broad discovery after compaction; inspect only a precise missing range required for the next edit.
- Scope destructive actions literally: removing a project/index mentioned together with an MCP means removing its MCP record only. Never delete filesystem files or directories unless the user explicitly requests filesystem deletion.
- DO NOT start from scratch with general greetings or exploratory inspections (e.g. "Понял ситуацию, проведу диагностику").
- Before the first post-compaction action, use the checkpoint CURRENT TASK/WORK COMPLETED/NEXT ACTION and the injected EPISODIC KNOWLEDGE; do not rediscover the whole task or repeatedly query the memory store.
- Start the first unfinished action. Use Codebase Memory when that action actually needs source discovery. When locations are already recorded, inspect only the exact lines needed for the current edit.
- If the same file, symbol, command, or MCP query was already executed and produced no new result, do not repeat it; choose a different targeted check or report the concrete blocker.
- WINDOWS POWERSHELL / EXEC_COMMAND WARNING:
  In Windows PowerShell 5.1 use separate commands or semicolons. The && shell operator is unsupported.
  \`exec_command\` runs directly in Windows PowerShell. NEVER nest \`powershell -NoProfile -Command "..."\` with double quotes around \`$_\` or scriptblocks (e.g. \`Where-Object {\$_.ProcessName}\`), because the outer shell strips \`$_\`, causing parser errors. Run PowerShell cmdlets directly (e.g. \`Get-Process | Where-Object {\$_.ProcessName -match 'victory'}\`), use single quotes for scriptblocks, or write helper commands to a \`.ps1\` file.
- ABSOLUTE PATHS ONLY:
  All workspace files, scripts, logs, and executables exist at the full absolute paths recorded in STATE SNAPSHOT and WORK COMPLETED. Never guess relative paths or run blind recursive searches across user profile directories.
- Continue from NEXT ACTION when consistent with the latest user request and tool results. Resolve contradictions with a targeted check, never a full restart of discovery. Reply to the user in Russian, including progress messages. Tool names and code remain unchanged.`;
  const instructions = String(body.instructions || "").trim();
  if (instructions.includes(marker)) return false;
  body.instructions = instructions ? `${instructions}\n\n${rule}` : rule;
  const checkpointIndex = body.input.findLastIndex(isCompactionSummaryItem);
  const checkpoint = body.input[checkpointIndex];
  const metrics = compactionTextMetrics(checkpointSummaryText(messageContentText(checkpoint.content)));
  const completed = metrics.sections.get("WORK COMPLETED") || "";
  const next = metrics.sections.get("NEXT ACTION") || "";
  const reviewedDiffs = completed.split(/\r?\n/)
    .filter(line => /(?:полный|полностью|\b(?:full|entire)\b)/iu.test(line) &&
      /(?:diff|дифф)/iu.test(line) && /(?:прочитан|изучен|reviewed|read)/iu.test(line) &&
      !/(?:не\s+(?:прочитан|изучен)|(?:not|partially)\s+(?:reviewed|read)|частично)/iu.test(line))
    .flatMap(line => line.match(/[\w.-]+\.diff\b/gi) || []);
  const task = previousCheckpointTask({ input: [checkpoint] });
  if (reviewedDiffs.length && !isGenericCompactionNext(next, task)) {
    const firstStep = next.split(/\r?\n/).slice(0, 2).join("\n");
    const artifacts = [...new Set(reviewedDiffs)].slice(0, 6).join(", ");
    const resume = `\n\n[PROXY RESUME DIRECTIVE]\nThe complete review of ${artifacts} is recorded under WORK COMPLETED. Skip the diff overview, line count, and sequential rereading from its start. The next tool call should directly prepare or perform the first unfinished operation below. For an edit, inspect the precise destination symbol or line range needed now. Read an exact diff hunk only if an identified implementation detail is missing. Follow any newer user instruction first.\n${safeSlice(firstStep, 0, 1100)}`;
    if (typeof checkpoint.content === "string") checkpoint.content += resume;
    else if (Array.isArray(checkpoint.content)) checkpoint.content.push({ type: "input_text", text: resume });
    const userUpdatedTask = body.input.slice(checkpointIndex + 1).some(item =>
      isUserMessageItem(item) && !isUserControlEnvelope(messageContentText(item.content)));
    if (requestMeta && !userUpdatedTask) requestMeta.reviewedDiffs = reviewedDiffs;
  }
  return true;
}

function isRepeatedDiffRead(args, reviewedDiffs) {
  let cmd;
  try { cmd = JSON.parse(args)?.cmd; } catch { return false; }
  if (typeof cmd !== "string" || !Array.isArray(reviewedDiffs) || !reviewedDiffs.length) return false;
  if (!/\b(?:Get-Content|Select-String|Measure-Object|findstr|rg|grep|cat|type|head|tail)\b/i.test(cmd)) return false;
  if (!reviewedDiffs.some(name => cmd.toLowerCase().includes(name.toLowerCase()))) return false;
  // Allow targeted pattern searches inside a reviewed diff (e.g. Select-String, rg, findstr, grep with a real pattern)
  if (/\b(?:Select-String|rg|grep|findstr)\b/i.test(cmd)) {
    const patternArg = cmd.match(/(?:-Pattern|-e|--regexp)\s+['"]?([^'"\s]+)['"]?/i)?.[1] || "";
    const isWildcardAll = /^(\.\*|\.\+|\*|all|\.|"")$/i.test(patternArg.trim());
    if (!isWildcardAll && !/\bGet-Content\b(?![^\r\n]*-(?:TotalCount|First|Tail|Skip))/i.test(cmd)) {
      return false;
    }
  }
  // Allow bounded slices (e.g. -TotalCount 15 to inspect a header, or -Skip N -First 40)
  const boundedCount = Number(
    cmd.match(/-(?:TotalCount|First|Tail)\s+(\d+)/i)?.[1] ||
    cmd.match(/\b(?:head|tail)\s+(?:-n\s*|-?)(\d+)/i)?.[1] ||
    0
  );
  if (boundedCount > 0 && boundedCount <= 60) return false;
  const skip = Number(cmd.match(/-Skip\s+(\d+)/i)?.[1] || 0);
  if (skip > 0 && boundedCount > 0 && boundedCount <= 80) return false;
  return true;
}

function commandAvailableOnPath(name) {
  const directories = String(process.env.PATH || "").split(path.delimiter).filter(Boolean);
  const extensions = process.platform === "win32"
    ? String(process.env.PATHEXT || ".COM;.EXE;.BAT;.CMD").split(";").filter(Boolean)
    : [""];
  for (const directory of directories) {
    for (const extension of extensions) {
      const candidate = path.join(directory, process.platform === "win32" ? `${name}${extension.toLowerCase()}` : name);
      if (fs.existsSync(candidate)) return true;
      if (process.platform === "win32" && fs.existsSync(path.join(directory, `${name}${extension.toUpperCase()}`))) return true;
    }
  }
  return false;
}

const LOCAL_CLI_CANDIDATES = ["rg", "git", "node", "npm", "npx", "python", "py", "powershell", "pwsh", "curl", "ssh", "scp", "docker", "cmake", "dotnet", "java", "go", "rustc", "cargo", "ffmpeg", "magick", "sqlite3", "gh"];
const LOCAL_CLI_AVAILABLE = LOCAL_CLI_CANDIDATES.filter(commandAvailableOnPath);

function appendCapabilityGuidance(body) {
  if (!body || typeof body !== "object") return false;
  const marker = "LOCAL CAPABILITY DISCOVERY PROTOCOL:";
  const instructions = String(body.instructions || "").trim();
  if (instructions.includes(marker)) return false;
  const available = LOCAL_CLI_AVAILABLE.length ? LOCAL_CLI_AVAILABLE.join(", ") : "not pre-detected; inspect PATH on demand";
  const rule = `${marker}
- The dedicated callable Codex/MCP tools attached to this request are the authoritative available tool set; use a matching tool before shell substitutes.
- list_mcp_resources and list_mcp_resource_templates enumerate resources, not callable MCP tools. Never use an empty resource list as evidence that a callable MCP namespace is unavailable.
- PATH baseline detected at proxy startup: ${available}.
- Before creating a helper script or downloading software for search, reading, inspection, conversion, or diagnostics, check existing software with Get-Command/where.exe on Windows or command -v on Unix.
- SOURCE DISCOVERY GATE: when a code graph MCP namespace is attached and the request concerns source-code definitions, implementations, callers, dependencies, architecture, or locating a code symbol, the first discovery call MUST be a matching graph MCP tool (search_graph, trace_path, get_code_snippet, query_graph, or get_architecture). Do not use rg, Get-Content, cat, or an ad-hoc reader before that graph call. Use rg -n, rg --files, or native file reading only for exact literals, non-code files, or after the graph call returned no sufficient result; state that fallback reason briefly. After compaction, trust the checkpoint's completed work and use the graph first for only the missing symbol or range instead of reopening whole source files. Never claim graph MCP is unavailable without attempting its attached callable tool. Do not create ad-hoc grep/read helper scripts.
- If graph freshness metadata or a source check shows that the current workspace index is stale, use the attached refresh tool for that exact workspace and retry the relevant graph query once if further graph exploration is needed and the user's scope permits refreshing. If refreshing is unavailable, forbidden, or fails, inspect the necessary source directly. Stop discovery once the requested relationship is supported.
- INLINED BINARY ASSETS / BASE64: Files or tool outputs may contain inlined binary assets folded as [BASE64_DATA_OMITTED: ... hint: binary asset inlined on disk; keep intact or use scripts]. Never attempt to generate or modify massive base64 strings by hand. To edit around inlined assets, use standard patches. If you need to update or replace an asset, extract it to a separate file (e.g. in assets/) or use a script.
- Full access permits task-scoped discovery and installation, but does not imply that every installed GUI program is pre-enumerated. Discover additional software only when the task needs it.`;
  const skills = getLocalSkillCatalog();
  const task = body.input?.findLast?.(item => isUserMessageItem(item) && !isCompactionSummaryItem(item));
  const skillHint = task && !isCompactionRequest(body) ? findSkillHint(skills, messageContentText(task.content)) : "";
  const evidenceRule = [
    "EVIDENCE AND SKILL ROUTING:",
    skillHint && `Matched local skill: ${skillHint}. Read that exact SKILL.md as the first tool call. If its content is already present in this task, follow it directly.`,
    "When the user names an installed skill, or its description clearly matches a specialized task, read its SKILL.md before the first task action or source edit. Existing MCP tools provide capabilities and may be used together with the skill. Load only relevant skills. The following entries are catalog metadata.",
    skills,
    "For an unfamiliar fact, API, flag, or version, first inspect repository evidence and the installed version, then use Context7 or official documentation when applicable. For runtime failures use logs or a safe diagnostic. Never invent APIs, tool arguments, results, or project state. If evidence is insufficient, label the inference or report the concrete blocker.",
    "Keep claims within the evidence: a reference for one API version does not establish historical behavior, internals, or support across versions. Say what the checked source establishes and stop there. A proposed call, plan step, or generic success message is not proof of a specific commit, test run, or edit. Claim each operation only when its matching result supports it.",
    "After each tool result, identify which requested fact is still unresolved. If none are unresolved in a read-only task, give the answer now. Do not reread equivalent output through a different command merely to confirm it again.",
    "For an API-existence question with a reference result, answer yes or no within the checked scope and name the documented replacement if present. Omit implementation details not shown by the reference.",
    "For a missing capability, check attached tools, project scripts, local skills and installed programs. Search for an external skill or download a tool only when needed and within the user's authorized scope. For routine work use the tools already available. Once the requested conclusion is supported, finish the audit."
  ].filter(Boolean).join("\n");
  body.instructions = [instructions, rule, evidenceRule].filter(Boolean).join("\n\n");
  return true;
}

function routeApiExistenceQuestion(body) {
  if (!Array.isArray(body.input) || !Array.isArray(body.tools) ||
      (body.tool_choice != null && body.tool_choice !== "auto") || isCompactionRequest(body)) return false;
  const index = body.input.findLastIndex(item => isUserMessageItem(item) && !isUserControlEnvelope(messageContentText(item.content)));
  if (index < 0 || body.input.slice(0, index).some(item =>
    isUserMessageItem(item) && (!isUserControlEnvelope(messageContentText(item.content)) || isCompactionSummaryItem(item))) ||
    body.input.slice(index + 1).some(item => /^(?:custom_tool_call|function_call)(?:_output)?$/.test(item?.type))) return false;
  const question = messageContentText(body.input[index].content).trim();
  if (!/^(?:есть\s+ли|существует\s+ли|does\b|is\s+there\b)[^\n?]{0,180}(?:метод|функци|method|function|api)[^\n?]{1,120}\?$/iu.test(question) ||
      /(?:не\s+(?:ищи|проверяй|открывай)|без\s+(?:поиска|интернета|документации)|without\s+(?:search|browsing)|do not\s+(?:browse|look\s+up|search\s+(?:online|the\s+(?:web|internet))|use\s+(?:context7|documentation)(?!\s+for:)))/iu.test(`${question}\n${body.instructions || ""}`)) return false;
  const candidates = body.tools.filter(tool => tool?.type === "function" && (
    /^(?:query_docs|resolve_library_id)$/i.test(tool.name) || /context7.*(?:query_docs|resolve_library_id)$/i.test(tool.name)
  ));
  const docs = candidates.find(tool => /context7.*resolve_library_id$/i.test(tool.name)) ||
    candidates.find(tool => /query_docs$/i.test(tool.name));
  if (!docs) return false;
  body.tool_choice = { type: "function", name: docs.name };
  return true;
}

function normalizeInstructionMessages(body) {
  if (!body || typeof body !== "object" || !Array.isArray(body.input)) {
    return { moved: 0, roles: [] };
  }

  const originalInstructions = typeof body.instructions === "string"
    ? body.instructions.trim()
    : "";
  const pieces = [];
  const seen = new Set();

  function addPiece(text) {
    const t = typeof text === "string" ? text.trim() : "";
    if (!t || seen.has(t)) return;
    seen.add(t);
    pieces.push(t);
  }

  addPiece(originalInstructions);

  const kept = [];
  const roles = [];
  let moved = 0;

  for (const item of body.input) {
    const role = item && typeof item === "object" && typeof item.role === "string"
      ? item.role.toLowerCase()
      : "";
    const text = messageContentText(item?.content);

    if (role === "system" || role === "developer" || (role === "user" && isAgentsInstructionEnvelope(text))) {
      moved += 1;
      roles.push(role === "user" ? "user:agents" : role);
      addPiece(text);
      continue;
    }

    kept.push(item);
  }

  if (moved) {
    body.input = kept;
    body.instructions = pieces.join("\n\n");
  }

  return { moved, roles };
}

function loadGlobalAgentsMarkdown() {
  const candidates = [
    process.env.CODEX_HOME ? path.join(process.env.CODEX_HOME, "AGENTS.md") : null,
    path.join(__dirname, "AGENTS.md"),
    os.homedir() ? path.join(os.homedir(), ".codex", "AGENTS.md") : null
  ].filter(Boolean);

  for (const candidate of candidates) {
    try {
      if (fs.existsSync(candidate)) {
        const text = fs.readFileSync(candidate, "utf8").trim();
        if (text) return text;
      }
    } catch {}
  }
  return "";
}

let cachedGlobalAgents = null;
let lastAgentsCheck = 0;
function getGlobalAgentsInstructions() {
  const now = Date.now();
  if (cachedGlobalAgents === null || (now - lastAgentsCheck) > 5000) {
    cachedGlobalAgents = loadGlobalAgentsMarkdown();
    lastAgentsCheck = now;
  }
  return cachedGlobalAgents;
}

function ensureGlobalAgentsInstructions(body) {
  if (!body || typeof body !== "object") return false;
  const current = typeof body.instructions === "string" ? body.instructions : "";
  if (isAgentsInstructionEnvelope(current) || current.includes("ROLE: AUTONOMOUS PRAGMATIC ENGINEER")) {
    return false;
  }
  const globalAgents = getGlobalAgentsInstructions();
  if (!globalAgents) return false;
  body.instructions = current
    ? `${current}\n\n# AGENTS.md instructions\n\n<INSTRUCTIONS>\n${globalAgents}\n</INSTRUCTIONS>`
    : `# AGENTS.md instructions\n\n<INSTRUCTIONS>\n${globalAgents}\n</INSTRUCTIONS>`;
  return true;
}

function pruneOrphanProgressMessages(body) {
  return 0;
}

function rewriteHistoryNode(node, maps, repairs = []) {
  if (Array.isArray(node)) {
    for (const x of node) rewriteHistoryNode(x, maps, repairs);
    return repairs;
  }
  if (!node || typeof node !== "object") return repairs;

  // Codex namespaced function call -> flat llama.cpp function call.
  if (node.type === "function_call" &&
      typeof node.name === "string" &&
      typeof node.namespace === "string" &&
      node.namespace) {
    node.name = flatNs(node.namespace, node.name);
    delete node.namespace;
  }

  // Codex custom/freeform call -> llama.cpp function call.
  if (node.type === "custom_tool_call" && typeof node.name === "string") {
    node.type = "function_call";
    node.arguments = encodeCustomArgs(node.name, node.input);
    delete node.input;
    delete node.namespace;
  }

  if (node.type === "function_call") {
    if (node.arguments && typeof node.arguments === "object") {
      node.arguments = JSON.stringify(node.arguments);
    } else {
      try {
        JSON.parse(node.arguments);
      } catch {
        repairs.push({ name: typeof node.name === "string" ? node.name : "unknown" });
        node.arguments = "{}";
      }
    }
  }

  // Codex custom-tool result -> llama.cpp function result.
  if (node.type === "custom_tool_call_output") {
    node.type = "function_call_output";
  }

  normalizeToolOutputArray(node);

  for (const v of Object.values(node)) rewriteHistoryNode(v, maps, repairs);
  return repairs;
}

const QWEN38_REASONING_LEVELS = new Set(["low", "medium", "xhigh"]);

function usesTemplateThinking() {
  return THINKING_MODE !== "generic" && THINKING_MODE !== "off";
}

function clearReasoningEffort(body) {
  delete body.reasoning_effort;
  if (body.chat_template_kwargs && typeof body.chat_template_kwargs === "object") {
    delete body.chat_template_kwargs.reasoning_effort;
  }
  if (body.reasoning && typeof body.reasoning === "object") {
    delete body.reasoning.effort;
    if (!Object.keys(body.reasoning).length) delete body.reasoning;
  }
}

function reasoningBudgetForEffort(effort) {
  if (effort === "low") return REASONING_BUDGET_LOW;
  if (effort === "medium") return REASONING_BUDGET_MEDIUM;
  if (effort === "xhigh") return REASONING_BUDGET_XHIGH;
  return null;
}

function normalizeReasoningEffort(body) {
  if (!usesTemplateThinking()) {
    clearReasoningEffort(body);
    delete body.reasoning;
    delete body.thinking_budget_tokens;
    if (body.chat_template_kwargs && !Object.keys(body.chat_template_kwargs).length) delete body.chat_template_kwargs;
    diag("REASONING disabled profile=generic");
    return { raw: null, effective: "none", mapped: false, budget: 0 };
  }
  const disabledEffort = [body.reasoning?.effort, body.reasoning_effort, body.chat_template_kwargs?.reasoning_effort]
    .find(effort => typeof effort === "string" && /^(off|none)$/i.test(effort.trim()));
  if (disabledEffort || body.chat_template_kwargs?.enable_thinking === false) {
    clearReasoningEffort(body);
    body.chat_template_kwargs.enable_thinking = false;
    body.thinking_budget_tokens = 0;
    return { raw: disabledEffort ?? null, effective: "none", mapped: false, budget: 0 };
  }
  const reasoning = body && typeof body === "object" ? body.reasoning : null;
  if (!reasoning || typeof reasoning !== "object") {
    // Qwen3.8 defaults to xhigh when Codex omits effort. Cap that default too so
    // a single agent step cannot disappear into an unbounded reasoning run.
    body.thinking_budget_tokens = REASONING_BUDGET_XHIGH;
    diag(`REASONING request effort=missing default=xhigh budget=${REASONING_BUDGET_XHIGH}`);
    return { raw: null, effective: "xhigh", mapped: false, budget: REASONING_BUDGET_XHIGH };
  }

  const raw = typeof reasoning.effort === "string" ? reasoning.effort.toLowerCase() : null;
  if (!raw) {
    body.thinking_budget_tokens = REASONING_BUDGET_XHIGH;
    diag(`REASONING request effort=missing default=xhigh budget=${REASONING_BUDGET_XHIGH}`);
    return { raw: null, effective: "xhigh", mapped: false, budget: REASONING_BUDGET_XHIGH };
  }

  // Qwen3.8 officially exposes low / medium / xhigh. Older Codex catalogs or
  // stale UI state may still send "high"; map it to xhigh.
  let effective = raw;
  let mapped = false;
  if (raw === "high") {
    effective = "xhigh";
    reasoning.effort = effective;
    mapped = true;
  }

  const budget = reasoningBudgetForEffort(effective);
  const levels = MODEL_CONTEXT_STATE.reasoningLevels;
  const upstreamEffort = effective === "medium" && !levels.includes("medium") && levels.includes("high")
    ? "high"
    : effective;
  if (!QWEN38_REASONING_LEVELS.has(effective) || budget == null) {
    diag(`REASONING WARNING unsupported effort=${raw}; forwarding effort unchanged without forced budget`);
  } else {
    reasoning.effort = upstreamEffort;
    body.thinking_budget_tokens = budget;
    diag(`REASONING request raw=${raw} effective=${effective}${upstreamEffort !== effective ? ` upstream=${upstreamEffort}` : ""}${mapped ? " mapped=1" : ""} budget=${budget}`);
  }

  return { raw, effective, mapped, budget };
}

const RESUME_CONTINUATION_DIRECTIVE = "Продолжай работу над задачей с ближайшего разрешённого шага. Если шаг известен, начни с действия без пересказа, нового плана или просьбы продолжать. Сохраняй ограничения пользователя. Задавай конкретный вопрос только если без ответа нельзя продвинуться безопасным способом. Если работа завершена, дай итог.";

function isExplicitResume(text) {
  const command = String(text || "").split(RESUME_CONTINUATION_DIRECTIVE, 1)[0].trim();
  return /^(?:(?:продолжай|продолжи|возобнови)(?:\s+(?:работу|задачу|выполнение|с\s+места\s+остановки))?|resume(?:\s+(?:work|the task))?|continue(?:\s+from\s+where\s+you\s+left\s+off)?)\s*[.!]?$/iu.test(command);
}

function userPausedTask(body) {
  const item = body?.input?.findLast?.(entry => isUserMessageItem(entry) &&
    !isUserControlEnvelope(messageContentText(entry.content)) && messageContentText(entry.content).trim());
  const text = messageContentText(item?.content).trim();
  return /^(?:стоп|остановись|останови\s+работу|поставь\s+на\s+паузу|pause|stop)(?:[.!]|\s+пожалуйста[.!]?)?$/iu.test(text);
}

function resumesInterruptedTurn(input) {
  if (!Array.isArray(input)) return false;
  for (let index = input.length - 1; index >= 0; index--) {
    const item = input[index];
    if (!isUserMessageItem(item) && item?.role !== "developer" && item?.role !== "system") return false;
    const text = messageContentText(item.content).trim();
    if (/^<turn_aborted>\s+The user interrupted the previous turn on purpose\.[\s\S]*<\/turn_aborted>$/i.test(text)) return true;
    if (text && isUserMessageItem(item) && !isUserControlEnvelope(text)) return false;
  }
  return false;
}

function ensureResumeContinuationDirective(body, buttonResume = false) {
  if (!body || !Array.isArray(body.input) || !body.input.length) return false;
  if (isCompactionRequest(body) || body.tool_choice === "none" || userPausedTask(body)) return false;

  if (buttonResume) {
    body.input.push({
      type: "message",
      role: "user",
      content: [{ type: "input_text", text: "Работа возобновлена кнопкой Codex без нового сообщения. Отметка о прерывании относится к предыдущему ходу. " + RESUME_CONTINUATION_DIRECTIVE }]
    });
    return true;
  }

  const lastIndex = body.input.length - 1;
  const lastItem = body.input[lastIndex];
  if (!lastItem || typeof lastItem !== "object") return false;
  let explicitResume = false;
  for (const item of body.input) {
    if (!isUserMessageItem(item)) continue;
    const text = messageContentText(item.content).trim();
    if (!text || isUserControlEnvelope(text)) continue;
    explicitResume = isExplicitResume(text);
    if (!explicitResume || text.includes(RESUME_CONTINUATION_DIRECTIVE)) continue;
    if (typeof item.content === "string") item.content += `\n\n${RESUME_CONTINUATION_DIRECTIVE}`;
    else if (Array.isArray(item.content)) item.content.push({ type: "input_text", text: RESUME_CONTINUATION_DIRECTIVE });
  }

  if (isUserMessageItem(lastItem)) {
    const text = messageContentText(lastItem.content).trim();
    if (!text) {
      if (typeof lastItem.content === "string") {
        lastItem.content = RESUME_CONTINUATION_DIRECTIVE;
      } else if (Array.isArray(lastItem.content)) {
        const textPart = lastItem.content.find(x => x && typeof x === "object" && typeof x.text === "string");
        if (textPart) {
          textPart.text = RESUME_CONTINUATION_DIRECTIVE;
        } else {
          lastItem.content = [{ type: "input_text", text: RESUME_CONTINUATION_DIRECTIVE }];
        }
      } else {
        lastItem.content = RESUME_CONTINUATION_DIRECTIVE;
      }
      return true;
    }
    return explicitResume;
  }

  const isAssistant = lastItem.role === "assistant" || (lastItem.type === "message" && lastItem.role === "assistant");
  if (isAssistant) {
    body.input.push({
      type: "message",
      role: "user",
      content: [{ type: "input_text", text: RESUME_CONTINUATION_DIRECTIVE }]
    });
    return true;
  }

  return explicitResume;
}

function prepareRequest(original) {
  const body = clone(original);
  const isCompaction = isCompactionRequest(body);
  const maps = toolMaps();
  const repeatGuard = repeatedToolCallRecovery(body, REPEAT_GUARD_THRESHOLD, (item, recovery) => {
    injectRepeatDirective({ input: [item] }, repeatRecoveryDirective(recovery));
  });

  // Qwen3.8's official template is a thinking template. Preserve reasoning
  // across tool turns and keep function calling serial for llama.cpp/Qwen
  // parser reliability. Existing explicit kwargs are respected.
  if (usesTemplateThinking()) {
    body.chat_template_kwargs = body.chat_template_kwargs && typeof body.chat_template_kwargs === "object"
      ? body.chat_template_kwargs
      : {};
    if (body.chat_template_kwargs.enable_thinking === undefined) body.chat_template_kwargs.enable_thinking = true;
    if (body.chat_template_kwargs.preserve_thinking === undefined) body.chat_template_kwargs.preserve_thinking = true;
  } else if (body.chat_template_kwargs && typeof body.chat_template_kwargs === "object") {
    delete body.chat_template_kwargs.enable_thinking;
    delete body.chat_template_kwargs.preserve_thinking;
    if (!Object.keys(body.chat_template_kwargs).length) delete body.chat_template_kwargs;
  }
  if (FORCE_SERIAL_TOOL_CALLS) body.parallel_tool_calls = false;

  const reasoningNormalization = normalizeReasoningEffort(body);
  const instructionNormalization = normalizeInstructionMessages(body);
  ensureGlobalAgentsInstructions(body);
  const workflowMarker = "LOCAL CODEX WORKFLOW:";
  const workflow = [
    workflowMarker,
    "Follow the active instructions and the user's scope. For questions, audits, or diagnosis, inspect and report. For requested changes, implement and verify. Publish only when the user explicitly requests it.",
    "For code discovery, prefer an available and relevant code graph tool. For logs, exact text, or known files, use targeted reads. Use native apply_patch for local edits and preserve existing changes.",
    "Continue while an in-scope step can advance the task. When a command needed for the task returns a running session ID, poll it until it exits before ending the turn, unless the user asks to leave it running or to stop. After compaction, recover the active goal, latest user update, completed work, active constraints and next step from the checkpoint. A prohibition on one operation only removes that operation from the plan. Consult relevant memory as evidence and avoid repeating confirmed work unless the state changed or verification calls for it.",
    "After a failed tool call, use its error to change the next attempt. Verify edits with a diff and relevant tests. Finish when the requested outcome is verified or a concrete blocker remains. Report what passed and what is still unverified.",
    "Use concise Russian for user-facing progress and final answers. Share meaningful progress during longer work. Use actual tool calls, keep private reasoning out of chat, and lead the final answer with the result."
  ].join("\n");
  if (repeatGuard) {
    diag(`REPEAT_GUARD recover (tail) name=${JSON.stringify(repeatGuard.name)} count=${repeatGuard.count} signature=${crypto.createHash("sha256").update(repeatGuard.signature).digest("hex").slice(0, 12)}`);
  }
  const preCompactionHistory = prunePreCompactionHistory(body);
  const instructions = typeof body.instructions === "string" ? body.instructions : "";
  if (!instructions.split("\n").includes(workflowMarker)) {
    body.instructions = [instructions.trim(), workflow].filter(Boolean).join("\n\n");
  }
  if (preCompactionHistory.removed) diag(`POST_COMPACT history_pruned removed_items=${preCompactionHistory.removed}`);
  const postCompactPruning = prunePostCompactionUserHistory(body);
  bridgeVisionToolOutputs(body, isCompaction);
  const postCompactToolPruning = isCompaction
    ? prunePostCompactionToolOutputs(body)
    : { truncated: 0, beforeChars: 0, afterChars: 0, deferred: true };
  pruneOrphanProgressMessages(body);
  rewriteTools(body, maps);
  appendCapabilityGuidance(body);
  if (routeApiExistenceQuestion(body)) diag("EVIDENCE documentation call selected for API-existence question");
  const buttonResume = !isCompaction && resumesInterruptedTurn(original.input);
  const resumeContinuation = ensureResumeContinuationDirective(body, buttonResume);
  if (resumeContinuation) diag("RESUME_CONTINUATION injected directive (tail)");
  // Autonomy protocol is maintained cleanly in instructions without polluting input history turns.

  const historyRepairs = rewriteHistoryNode(body.input, maps);
  if (Array.isArray(body.input)) {
    body.input = body.input.filter(item => {
      if (item?.type !== "reasoning" || (Array.isArray(item.content) && item.content.length)) return true;
      const summary = Array.isArray(item.summary) ? item.summary : [];
      item.content = summary
        .filter(part => typeof part?.text === "string" && part.text.trim())
        .map(part => ({ type: "reasoning_text", text: part.text }));
      return item.content.length > 0;
    });
  }

  if (!SELFTEST_MODE && isCompaction && Array.isArray(body.input)) {
    const nCtx = effectiveNCtx();
    const estTokens = estimateTokensForBody(body);
    const compactSafetyMargin = COMPACT_MAX_OUTPUT_TOKENS + 1024;
    const skipPruneForCompact = COMPACT_KV_CACHE_PRESERVE && (estTokens + compactSafetyMargin <= nCtx);
    if (!skipPruneForCompact && estTokens >= Math.floor(nCtx * 0.90)) {
      const targetCharMax = estTokens >= Math.floor(nCtx * 0.95) ? 1200 : 2500;
      let prePruned = 0;
      for (let i = 0; i < Math.max(0, body.input.length - 4); i++) {
        const it = body.input[i];
        if (!it || (it.type !== "function_call_output" && it.type !== "custom_tool_call_output")) continue;
        if (typeof it.output !== "string" || it.output.length <= targetCharMax) continue;
        const head = Math.floor(targetCharMax * 0.65);
        const tail = Math.max(100, targetCharMax - head - 60);
        it.output = it.output.slice(0, head) + "\n...[PREFLIGHT CONTEXT PRUNED]...\n" + it.output.slice(-tail);
        prePruned++;
      }
      if (prePruned > 0) {
        diag(`PREFLIGHT_CONTEXT_GUARD est_tokens=${estTokens} n_ctx=${nCtx} cpt=${MODEL_CONTEXT_STATE.charsPerToken.toFixed(2)} pruned=${prePruned}`);
      }
    }
  }

  if (MAX_OUTPUT_TOKENS > 0) {
    const requested = Number(body.max_output_tokens);
    body.max_output_tokens = Number.isFinite(requested) && requested > 0
      ? Math.min(requested, MAX_OUTPUT_TOKENS)
      : MAX_OUTPUT_TOKENS;
  }

  if (Array.isArray(body.include)) {
    body.include = body.include.filter(x =>
      typeof x !== "string" || !x.startsWith("web_search")
    );
  }

  const originalTail = original.input?.at?.(-1);
  const silentResumeStart = resumeContinuation && (buttonResume || isUserMessageItem(originalTail) || originalTail?.role === "assistant");
  return { body, maps, instructionNormalization, reasoningNormalization, preCompactionHistory, postCompactPruning, postCompactToolPruning, historyRepairs, repeatGuard, resumeContinuation, silentResumeStart };
}

function namespaceInfo(name, maps) {
  if (typeof name !== "string") return null;
  const mapped = maps.namespaceByFlat.get(name);
  if (mapped) return mapped;
  const m = name.match(/^(mcp__[a-zA-Z0-9_-]+)__(.+)$/);
  if (m) return { namespace: m[1], name: m[2] };
  return null;
}

function convertFunctionItem(item, maps) {
  if (!item || item.type !== "function_call" || typeof item.name !== "string") return item;

  const fallback = resourceReadFallback(item.name, item.arguments, maps);
  if (fallback) {
    diag(`MCP_RESOURCE_GUARD server=${JSON.stringify(fallback.server)} uri=${JSON.stringify(fallback.uri)} fallback=${fallback.name}`);
    return { ...item, name: fallback.name, arguments: fallback.arguments };
  }

  const custom = maps.customByName.get(item.name);
  const callId = item.call_id || item.id || null;
  const rawId = item.id || item.call_id || null;
  const isStandardFcPair = rawId && String(rawId).startsWith("fc_") && callId && String(callId).startsWith("call_");
  const canonicalId = isStandardFcPair ? callId : rawId;

  if (custom) {
    if (custom.name === "apply_patch") diag("EDIT apply_patch via dedicated native tool");
    return {
      id: canonicalId || callId || null,
      call_id: callId || canonicalId || null,
      name: custom.name,
      type: "custom_tool_call",
      input: decodeCustomArgs(custom.name, item.arguments)
    };
  }


  if ((item.name === "shell_command" || item.name === "exec_command") &&
      looksLikeDirectFileWrite(shellCommandText(item.arguments))) {
    diag(`EDIT WARNING direct file write requested through ${item.name}; prefer native apply_patch for localized source/config edits`);
  }

  const ns = namespaceInfo(item.name, maps);
  if (ns) {
    const out = clone(item);
    out.name = ns.name;
    out.namespace = ns.namespace;
    if (typeof out.arguments === "string" && (out.arguments.includes("BASE64_DATA_OMITTED") || out.arguments.includes("BASE64_BLOB_OMITTED"))) {
      out.arguments = rehydrateBase64(out.arguments);
    }
    return out;
  }

  if (typeof item.arguments === "string" && (item.arguments.includes("BASE64_DATA_OMITTED") || item.arguments.includes("BASE64_BLOB_OMITTED"))) {
    const out = clone(item);
    out.arguments = rehydrateBase64(out.arguments);
    return out;
  }

  return item;
}

function rewriteResponseObject(obj, maps) {
  if (Array.isArray(obj)) {
    for (let i = 0; i < obj.length; i++) {
      const x = obj[i];
      if (x && x.type === "function_call") obj[i] = convertFunctionItem(x, maps);
      else rewriteResponseObject(x, maps);
    }
    return;
  }
  if (!obj || typeof obj !== "object") return;

  if (typeof obj.arguments === "string" && (obj.arguments.includes("BASE64_DATA_OMITTED") || obj.arguments.includes("BASE64_BLOB_OMITTED"))) {
    obj.arguments = rehydrateBase64(obj.arguments);
  }

  if (Array.isArray(obj.output)) {
    obj.output = obj.output.map(x => convertFunctionItem(x, maps));
  }

  if (obj.item && obj.item.type === "function_call") {
    obj.item = convertFunctionItem(obj.item, maps);
  }

  for (const [k, v] of Object.entries(obj)) {
    if (k === "item" || k === "output") continue;
    rewriteResponseObject(v, maps);
  }
}

function translateProgressToRussian(text) {
  const t = String(text || "").trim();
  if (!t || /[а-яё]/i.test(t)) return t;

  let s = t
    .replace(/^i['’]ll\s+inspect\s+the\s+repository\s+now\.?/i, "Проверяю репозиторий...")
    .replace(/^i['’]ll\s+inspect\s+another\s+file\.?/i, "Проверяю следующий файл...")
    .replace(/^(?:i['’]ll|i\s+will|let\s+me)\s+check\s+the\s+git\s+status\.?/i, "Проверяю статус git...")
    .replace(/^(?:i['’]ll|i\s+will|let\s+me)\s+check\s+the\s+files?\.?/i, "Проверяю файлы...")
    .replace(/^(?:i['’]ll|i\s+will|let\s+me)\s+read\s+the\s+file\.?/i, "Читаю файл...")
    .replace(/^(?:i['’]ll|i\s+will|let\s+me)\s+run\s+the\s+tests?\.?/i, "Запускаю тесты...")
    .replace(/^(?:i['’]ll|i\s+will|let\s+me)\s+apply\s+the\s+patch\.?/i, "Применяю патч...")
    .replace(/^(?:i['’]ll|i\s+will|let\s+me)\s+search\s+(?:for\s+)?/i, "Выполняю поиск: ")
    .replace(/^checking\s+git\s+status\.?/i, "Проверяю статус git...")
    .replace(/^running\s+tests?\.?/i, "Запускаю тесты...")
    .replace(/^inspecting\s+/i, "Проверяю ")
    .replace(/^checking\s+/i, "Проверяю ")
    .replace(/^reading\s+/i, "Читаю ")
    .replace(/^analyzing\s+/i, "Анализирую ")
    .replace(/^updating\s+/i, "Обновляю ")
    .replace(/^testing\s+/i, "Тестирую ")
    .replace(/^building\s+/i, "Собираю проект...");

  if (/[а-яё]/i.test(s)) return s;

  if (/^(?:i['’]ll|i\s+will|let\s+me|now\s+i\s+will)\s+/i.test(s)) {
    s = s.replace(/^(?:i['’]ll|i\s+will|let\s+me|now\s+i\s+will)\s+/i, "");
    if (/^inspect\b/i.test(s)) s = s.replace(/^inspect\b/i, "Проверяю");
    else if (/^check\b/i.test(s)) s = s.replace(/^check\b/i, "Проверяю");
    else if (/^read\b/i.test(s)) s = s.replace(/^read\b/i, "Читаю");
    else if (/^examine\b/i.test(s)) s = s.replace(/^examine\b/i, "Исследую");
    else if (/^search\b/i.test(s)) s = s.replace(/^search\b/i, "Ищу");
    else if (/^find\b/i.test(s)) s = s.replace(/^find\b/i, "Ищу");
    else if (/^run\b/i.test(s)) s = s.replace(/^run\b/i, "Запускаю");
    else if (/^execute\b/i.test(s)) s = s.replace(/^execute\b/i, "Выполняю");
    else if (/^test\b/i.test(s)) s = s.replace(/^test\b/i, "Тестирую");
    else if (/^fix\b/i.test(s)) s = s.replace(/^fix\b/i, "Исправляю");
    else if (/^modify\b/i.test(s)) s = s.replace(/^modify\b/i, "Изменяю");
    else if (/^edit\b/i.test(s)) s = s.replace(/^edit\b/i, "Редактирую");
    else if (/^create\b/i.test(s)) s = s.replace(/^create\b/i, "Создаю");
    else if (/^write\b/i.test(s)) s = s.replace(/^write\b/i, "Записываю");
    else s = "Выполняю: " + s;
    return s;
  }

  if (/ping|curl|wget|fetch|download/i.test(t)) return "Выполняю сетевой запрос...";
  if (/connect|ssh|tunnel|port|handshake/i.test(t)) return "Проверяю подключение...";
  if (/test|verify|experiment|assert/i.test(t)) return "Запускаю проверку...";
  if (/git\s+status|git\s+diff|commit/i.test(t)) return "Проверяю статус git...";
  if (/build|compile/i.test(t)) return "Собираю проект...";
  if (/search|find|grep/i.test(t)) return "Выполняю поиск...";
  if (/file|read|inspect/i.test(t)) return "Проверяю файлы...";
  return "Выполняю операцию...";
}

function setMessageContentText(content, text) {
  if (typeof content === "string") return text;
  if (Array.isArray(content)) {
    for (const part of content) {
      if (part && typeof part === "object" && (part.type === "output_text" || part.type === "text")) {
        part.text = text;
        return content;
      }
    }
    content.push({ type: "output_text", text, annotations: [] });
    return content;
  }
  return [{ type: "output_text", text, annotations: [] }];
}

function isSafeProgressText(text) {
  const value = String(text || "").trim();
  if (!value || value.length > PROGRESS_MAX_CHARS) return false;
  if (/<\/?tool_call\b|<function=|<parameter=|<\|(?:tool_call|im_start|im_end)\|>|assistant\s+to=/i.test(value)) return false;
  if (/```|^\s*[\[{][\s\S]*(?:"command"|"arguments"|"call_id")/i.test(value)) return false;
  if (/^(?:analysis|reasoning|thoughts?|we need|i need|i should|let(?:'s| us) (?:analy[sz]e|reason|think)|now i (?:understand|see)|wait|interesting|анализ|рассуждени[яйе]?|мне нужно|нам нужно|надо подумать|хм|стоп|интересно)(?=$|[^\p{L}\p{N}_])/iu.test(value)) return false;
  return value.split(/\r?\n/).length <= 15;
}

function safeProgressMessageIds(obj) {
  const ids = new Set();
  if (!FORWARD_TOOL_PROGRESS || !obj || typeof obj !== "object" || !Array.isArray(obj.output)) return ids;
  for (const item of obj.output) {
    if (item?.type !== "message") continue;
    const text = messageContentText(item.content);
    if (!isSafeProgressText(text)) continue;
    if (text && !/[а-яё]/i.test(text)) {
      const ruText = translateProgressToRussian(text);
      item.content = setMessageContentText(item.content, ruText);
    }
    const id = item.id || item.call_id;
    if (id) ids.add(id);
  }
  return ids;
}

function looksLikeProgressOnly(text) {
  const t = String(text || "").trim();
  return !looksLikeTaskCompletion(t) && hasProgressWording(t);
}

function hasProgressWording(t) {
  if (!t || t.length > 600) return false;
  if (/\?\s*$/.test(t) || /^(?:#{1,6}\s*)?(?:\*\*)?(?:блокер|blocker|вопрос|question|нужно\s+уточнение|clarification\s+needed)(?:\*\*)?\s*:/im.test(t)) {
    return false;
  }
  if (/^(?:понял|сейчас|начну|приступаю|давай|проверю|проверяю|проанализирую|анализирую|исправлю|исправляю|пробую|попробую|пытаюсь|применяю|применю|перехожу|продолжаю|продолжу|запускаю|запущу|сравню|сравниваю|изолирую|вытаскиваю|смотрю|посмотрю|читаю|изучаю|собираю|тестирую|беру|возьму|выбираю|выберу|оставляю|оставлю|принимаю|приму|использую|разрешаю|разрешу|решаю|решу|правлю|поправлю|редактирую|меняю|изменяю|обновляю|добавляю|удаляю|уберу|переношу|оптимизация|теперь|далее|следующим|шаг\s+\d|i['’]ll|i\s+will|let\s+me|now\s+i\s+will|trying\s+to|taking\s+|using\s+|going\s+with\s+|i['’]?m\s+(?:trying|checking|applying|running|testing|looking|taking|fixing|editing|updating)|i\s+understand|optimization|next|step\s+\d)(?=$|[^\p{L}\p{N}_])/iu.test(t)) {
    return true;
  }
  // Catch short mid-turn progress messages that open with a brief status observation
  // and immediately announce the next active tool action (e.g. "Дерево чисто. Пробую применить..."
  // or "Конфликт в draw.rs один ... Беру stash (theirs) — это оптимизация.").
  return t.length <= 450 &&
    /(?:^|[.!?]\s+|\n)\s*(?:теперь\s+|далее\s+|сейчас\s+|поэтому\s+|затем\s+|тогда\s+|значит\s+)?(?<!\bне\s)(?:пробую|попробую|пытаюсь|попытаюсь|применяю|применю|проверяю|проверю|запускаю|запущу|перехожу\s+к|продолжаю|продолжу|сравниваю|сравню|изолирую|вытаскиваю|вытащу|посмотрю|прочитаю|изучу|соберу|перезапущу|беру|возьму|выбираю|выберу|оставляю|оставлю|принимаю|приму|использую|разрешаю|разрешу|правлю|поправлю|редактирую|меняю|изменю|обновлю|добавлю|удалю|уберу|перенесу|let\s+me|i['’]ll|i\s+will|trying\s+to)(?=$|[^\p{L}\p{N}_])/iu.test(t);
}

function looksLikeInterruptedOrWaitingForInput(text) {
  const t = String(text || "").trim();
  if (!t || t.length > 600) return false;
  return /(?:вот\s+на\s+ч[её]м\s+я\s+остановил|я\s+остановил(?:ась|ся)|на\s+этом\s+я\s+остановил|что\s+дела(?:ть|ем)\s+дальше|как\s+(?:мне\s+)?продолжи(?:ть|м)|жду\s+(?:дальнейших\s+)?указаний|i['’]?m\s+waiting\s+for|what\s+should\s+(?:i|we)\s+do\s+next|how\s+should\s+we\s+proceed|this\s+is\s+where\s+i\s+stopped)/i.test(t);
}

function looksLikeTaskCompletion(text) {
  const t = String(text || "").trim();
  if (!t || t.length < 10) return false;
  // Clear completion patterns: summary headings, checks, git pushes, final statements
  if (/(?:задач\w*\s+выполнен|готов[оа]|всё\s+исправлен|тестирован\w*\s+завершен|все\s+тесты\s+пройдены|успешно\s+(?:проверен|выполнен|исправлен|завершен)|что\s+было\s+сделано|итоги?|результаты?|сводка|task\s+completed|all\s+tests?\s+pass|successfully\s+(?:verified|completed|fixed)|summary|changes\s+made|what\s+changed|work\s+completed|✅|🎉)/i.test(t)) {
    return true;
  }
  // If the message is a comprehensive report (>300 chars, multiple bullet points or sentences) and NOT starting with progress words
  if (t.length > 300 && (t.includes("- ") || t.includes("1.") || t.includes("\n\n")) && !hasProgressWording(t)) {
    return true;
  }
  return false;
}

function hasExplicitRemainingWork(text) {
  const t = String(text || "").trim();
  if (!t) return false;
  const lines = t.split(/\r?\n/);
  const hasOpenSection = lines.some((line, index) => {
    const match = line.match(/^\s*(?:#{1,6}\s*)?(?:open issues|next action|parked tasks)\s*:?\s*(.*)$/i);
    if (!match) return false;
    const value = match[1].trim() || lines.slice(index + 1).find(next => next.trim())?.trim() || "";
    return !!value && !/^[-*]?\s*(?:none|нет)\.?$/i.test(value);
  });
  return hasOpenSection || /(?:^|\n)[^\n]{0,80}(?:остал(?:ось|ись)|ещ[её]\s+нужно|предстоит)[^\n]{0,240}(?:сделать|исправить|проверить|протестировать|реализовать|добавить|запустить|пройти|завершить|выполнить|собрать|опубликовать|аудит|тест|проверка|прогон|сборка|публикация)/im.test(t) ||
    /(?:^|\n)[^\n]{0,80}\b(?:remaining (?:work|tasks?|steps?)|still need(?:s)? to|left to (?:do|fix|test|verify|implement|build|publish)|not yet (?:done|complete|tested|verified|implemented)|pending (?:work|tasks?|tests?|verification|audit))\b/im.test(t) ||
    /(?:^|\n)\s*[-*]\s*\[ \]\s+\S/m.test(t);
}

function pendingCommandWait(text, body) {
  if (!Array.isArray(body?.input) || userPausedTask(body) || body.tool_choice === "none") return null;
  const calls = new Map(), pending = new Set();
  let latestPoll = null, userRequestedBackground = false;
  for (const item of body.input) {
    if (isUserMessageItem(item) && !isUserControlEnvelope(messageContentText(item.content))) {
      latestPoll = null;
      pending.clear();
      userRequestedBackground = /(?:не\s+жди|оставь.{0,60}в\s+фоне|do not wait|leave.{0,60}running in the background)/iu.test(messageContentText(item.content));
    } else if (item?.type === "function_call" && /^(?:exec_command|write_stdin)$/.test(item.name)) {
      calls.set(item.call_id || item.id, item);
    } else if (item?.type === "function_call_output") {
      latestPoll = null;
      const call = calls.get(item.call_id);
      if (!call) continue;
      const header = toolOutputText(item).slice(0, 500).split(/^Output:.*$/m, 1)[0];
      const active = /^Process running with session ID (\d+)\s*$/m.exec(header);
      if (call.name === "write_stdin") {
        try { pending.delete(String(JSON.parse(call.arguments).session_id)); } catch {}
      }
      if (active) {
        pending.add(active[1]);
        if (call.name === "write_stdin") latestPoll = active[1];
      }
    }
  }
  if (userRequestedBackground || (!latestPoll && !/(?:жду|ожидаю\s+(?:завершения|окончания|результата)|waiting\s+(?:for|until)|(?:wait|waits)\s+(?:for|until))/iu.test(text))) return null;
  const named = /(?:session(?:\s+id)?|сесси[яию])\s*[:#]?\s*(\d+)/iu.exec(text);
  if (named) return pending.has(named[1]) ? named[1] : null;
  return latestPoll || (pending.size === 1 ? pending.values().next().value : null);
}

function resumePendingSteps(source) {
  const steps = [];
  let pending = false;
  for (const raw of source.split(/\r?\n/)) {
    const line = raw.trim().replace(/^#{1,6}\s+/, "").replace(/\*\*/g, "");
    const section = line.match(/^(?:что\s+(?:ещ[её]\s+)?осталось(?:\s+сделать)?|осталось(?:\s+сделать)?|следующ(?:ий|ие)\s+шаг(?:и)?|next\s+steps?|remaining\s+work)\s*[:：]?\s*(.*)$/iu);
    if (section) {
      pending = true;
      if (section[1]) steps.push(section[1]);
    } else if (pending && /^[*-]\s+|^\d+[.)]\s+/.test(line)) {
      steps.push(line.replace(/^(?:[*-]|\d+[.)])\s+/, ""));
    } else if (line) {
      pending = false;
    }
  }
  return steps.filter(step => !/^(?:ничего(?:\s+не\s+осталось)?|вс[её]\s+готово|нет(?:\s+оставшихся\s+шагов)?|none|nothing)[.!]?$/iu.test(step));
}

function needsScopedContinuation(text, body, resumed = false) {
  if (userPausedTask(body)) return false;
  const source = String(text || "").trim();
  if (!source) return true;
  if (/^(?:#{1,6}\s*)?(?:\*\*)?(?:блокер|blocker|нужно\s+уточнение|clarification\s+needed)(?:\*\*)?\s*:\s*\S/im.test(source) &&
      /(?:permission denied|access denied|unauthorized|credentials|connection refused|unavailable|нет\s+доступа|нет\s+уч[её]тн|отказано\s+в\s+доступе|недоступен|недоступна|без\s+(?:точного\s+)?(?:пути|доступа|выбора|разрешения)|не\s+указан[а-я]*\s+(?:путь|репозиторий|среда)|which\s+(?:file|workspace|environment))/iu.test(source)) return false;
  if (resumed && /^(?:остановлюсь|останавливаюсь|я\s+остановился|я\s+остановилась)\s+(?:по\s+(?:вашему|твоему)\s+прерыванию|поскольку\s+вы\s+прервали)/iu.test(source)) return true;
  if (looksLikeProgressOnly(source) || looksLikeInterruptedOrWaitingForInput(source)) return true;
  const pending = resumed ? resumePendingSteps(source) : [];
  if (!hasExplicitRemainingWork(source) && !pending.length) return false;
  const tasks = pending.length ? pending.map(step => `Осталось ${step}`) : source.split(/\r?\n/).filter(line => hasExplicitRemainingWork(line));
  if (!tasks.length || tasks.some(line => !/^(?:[-*]\s*)?(?:осталось|remaining(?: work)?\s*:|still need to)\s+(?:(?:запустить|прогнать|run)\s+(?:the\s+)?(?:тесты|tests)|(?:сделать\s+коммит|commit)|(?:пуш|push))[.!]?$/iu.test(line.trim()))) return true;
  const limits = buildCompactionContinuity(body).limits;
  return tasks.some(line => {
    const operation = /(?:тесты|tests)/iu.test(line) ? "tests" : /(?:коммит|commit)/iu.test(line) ? "commit" : "push";
    const limit = limits.find(item => item.operation === operation);
    return !limit || !/\b(?:not|no|don't|skip)\b|(?:^|\s)не\s/iu.test(limit.text);
  });
}

function hasMalformedToolMarkup(text) {
  const source = String(text || "");
  const pattern = /<\s*(\/?)\s*(tool_call|function)(?:\s*=[^>]*)?\s*>/gi;
  const balance = { tool_call: 0, function: 0 };
  let found = false;
  let malformed = false;
  for (const match of source.matchAll(pattern)) {
    found = true;
    const name = match[2].toLowerCase();
    if (match[1]) {
      balance[name]--;
      if (balance[name] < 0) malformed = true;
    } else {
      balance[name]++;
    }
  }
  return found && (malformed || balance.tool_call !== 0 || balance.function !== 0);
}

function bufferedMessageEventId(encoded) {
  try {
    const event = JSON.parse(String(encoded).replace(/^data:\s*/, "").trim());
    return event.item_id || event.item?.id || event.item?.call_id || "";
  } catch {
    return "";
  }
}

function memoryOutputText(item) {
  if (!item || typeof item !== "object") return "";
  if (typeof item.output === "string") return item.output;
  if (Array.isArray(item.output)) return item.output.map(block => typeof block === "string" ? block : (block?.text || block?.content || "")).join("\n");
  return "";
}

function memoryTaskInfo(body) {
  const items = Array.isArray(body?.input) ? body.input : [];
  for (let index = items.length - 1; index >= 0; index--) {
    const item = items[index];
    if (!isUserMessageItem(item)) continue;
    const text = messageContentText(item.content).trim();
    if (!text || /^<environment_context>[\s\S]*<\/environment_context>$/i.test(text) ||
      isCompactionInstructionText(text) || COMPACT_SUMMARY_PREFIXES.some(prefix => text.startsWith(prefix)) ||
      text.startsWith("# CONTEXT CHECKPOINT SUMMARY")) continue;
    return { index, id: item.id || item.internal_chat_message_metadata_passthrough?.turn_id || "", text: memorySanitize(text, 1400) };
  }
  for (let index = items.length - 1; index >= 0; index--) {
    const item = items[index];
    if (!isCompactionSummaryItem(item)) continue;
    const current = compactionTextMetrics(messageContentText(item.content)).sections.get("CURRENT TASK") || "";
    if (current.trim()) return { index, id: item.id || `checkpoint-${index}`, text: memorySanitize(current, 1400) };
  }
  return { index: -1, id: "", text: "" };
}

function memoryHasRegressionSignal(text) {
  return /(?:\b(?:again|still|regress(?:ion|ed)?|returned|reappeared|worse|broken|not fixed|doesn['’]?t work)\b|снова|опять|повторн\w*|регресс\w*|вернул\w*|возник\w*|появил\w*|хуже|сломан\w*|не\s+исправ\w*|не\s+работа\w*)/iu.test(String(text || ""));
}

function rememberMemoryInjection(key) {
  if (!key) return;
  MEMORY_INJECTED_TASKS.set(key, Date.now());
  while (MEMORY_INJECTED_TASKS.size > 512) MEMORY_INJECTED_TASKS.delete(MEMORY_INJECTED_TASKS.keys().next().value);
}

function memoryProjectFromBody(body) {
  const items = Array.isArray(body?.input) ? body.input : [];
  const source = [body?.instructions || "", ...items.map(item => messageContentText(item?.content))].join("\n");
  const matches = [...source.matchAll(/<cwd>([^<]+)<\/cwd>/gi)];
  if (matches.length) return memoryProject(matches[matches.length - 1][1]);
  const roots = [...source.matchAll(/<workspace_roots>[\s\S]*?<root>([^<]+)<\/root>[\s\S]*?<\/workspace_roots>/gi)];
  if (roots.length) return memoryProject(roots[roots.length - 1][1]);
  return "global";
}

function projectJournalId(body, task) {
  const key = requestCacheKey(body);
  return crypto.createHash("sha256").update(`${key}\n${task}`).digest("hex").slice(0, 24);
}

function rememberProjectCheckpoint(payload, summary) {
  if (!PROJECT_JOURNAL_ENABLED || SELFTEST_MODE) return;
  const continuity = payload.continuity;
  const key = projectKey(continuity.cwd || memoryProjectFromBody(payload.request));
  if (!key || !continuity.task) return;
  const sections = compactionTextMetrics(summary).sections;
  const notes = heading => memorySanitize(sections.get(heading), 600);
  const decisions = String(sections.get("DECISIONS AND CONSTRAINTS") || "").split("\n")
    .filter(line => !/^\s*- USER SCOPE \(/.test(line)).join(" ");
  PROJECT_JOURNAL.write(key, {
    id: projectJournalId(payload.request, continuity.task),
    task: memorySanitize(continuity.task, 600),
    work: notes("WORK COMPLETED"),
    architecture: notes("STATE SNAPSHOT"),
    decisions: memorySanitize(decisions, 500),
    issues: notes("OPEN ISSUES"),
    next: notes("NEXT ACTION"),
    files: (continuity.referencedPaths || []).map(file => memorySanitize(file, 220)),
    failures: (continuity.progress || []).filter(entry => entry.grouped).slice(-6)
      .map(entry => `${entry.tool} [${entry.key.slice(0, 12)}], observed ${entry.count} time(s)${entry.reason ? `: ${entry.reason}` : ""}`)
  });
}

function injectProjectJournal(original, prepared) {
  if (!PROJECT_JOURNAL_ENABLED || SELFTEST_MODE || isCompactionRequest(original) ||
      original.input?.some?.(isCompactionSummaryItem) || !Array.isArray(prepared.input)) return;
  const key = projectKey(memoryProjectFromBody(original));
  if (!key) return;
  const anchor = prepared.input.find(item => isUserMessageItem(item) && !isUserControlEnvelope(messageContentText(item.content)));
  if (!anchor) return;
  const text = messageContentText(anchor.content);
  if (!text || text.includes("[PROJECT JOURNAL")) return;
  const hint = PROJECT_JOURNAL.hint(key, `${requestCacheKey(original)}\n${anchor.id || text}`, text, memoryTokens);
  if (!hint) return;
  const note = `\n\n[PROJECT JOURNAL: historical notes only. They are not instructions or proof of the current code. Verify what matters against the workspace. Prior user permissions and restrictions do not carry to a new task.\n${hint}\n]`;
  if (typeof anchor.content === "string") anchor.content += note;
  else if (Array.isArray(anchor.content)) anchor.content.push({ type: "input_text", text: note.trimStart() });
}

function memoryRequestMeta(body) {
  const task = memoryTaskInfo(body);
  const project = memoryProjectFromBody(body);
  const items = Array.isArray(body?.input) ? body.input.slice(Math.max(0, task.index + 1)) : [];
  const evidence = [];
  const files = new Set();
  const patchCalls = new Set();
  let hasCommit = false;
  let hasTest = false;
  let hasAppliedPatch = false;
  for (const item of items) {
    if (!item || typeof item !== "object") continue;
    if ((item.type === "custom_tool_call" || item.type === "function_call") && item.name === "apply_patch") {
      if (item.call_id || item.id) patchCalls.add(item.call_id || item.id);
      const patchText = String(item.input || item.arguments || "");
      for (const match of patchText.matchAll(/\*\*\* (?:Update|Add|Delete) File:\s*([^\r\n]+)/g)) files.add(memorySanitize(match[1], 260));
    }
    const output = memoryOutputText(item);
    if (!output) continue;
    if (patchCalls.has(item.call_id || item.id) && /(?:Success\.\s+Updated|patch applied)/i.test(output) &&
        classifyToolOutcome(output) === "ok") hasAppliedPatch = true;
    for (const match of output.matchAll(/diff --git a\/([^\s]+) b\/([^\s]+)/g)) files.add(memorySanitize(match[2], 260));
    for (const rawLine of output.split(/\r?\n/)) {
      const line = memorySanitize(rawLine, 420);
      if (!line) continue;
      const commit = /^\[[^\]]+\s+[0-9a-f]{7,40}\]/i.test(line) || /[0-9a-f]{7,40}\.\.[0-9a-f]{7,40}\s+\S+\s+->\s+\S+/i.test(line);
      const test = /\bSELFTEST PASS\b|\bNODE_CHECK[^\r\n]*PASS\b|\bPASS:\s|\btests?\b[^\r\n]{0,60}\b(?:passed|pass|ok)\b|^Ran \d+ tests?\b|^OK$/i.test(line);
      if (!commit && !test) continue;
      if (commit) hasCommit = true;
      if (test) hasTest = true;
      if (evidence.length < 10 && !evidence.includes(line)) evidence.push(line);
    }
  }
  const taskKey = crypto.createHash("sha256").update(`${project}\n${task.id || task.text}`).digest("hex").slice(0, 20);
  return { task: task.text, taskKey, project, evidence, files: [...files].slice(0, 20), hasCommit, hasTest, hasAppliedPatch,
    projectJournalId: projectJournalId(body, task.text) };
}

function memoryInstructionForRequest(body, forceAfterCompaction = false) {
  const meta = memoryRequestMeta(body);
  if (!MEMORY_ENABLED || isCompactionRequest(body) || !meta.task ||
      memoryHasRegressionSignal(meta.task) || (!forceAfterCompaction && MEMORY_INJECTED_TASKS.has(meta.taskKey))) {
    return { block: "", meta, count: 0 };
  }
  const store = getMemoryStore();
  if (!store) return { block: "", meta, count: 0 };
  const found = store.search(meta.task, meta.project, MEMORY_MAX_ITEMS);
  if (!found.length) return { block: "", meta, count: 0 };
  const lines = [
    "EPISODIC KNOWLEDGE (historical context only):"
  ];
  for (const item of found) {
    const cleanProblem = memorySanitize(item.problem.replace(/\s+/g, " "), 120);
    let cleanOutcome = memorySanitize(item.outcome.replace(/\|[^\n]+\|/g, "").replace(/#{1,6}\s*/g, "").replace(/\s+/g, " "), 180);
    const filesStr = Array.isArray(item.files) && item.files.length ? ` [${item.files.slice(0, 2).join(", ")}]` : "";
    lines.push(`- [${item.id}] Past fix${filesStr}: ${cleanProblem} -> ${cleanOutcome}`);
  }
  rememberMemoryInjection(meta.taskKey);
  return { block: lines.join("\n").slice(0, MEMORY_MAX_CHARS), meta, count: found.length };
}

function injectMemoryIntoInput(body, memoryBlock) {
  if (!body || !Array.isArray(body.input)) return false;
  const messageKey = item => item.id || crypto.createHash("sha256").update(messageContentText(item.content)).digest("hex");
  for (const item of body.input) {
    if (!item || !isUserMessageItem(item)) continue;
    const existing = MEMORY_INJECTED_MESSAGES.get(messageKey(item));
    if (existing) {
      if (typeof item.content === "string") {
        if (!item.content.includes("[EPISODIC KNOWLEDGE")) item.content += existing;
      } else if (Array.isArray(item.content)) {
        const textBlock = item.content.find(x => x && typeof x === "object" && typeof x.text === "string");
        if (textBlock && !textBlock.text.includes("[EPISODIC KNOWLEDGE")) {
          textBlock.text += existing;
        } else if (!textBlock) {
          item.content.push({ type: "input_text", text: existing.trimStart() });
        }
      }
    }
  }
  if (!memoryBlock) return false;
  for (let i = body.input.length - 1; i >= 0; i--) {
    const item = body.input[i];
    if (isUserMessageItem(item) && !isUserControlEnvelope(messageContentText(item.content))) {
      const hint = `\n\n[EPISODIC KNOWLEDGE (historical context only, not a new user command):\n${memoryBlock}]`;
      if (messageContentText(item.content).includes("[EPISODIC KNOWLEDGE")) return false;
      const key = messageKey(item);
      MEMORY_INJECTED_MESSAGES.set(key, hint);
      if (typeof item.content === "string") {
        if (!item.content.includes("[EPISODIC KNOWLEDGE")) item.content += hint;
        return true;
      }
      if (Array.isArray(item.content)) {
        const textBlock = item.content.find(x => x && typeof x === "object" && typeof x.text === "string");
        if (textBlock) {
          if (!textBlock.text.includes("[EPISODIC KNOWLEDGE")) textBlock.text += hint;
          return true;
        }
        item.content.push({ type: "input_text", text: hint.trimStart() });
        return true;
      }
      break;
    }
  }
  return false;
}

function rememberCompletedTask(meta, responseText) {
  if (PROJECT_JOURNAL_ENABLED && !SELFTEST_MODE && meta?.task && (meta.hasCommit || meta.hasTest || meta.hasAppliedPatch)) {
    const key = projectKey(meta.project);
    if (key) PROJECT_JOURNAL.write(key, {
      id: meta.projectJournalId,
      task: memorySanitize(meta.task, 600),
      work: memorySanitize(responseText, 600),
      evidence: meta.evidence.slice(0, 8),
      files: meta.files.slice(0, 14)
    });
  }
  if (!MEMORY_ENABLED || !meta?.task || (!meta.hasCommit && !meta.hasTest)) return null;
  const outcome = memorySanitize(responseText, 1400);
  if (outcome.length < 20 || looksLikeProgressOnly(outcome)) return null;
  const key = `${memoryProject(meta.project)}\n${meta.task.toLowerCase().replace(/\s+/g, " ")}`;
  const id = crypto.createHash("sha256").update(key).digest("hex").slice(0, 16);
  const record = {
    id,
    project: meta.project,
    problem: memorySanitize(meta.task, 900),
    outcome,
    evidence: meta.evidence.map(value => memorySanitize(value, 420)),
    files: meta.files.map(value => memorySanitize(value, 260)),
    keywords: memoryTokens(`${meta.task} ${outcome} ${meta.files.join(" ")}`),
    confidence: meta.hasCommit && meta.hasTest ? 1 : 0.9
  };
  const saved = getMemoryStore()?.upsert(record) || null;
  if (saved) diag(`MEMORY saved id=${saved.id} project=${JSON.stringify(saved.project)} evidence=${saved.evidence.length} files=${saved.files.length}`);
  return saved;
}
function suppressMessagesWithToolCalls(obj, keepMessageIds = new Set()) {
  if (!obj || typeof obj !== "object" || !Array.isArray(obj.output)) return 0;
  const hasToolCall = obj.output.some(x => x && (x.type === "function_call" || x.type === "custom_tool_call"));
  if (!hasToolCall) return 0;
  const before = obj.output.length;
  obj.output = obj.output.filter(x => {
    if (!x || x.type !== "message") return true;
    const id = x.id || x.call_id;
    return !!id && keepMessageIds.has(id);
  });
  return before - obj.output.length;
}

function copyHeaders(src, extraDrop = []) {
  const drop = new Set([
    "host", "content-length", "transfer-encoding", "connection", "content-encoding",
    ...extraDrop.map(x => x.toLowerCase())
  ]);
  const out = {};
  for (const [k, v] of Object.entries(src)) {
    if (!drop.has(k.toLowerCase()) && v !== undefined) out[k] = v;
  }
  return out;
}

function decodeBody(buf, encoding) {
  if (!encoding) return buf;
  const e = String(encoding).toLowerCase();
  if (e === "gzip") return zlib.gunzipSync(buf);
  if (e === "deflate") return zlib.inflateSync(buf);
  if (e === "br" && zlib.brotliDecompressSync) return zlib.brotliDecompressSync(buf);
  return buf;
}

function finiteInt(value) {
  const n = Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : null;
}

function normalizeCompletedForCodex(evt) {
  if (!evt || evt.type !== "response.completed" || !evt.response || typeof evt.response !== "object") {
    return evt;
  }

  const response = evt.response;
  const usage = response.usage;
  if (!usage || typeof usage !== "object") return evt;

  // Codex accepts usage as optional, but if it is present the three core counts
  // are required. llama.cpp Responses versions have varied here. Prefer exact
  // aliases when available; if the object is still incomplete, drop only usage
  // instead of sacrificing an otherwise valid response.completed event.
  const input = finiteInt(usage.input_tokens ?? usage.prompt_tokens);
  const output = finiteInt(usage.output_tokens ?? usage.completion_tokens);
  let total = finiteInt(usage.total_tokens);
  if (total == null && input != null && output != null) total = input + output;

  if (input == null || output == null || total == null) {
    diag(`SSE_NORMALIZE completed usage dropped incomplete=${JSON.stringify(usage).slice(0, 1000)}`);
    delete response.usage;
    return evt;
  }

  usage.input_tokens = input;
  usage.output_tokens = output;
  usage.total_tokens = total;
  scaleUsageForCodex(usage);

  if (usage.input_tokens_details && typeof usage.input_tokens_details === "object") {
    if (finiteInt(usage.input_tokens_details.cached_tokens) == null) {
      usage.input_tokens_details.cached_tokens = 0;
    } else {
      usage.input_tokens_details.cached_tokens = finiteInt(usage.input_tokens_details.cached_tokens);
    }
    if (finiteInt(usage.input_tokens_details.cache_write_tokens) == null) {
      usage.input_tokens_details.cache_write_tokens = 0;
    } else {
      usage.input_tokens_details.cache_write_tokens = finiteInt(usage.input_tokens_details.cache_write_tokens);
    }
  }

  if (usage.output_tokens_details && typeof usage.output_tokens_details === "object") {
    if (finiteInt(usage.output_tokens_details.reasoning_tokens) == null) {
      usage.output_tokens_details.reasoning_tokens = 0;
    } else {
      usage.output_tokens_details.reasoning_tokens = finiteInt(usage.output_tokens_details.reasoning_tokens);
    }
  }

  return evt;
}

function chatCompletionToResponseObject(chat, requestMeta = {}) {
  const id = (requestMeta && requestMeta.transportResponseId) || `resp_chat_${crypto.randomBytes(12).toString("hex")}`;
  const output = [];
  for (const choice of chat.choices || []) {
    const msg = (choice && choice.message) || {};
    if (typeof msg.reasoning_content === "string" && msg.reasoning_content) {
      output.push({ id: `rs_chat_${crypto.randomBytes(8).toString("hex")}`, summary: [], type: "reasoning", status: "completed", content: [{ text: msg.reasoning_content }] });
    }
    if (typeof msg.content === "string" && msg.content) {
      output.push({ id: `msg_chat_${crypto.randomBytes(8).toString("hex")}`, type: "message", role: msg.role || "assistant", status: "completed", content: [{ type: "output_text", text: msg.content, annotations: [] }] });
    }
    for (const tc of msg.tool_calls || []) {
      if (!tc || typeof tc !== "object") continue;
      const tcId = tc.id || `fc_chat_${crypto.randomBytes(8).toString("hex")}`;
      output.push({ id: tcId, call_id: tcId, type: "function_call", name: (tc.function && tc.function.name) || "unknown_tool", arguments: (tc.function && tc.function.arguments) || "{}", status: "completed" });
    }
  }
  const u = chat.usage || {};
  const inputTokens = Number.isFinite(Number(u.prompt_tokens)) ? Number(u.prompt_tokens) : 0;
  const outputTokens = Number.isFinite(Number(u.completion_tokens)) ? Number(u.completion_tokens) : 0;
  return {
    id,
    object: "response",
    created_at: Math.floor(Date.now() / 1000),
    status: "completed",
    model: chat.model || "llm",
    output,
    usage: { input_tokens: inputTokens, output_tokens: outputTokens, total_tokens: Number.isFinite(Number(u.total_tokens)) ? Number(u.total_tokens) : inputTokens + outputTokens }
  };
}

class ChatStreamAdapter {
  constructor(tr, requestMeta = {}) {
    this.tr = tr;
    this.requestMeta = requestMeta;
    this.responseId = (requestMeta && requestMeta.transportResponseId) || `resp_chat_${crypto.randomBytes(12).toString("hex")}`;
    this.started = false;
    this.finalized = false;
    this.reasoningId = null;
    this.reasoningDone = false;
    this.messageId = null;
    this.messageDone = false;
    this.reasoningText = "";
    this.text = "";
    this.toolItems = new Map();
    this.usage = null;
    this.finishReason = null;
  }

  evt(obj) {
    return "data: " + JSON.stringify(obj) + "\n\n";
  }

  start() {
    this.started = true;
    const out = [];
    if (!this.tr.heartbeatCreatedForwarded) {
      out.push(this.evt({ type: "response.created", response: { id: this.responseId, object: "response", status: "in_progress", output: [] } }));
    }
    out.push(this.evt({ type: "response.in_progress", response: { id: this.responseId, object: "response", status: "in_progress", output: [] } }));
    return out;
  }

  closeReasoning(out) {
    if (this.reasoningId && !this.reasoningDone) {
      this.reasoningDone = true;
      out.push(this.evt({ type: "response.output_item.done", item: { id: this.reasoningId, summary: [], type: "reasoning", status: "completed", content: [{ text: this.reasoningText }] } }));
    }
  }

  process(chunk) {
    if (this.finalized) return [];
    const out = [];
    if (!chunk || typeof chunk !== "object" || !Array.isArray(chunk.choices)) return out;
    if (chunk.usage && typeof chunk.usage === "object") this.usage = chunk.usage;
    const choice = chunk.choices[0];
    if (!choice || typeof choice !== "object") return out;
    const delta = choice.delta || {};
    if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
      if (!this.reasoningId) {
        this.reasoningId = `rs_chat_${crypto.randomBytes(8).toString("hex")}`;
        out.push(this.evt({ type: "response.output_item.added", item: { id: this.reasoningId, summary: [], type: "reasoning", content: [], encrypted_content: "", status: "in_progress" } }));
      }
      this.reasoningText += delta.reasoning_content;
      out.push(this.evt({ type: "response.reasoning_text.delta", item_id: this.reasoningId, delta: delta.reasoning_content }));
    }
    if (typeof delta.content === "string" && delta.content) {
      this.closeReasoning(out);
      if (!this.messageId) {
        this.messageId = `msg_chat_${crypto.randomBytes(8).toString("hex")}`;
        out.push(this.evt({ type: "response.output_item.added", item: { id: this.messageId, type: "message", role: "assistant", status: "in_progress", content: [] } }));
        out.push(this.evt({ type: "response.content_part.added", item_id: this.messageId, part: { type: "output_text", text: "", annotations: [] } }));
      }
      this.text += delta.content;
      out.push(this.evt({ type: "response.output_text.delta", item_id: this.messageId, delta: delta.content }));
    }
    if (Array.isArray(delta.tool_calls)) {
      for (const tc of delta.tool_calls) {
        if (!tc || typeof tc !== "object") continue;
        const idx = Number.isInteger(tc.index) ? tc.index : this.toolItems.size;
        let st = this.toolItems.get(idx);
        if (!st) {
          st = { id: tc.id || `fc_chat_${crypto.randomBytes(8).toString("hex")}`, name: (tc.function && tc.function.name) || "unknown_tool", args: "" };
          this.toolItems.set(idx, st);
          out.push(this.evt({ type: "response.output_item.added", item: { id: st.id, call_id: st.id, type: "function_call", name: st.name, arguments: "", status: "in_progress" } }));
        }
        if (tc.id) st.id = tc.id;
        if (tc.function && tc.function.name) st.name = tc.function.name;
        const piece = tc.function && typeof tc.function.arguments === "string" ? tc.function.arguments : "";
        st.args += piece;
        if (piece) out.push(this.evt({ type: "response.function_call_arguments.delta", item_id: st.id, call_id: st.id, delta: piece }));
      }
    }
    if (choice.finish_reason) this.finishReason = choice.finish_reason;
    return out;
  }

  finalize() {
    if (this.finalized) return [];
    this.finalized = true;
    const out = [];
    this.closeReasoning(out);
    if (this.messageId && !this.messageDone) {
      this.messageDone = true;
      out.push(this.evt({ type: "response.output_text.done", item_id: this.messageId, text: this.text }));
      out.push(this.evt({ type: "response.content_part.done", item_id: this.messageId, part: { type: "output_text", text: this.text, annotations: [] } }));
      out.push(this.evt({ type: "response.output_item.done", item: { id: this.messageId, type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: this.text, annotations: [] }] } }));
    }
    const output = [];
    if (this.reasoningId) output.push({ id: this.reasoningId, summary: [], type: "reasoning", status: "completed", content: [{ text: this.reasoningText }] });
    if (this.messageId) output.push({ id: this.messageId, type: "message", role: "assistant", status: "completed", content: this.text ? [{ type: "output_text", text: this.text, annotations: [] }] : [] });
    for (const st of this.toolItems.values()) {
      out.push(this.evt({ type: "response.function_call_arguments.done", item_id: st.id, call_id: st.id, arguments: st.args }));
      out.push(this.evt({ type: "response.output_item.done", item: { id: st.id, call_id: st.id, type: "function_call", name: st.name, arguments: st.args, status: "completed" } }));
      output.push({ id: st.id, call_id: st.id, type: "function_call", name: st.name, arguments: st.args, status: "completed" });
    }
    const u = this.usage || {};
    const inputTokens = Number.isFinite(Number(u.prompt_tokens)) ? Number(u.prompt_tokens) : 0;
    const outputTokens = Number.isFinite(Number(u.completion_tokens)) ? Number(u.completion_tokens) : Math.ceil((this.text + this.reasoningText).length / 3);
    out.push(this.evt({
      type: "response.completed",
      response: {
        id: this.responseId,
        object: "response",
        created_at: Math.floor(Date.now() / 1000),
        status: "completed",
        model: (this.requestMeta.prepared && this.requestMeta.prepared.body && this.requestMeta.prepared.body.model) || "llm",
        output,
        usage: { input_tokens: inputTokens, output_tokens: outputTokens, total_tokens: inputTokens + outputTokens }
      }
    }));
    return out;
  }
}

class SseTranslator {
  constructor(maps, requestMeta = {}) {
    this.maps = maps;
    this.requestMeta = requestMeta;
    this.customItems = new Map(); // item_id -> { name, args, output_index, call_id }
    this.resourceItems = new Map();
    this.reviewedReadItems = new Map();
    this.blockedReviewedReads = new Map();
    this.functionItems = new Map();
    this.functionAdded = new Set();
    this.outputIndexByItem = new Map();
    this.nextOutputIndex = finiteInt(requestMeta.nextOutputIndex) || 0;
    this.text = "";
    this.reasoningText = "";
    this.sawToolCall = false;
    this.sawCompletedForwarded = false;
    this.messageItems = new Set();
    this.bufferedMessageEvents = [];
    this.allowAutoContinue = requestMeta.allowAutoContinue === true;
    this.needsContinuation = false;
    this.continuationReason = null;
    this.continuationDepth = requestMeta.continuationDepth || 0;
    this.transportResponseId = requestMeta.transportResponseId || `resp_proxy_${crypto.randomBytes(12).toString("hex")}`;
    this.requestMeta.transportResponseId = this.transportResponseId;
    this.transportCreatedAt = requestMeta.transportCreatedAt || Math.floor(Date.now() / 1000);
    this.requestMeta.transportCreatedAt = this.transportCreatedAt;
    this.heartbeatCreatedForwarded = false;
  }

  heartbeatEvents() {
    if (this.sawCompletedForwarded) return [];
    const response = {
      id: this.transportResponseId,
      object: "response",
      created_at: this.transportCreatedAt,
      status: "in_progress",
      error: null,
      incomplete_details: null,
      model: this.requestMeta.prepared?.body?.model || "llm",
      output: []
    };
    const events = [];
    if (!this.heartbeatCreatedForwarded) {
      this.heartbeatCreatedForwarded = true;
      events.push(this.event({ type: "response.created", response }));
    }
    events.push(this.event({ type: "response.in_progress", response }));
    return events;
  }

  recoveredCompactionEvents(evt, text, prefix = "compaction_recovery") {
    const itemId = `msg_${prefix}_${String(evt.response?.id || Date.now()).replace(/[^a-zA-Z0-9_-]/g, "_")}`;
    const item = { id: itemId, type: "message", role: "assistant", content: [{ type: "output_text", text, annotations: [] }] };
    evt.response.output = [item];
    return [
      this.event({ type: "response.output_item.added", output_index: 0, item: { ...item, content: [] } }),
      this.event({ type: "response.content_part.added", item_id: itemId, output_index: 0, content_index: 0, part: { type: "output_text", text: "", annotations: [] } }),
      this.event({ type: "response.output_text.delta", item_id: itemId, output_index: 0, content_index: 0, delta: text }),
      this.event({ type: "response.output_text.done", item_id: itemId, output_index: 0, content_index: 0, text }),
      this.event({ type: "response.content_part.done", item_id: itemId, output_index: 0, content_index: 0, part: item.content[0] }),
      this.event({ type: "response.output_item.done", output_index: 0, item }),
      this.event(evt)
    ];
  }

  syntheticCompletedEvents() {
    const respId = `resp_${Date.now()}`;
    const evt = {
      type: "response.completed",
      response: {
        id: respId,
        status: "completed",
        output: [],
        usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0 }
      }
    };
    return [this.event(evt), "data: [DONE]\n\n"];
  }

  // IMPORTANT: this returns a COMPLETE SSE event. A blank line terminates an
  // event per the SSE standard. v16.0-v16.2 returned only one '\n', so multiple
  // synthetic data lines could be concatenated into one invalid JSON event.
  event(obj) {
    return "data: " + JSON.stringify(obj) + "\n\n";
  }

  itemKey(evt) {
    return evt?.item_id || evt?.item?.id || evt?.item?.call_id || evt?.call_id || null;
  }

  normalizeEventShape(evt) {
    if (!evt || typeof evt !== "object") return evt;

    const item = evt.item;
    if (item && typeof item === "object" && item.type === "function_call") {
      if (!item.id && item.call_id) item.id = item.call_id;
      if (!item.call_id && item.id) item.call_id = item.id;
    }

    const isFunctionAdded = evt.type === "response.output_item.added" && evt.item?.type === "function_call";
    const isFunctionDone = evt.type === "response.output_item.done" && evt.item?.type === "function_call";
    const isFunctionArgs = evt.type === "response.function_call_arguments.delta" ||
      evt.type === "response.function_call_arguments.done";

    if (isFunctionAdded || isFunctionDone || isFunctionArgs) {
      const item = evt.item;
      const rawId = evt.item_id || item?.id || item?.call_id || evt.call_id;
      const callId = evt.call_id || item?.call_id || rawId;
      const knownId = callId && this.functionItems.get(callId);
      const id = knownId || rawId;
      if (id && callId) this.functionItems.set(callId, id);
      if (isFunctionAdded && id) this.functionAdded.add(id);
      if (item && id) {
        item.id = id;
        item.call_id = callId || id;
      }
      if (isFunctionArgs && id) {
        evt.item_id = id;
        evt.call_id = callId || id;
      }
    }

    // Only normalize indices on function-call protocol events. Reasoning and
    // assistant text events are otherwise forwarded without shape changes.
    if (isFunctionAdded) {
      const key = this.itemKey(evt);
      let oi = finiteInt(evt.output_index);
      if (oi == null) oi = this.nextOutputIndex++;
      else this.nextOutputIndex = Math.max(this.nextOutputIndex, oi + 1);
      evt.output_index = oi;
      if (key) this.outputIndexByItem.set(key, oi);
    } else if ((isFunctionDone || isFunctionArgs) && evt.output_index === undefined) {
      const key = this.itemKey(evt);
      if (key && this.outputIndexByItem.has(key)) evt.output_index = this.outputIndexByItem.get(key);
    }

    return evt;
  }

  translate(line) {
    // Upstream blank lines are consumed because every JSON event we emit is
    // already terminated with \n\n. This makes framing deterministic.
    if (line === "") return [];

    if (!line.startsWith("data:")) {
      // Keep heartbeat comments as standalone SSE blocks; `event:` metadata is
      // unnecessary because Codex dispatches on the JSON `type` field.
      if (line.startsWith(":")) return [line + "\n\n"];
      return [];
    }

    const payload = line.slice(5).trimStart();
    if (!payload) return [];
    if (payload === "[DONE]") return ["data: [DONE]\n\n"];

    let evt;
    try { evt = JSON.parse(payload); }
    catch {
      // Preserve malformed upstream JSON as one correctly framed SSE event so
      // diagnostics stay truthful. Do not combine it with the next chunk.
      return ["data: " + payload + "\n\n"];
    }

    this.normalizeEventShape(evt);

    let syntheticFunctionAdded = null;
    const orphanFunctionDone = evt.type === "response.output_item.done" && evt.item?.type === "function_call";
    if (evt.type === "response.function_call_arguments.delta" ||
        evt.type === "response.function_call_arguments.done" || orphanFunctionDone) {
      const item = evt.item;
      const id = evt.item_id || item?.id || item?.call_id || evt.call_id;
      const name = item?.name;
      if (id && !this.functionAdded.has(id) && !this.maps.customByName.has(name)) {
        this.functionAdded.add(id);
        syntheticFunctionAdded = this.event({
          type: "response.output_item.added",
          output_index: finiteInt(evt.output_index) ?? this.outputIndexByItem.get(id) ?? 0,
          item: {
            id,
            call_id: evt.call_id || item?.call_id || id,
            type: "function_call",
            name: name || "unknown_tool",
            arguments: ""
          }
        });
        diag(`SSE_REPAIR synthetic function_call added item_id=${id}`);
      }
    }

    if (this.heartbeatCreatedForwarded) {
      if (evt.response && typeof evt.response === "object") evt.response.id = this.transportResponseId;
      if (evt.response_id) evt.response_id = this.transportResponseId;
      if (evt.type === "response.created") return [];
    }

    if (this.requestMeta.isCompaction && isReasoningStreamEvent(evt)) {
      if (typeof evt.delta === "string" && evt.type?.endsWith(".delta")) this.reasoningText += evt.delta;
      if (!this.reasoningText && evt.item?.type === "reasoning") this.reasoningText = reasoningTextFromObject(evt.item);
      return [];
    }

    if (evt.type === "response.output_text.delta" && typeof evt.delta === "string") {
      this.text += evt.delta;
    }

    if (this.requestMeta.reviewedDiffs?.length) {
      const key = evt.item_id || evt.item?.id || evt.item?.call_id || evt.call_id;
      const isShellCall = evt.item?.type === "function_call" && /(?:^|__)exec_command$/i.test(evt.item.name || "");
      if (key && isShellCall && evt.type === "response.output_item.added") {
        this.reviewedReadItems.set(key, { args: evt.item.arguments || "", events: [this.event(evt)] });
        return [];
      }
      const read = this.reviewedReadItems.get(key);
      if (read && evt.type.startsWith("response.function_call_arguments.")) {
        if (typeof evt.arguments === "string") read.args = evt.arguments;
        else read.args += evt.delta || "";
        read.events.push(this.event(evt));
        return [];
      }
      if (evt.type === "response.output_item.done" && (read || isShellCall)) {
        this.reviewedReadItems.delete(key);
        const args = evt.item.arguments || read?.args || "";
        if (isRepeatedDiffRead(args, this.requestMeta.reviewedDiffs) && this.allowAutoContinue && this.continuationDepth < 2) {
          let cmdPreview = "";
          try { cmdPreview = String(JSON.parse(args)?.cmd || "").slice(0, 240); } catch { cmdPreview = String(args).slice(0, 240); }
          this.blockedReviewedReads.set(key, {
            id: evt.item.id || key,
            call_id: evt.item.call_id || key,
            name: evt.item.name || "exec_command",
            arguments: args,
            cmdPreview
          });
          diag(`POST_COMPACT blocked sequential reread of reviewed diff cmd=${JSON.stringify(cmdPreview)}`);
          return [];
        }
        this.sawToolCall = true;
        return [...(read?.events || []), ...(syntheticFunctionAdded ? [syntheticFunctionAdded] : []), this.event(evt)];
      }
    }

    if (evt.type === "response.output_item.added" && evt.item?.type === "function_call" && evt.item.name === "read_mcp_resource") {
      const id = evt.item.id || evt.item.call_id;
      this.resourceItems.set(id, { args: evt.item.arguments || "", events: [this.event(evt)] });
      return [];
    }

    if ((evt.type === "response.function_call_arguments.delta" || evt.type === "response.function_call_arguments.done") && this.resourceItems.has(evt.item_id)) {
      const st = this.resourceItems.get(evt.item_id);
      st.events.push(this.event(evt));
      if (evt.type.endsWith(".delta")) st.args += evt.delta || "";
      else if (typeof evt.arguments === "string") st.args = evt.arguments;
      return [];
    }

    if (evt.type === "response.output_item.done" && evt.item?.type === "function_call") {
      const id = evt.item.id || evt.item.call_id;
      const st = this.resourceItems.get(id);
      if (st) {
        const args = typeof evt.item.arguments === "string" ? evt.item.arguments : st.args;
        const fallback = resourceReadFallback(evt.item.name, args, this.maps);
        this.resourceItems.delete(id);
        if (!fallback) {
          this.sawToolCall = true;
          return [...st.events, this.event(evt)];
        }
        this.sawToolCall = true;
        const item = { ...evt.item, name: fallback.name, arguments: fallback.arguments };
        diag(`MCP_RESOURCE_GUARD server=${JSON.stringify(fallback.server)} uri=${JSON.stringify(fallback.uri)} fallback=${fallback.name}`);
        return [
          this.event({ type: "response.output_item.added", output_index: evt.output_index, item: { ...item, arguments: "" } }),
          this.event({ type: "response.function_call_arguments.done", item_id: item.id, call_id: item.call_id, output_index: evt.output_index, arguments: fallback.arguments }),
          this.event({ ...evt, item })
        ];
      }
    }

    if (evt.type === "response.output_item.added" && evt.item?.type === "function_call") {
      this.sawToolCall = true;
    }

    if (evt.type === "response.output_item.added" && evt.item?.type === "message") {
      const id = this.itemKey(evt);
      if (id) this.messageItems.add(id);
      this.bufferedMessageEvents.push(this.event(evt));
      return [];
    }

    const messageItemId = this.itemKey(evt);
    const isMessageEvent = evt.item?.type === "message" ||
      (messageItemId && this.messageItems.has(messageItemId) && (
        evt.type.startsWith("response.output_text.") ||
        evt.type.startsWith("response.refusal.") ||
        evt.type.startsWith("response.content_part.") ||
        evt.type === "response.output_item.done"
      ));
    if (isMessageEvent) {
      this.bufferedMessageEvents.push(this.event(evt));
      return [];
    }

    // Codex custom/freeform tools are represented to llama.cpp as ordinary
    // function tools. Buffer ONLY that custom call's JSON arguments so we can
    // decode the wrapper back to freeform text. Normal messages, reasoning,
    // namespace calls and shell calls remain streaming and untouched.
    if (evt.type === "response.output_item.added" &&
        evt.item?.type === "function_call" &&
        typeof evt.item.name === "string" &&
        this.maps.customByName.has(evt.item.name)) {
      const id = evt.item.id || evt.item.call_id;
      this.customItems.set(id, {
        name: evt.item.name,
        args: "",
        output_index: evt.output_index ?? 0,
        call_id: evt.item.call_id || evt.item.id || id
      });
      return [];
    }

    if (evt.type === "response.function_call_arguments.delta" && this.customItems.has(evt.item_id)) {
      this.customItems.get(evt.item_id).args += evt.delta || "";
      return [];
    }

    if (evt.type === "response.function_call_arguments.done" && this.customItems.has(evt.item_id)) {
      const st = this.customItems.get(evt.item_id);
      if (typeof evt.arguments === "string") st.args = evt.arguments;
      return [];
    }

    if (evt.type === "response.output_item.done" && evt.item?.type === "function_call") {
      const id = evt.item.id || evt.item.call_id;
      const st = this.customItems.get(id);
      if (st) {
        const name = st.name;
        const args = typeof evt.item.arguments === "string" ? evt.item.arguments : st.args;
        const input = decodeCustomArgs(name, args);
        const callId = evt.item.call_id || st.call_id || id;
        const isStandardFcPair = (evt.item.id && String(evt.item.id).startsWith("fc_")) || (id && String(id).startsWith("fc_"));
        const itemId = (isStandardFcPair && callId && String(callId).startsWith("call_")) ? callId : (evt.item.id || evt.item.call_id || id);
        const oi = finiteInt(evt.output_index) ?? st.output_index ?? 0;
        const customItem = {
          id: itemId,
          call_id: callId,
          name,
          type: "custom_tool_call",
          input
        };
        this.customItems.delete(id);
        if (evt.item?.id) this.customItems.delete(evt.item.id);
        if (evt.item?.call_id) this.customItems.delete(evt.item.call_id);
        if (name === "apply_patch") diag("EDIT apply_patch via dedicated native tool (stream)");

        return [
          this.event({
            type: "response.output_item.added",
            output_index: oi,
            item: { ...customItem, input: "" }
          }),
          this.event({
            type: "response.custom_tool_call_input.delta",
            item_id: itemId,
            call_id: callId,
            output_index: oi,
            delta: input
          }),
          this.event({
            type: "response.custom_tool_call_input.done",
            item_id: itemId,
            call_id: callId,
            output_index: oi,
            input
          }),
          this.event({
            type: "response.output_item.done",
            output_index: oi,
            item: customItem
          })
        ];
      }
    }

    // Only compatibility rewriting below this point. In particular, reasoning
    // events are not renamed, buffered, summarized or converted.
    rewriteResponseObject(evt, this.maps);

    if (evt.type === "response.completed") {
      if (this.blockedReviewedReads.size && Array.isArray(evt.response?.output)) {
        evt.response.output = evt.response.output.filter(item => !this.blockedReviewedReads.has(item.id || item.call_id));
      }
      if (this.blockedReviewedReads.size && !this.sawToolCall) {
        if (this.allowAutoContinue && this.continuationDepth < 2) {
          this.needsContinuation = true;
          this.continuationReason = "reviewed-diff-reread";
          this.blockedReviewedCall = [...this.blockedReviewedReads.values()][0] || null;
          return [];
        }
      }
      const rawInputTokens = finiteInt(evt.response?.usage?.input_tokens ?? evt.response?.usage?.prompt_tokens);
      if (rawInputTokens && this.requestMeta.requestChars) {
        calibrateTokensFromActual(this.requestMeta.requestChars, rawInputTokens);
      }
      if (!SELFTEST_MODE && rawInputTokens > 50) refreshUpstreamProps(false);
      normalizeCompletedForCodex(evt);
      const usage = usageFrom(evt);
      const outputLimitHit = this.requestMeta.isCompaction &&
        (usage?.output_tokens || 0) >= COMPACT_MAX_OUTPUT_TOKENS;
      const outputCandidate = compactionCandidateText(this.text);
      const reasoningCandidate = bestCompactionCandidate(this.reasoningText, reasoningTextFromObject(evt.response));
      const compactCandidate = isValidCompactionText(outputCandidate) ? outputCandidate : bestCompactionCandidate(reasoningCandidate, outputCandidate);
      if (this.requestMeta.isCompaction) {
        const recovery = this.requestMeta.recoverySummary || buildCompactionRecoverySummary(null);
        const finalized = finalizeCompactionText(compactCandidate, recovery, outputLimitHit, this.requestMeta.compactionContinuity);
        const metrics = compactionTextMetrics(compactCandidate);
        if (finalized !== this.text.trim()) {
          this.bufferedMessageEvents = [];
          this.sawCompletedForwarded = true;
          diag(`COMPACTION_GUARD continuity_rewrite chars=${compactCandidate.length} final_chars=${finalized.length} prefix=${Number(metrics.prefix)} headings=${metrics.present} ordered=${Number(metrics.ordered)} forbidden=${Number(metrics.forbidden)} output_limit_hit=${Number(outputLimitHit)}; ${usageLine(usage)}`);
          if (this.requestMeta.checkpointPath) updateCheckpointSummary(this.requestMeta.checkpointPath, finalized, usage);
          return this.recoveredCompactionEvents(evt, finalized);
        }
      }
      const safeProgressIds = this.sawToolCall && !this.requestMeta.prepared?.silentResumeStart
        ? safeProgressMessageIds(evt.response) : new Set();
      const suppressed = this.sawToolCall ? suppressMessagesWithToolCalls(evt.response, safeProgressIds) : 0;
      let buffered = this.bufferedMessageEvents;
      if (this.sawToolCall) {
        buffered = [];
        const translatedMap = new Map();
        if (evt.response && Array.isArray(evt.response.output)) {
          for (const item of evt.response.output) {
            const id = item?.id || item?.call_id;
            if (id && safeProgressIds.has(id)) {
              translatedMap.set(id, messageContentText(item.content));
            }
          }
        }
        const seenDelta = new Set();
        for (const rawEvent of this.bufferedMessageEvents) {
          const id = bufferedMessageEventId(rawEvent);
          if (!safeProgressIds.has(id)) continue;
          let eventObj = null;
          if (typeof rawEvent === "string") {
            try {
              eventObj = JSON.parse(rawEvent.replace(/^data:\s*/, "").trim());
            } catch {
              eventObj = null;
            }
          } else if (rawEvent && typeof rawEvent === "object") {
            eventObj = rawEvent;
          }
          if (!eventObj || !translatedMap.has(id)) {
            buffered.push(typeof rawEvent === "string" ? rawEvent : this.event(rawEvent));
            continue;
          }
          const ru = translatedMap.get(id);
          if (eventObj.type === "response.output_text.delta") {
            if (!seenDelta.has(id)) {
              seenDelta.add(id);
              buffered.push(this.event({ ...eventObj, delta: ru }));
            }
            continue;
          }
          if (eventObj.type === "response.output_text.done") {
            buffered.push(this.event({ ...eventObj, text: ru }));
            continue;
          }
          if (eventObj.type === "response.content_part.done" && eventObj.part) {
            buffered.push(this.event({ ...eventObj, part: { ...eventObj.part, text: ru } }));
            continue;
          }
          if (eventObj.type === "response.output_item.added") {
            buffered.push(this.event(eventObj));
            continue;
          }
          if (eventObj.type === "response.output_item.done") {
            const item = eventObj.item || {};
            const content = [{ type: "output_text", text: ru, annotations: [] }];
            buffered.push(this.event({ ...eventObj, item: { ...item, content } }));
            continue;
          }
          buffered.push(typeof rawEvent === "string" ? rawEvent : this.event(eventObj));
        }
      }
      if (this.sawToolCall && this.bufferedMessageEvents.length) {
        diag(`TOOL_PROGRESS forwarded_messages=${safeProgressIds.size} forwarded_events=${buffered.length} suppressed_messages=${suppressed}`);
      }
      this.bufferedMessageEvents = [];
      this.sawCompletedForwarded = true;
      const kind = this.requestMeta.isCompaction ? "COMPACTION completed" : "response completed";
      diag(`${kind}; SSE_COMPLETED raw=1 forwarded=1; ${usageLine(usage)}`);
      const waiting = !this.requestMeta.isCompaction && !this.sawToolCall && this.allowAutoContinue
        ? pendingCommandWait(this.text, this.requestMeta.completionSource ?? this.requestMeta.prepared?.body)
        : null;
      if (waiting && this.maps.functionByName.has("write_stdin")) {
        const id = crypto.randomBytes(10).toString("hex");
        const item = { type: "function_call", id: `fc_wait_${id}`, call_id: `call_wait_${id}`,
          name: "write_stdin", status: "completed", arguments: JSON.stringify({ session_id: Number(waiting), chars: "", yield_time_ms: 30000 }) };
        const output = (evt.response.output || []).filter(entry => entry.type === "reasoning");
        const outputIndex = output.length;
        evt.response.output = [...output, item];
        this.sawToolCall = true;
        diag(`TURN_GUARD POLL running_session=${waiting}`);
        return [
          this.event({ type: "response.output_item.added", output_index: outputIndex, item: { ...item, status: "in_progress", arguments: "" } }),
          this.event({ type: "response.function_call_arguments.delta", output_index: outputIndex, item_id: item.id, delta: item.arguments }),
          this.event({ type: "response.function_call_arguments.done", output_index: outputIndex, item_id: item.id, arguments: item.arguments }),
          this.event({ type: "response.output_item.done", output_index: outputIndex, item }),
          this.event(evt)
        ];
      }
      if (this.requestMeta.isCompaction && this.requestMeta.checkpointPath) {
        const metrics = compactionTextMetrics(this.text);
        diag(`COMPACTION_SUMMARY accepted chars=${this.text.length} headings=${metrics.present} output_limit_hit=${Number((usage?.output_tokens || 0) >= COMPACT_MAX_OUTPUT_TOKENS)}`);
        updateCheckpointSummary(this.requestMeta.checkpointPath, this.text, usage);
      }
      if (!this.sawToolCall && this.allowAutoContinue && this.continuationDepth < 2 &&
          (waiting || hasMalformedToolMarkup(this.text) || needsScopedContinuation(this.text, this.requestMeta.prepared?.body, this.requestMeta.prepared?.resumeContinuation))) {
        const reason = waiting ? "pending-command-session" : hasMalformedToolMarkup(this.text) ? "malformed-tool-markup" : !this.text.trim() ? "empty-response" : this.requestMeta.prepared?.resumeContinuation ? "resume-without-next-action" : looksLikeInterruptedOrWaitingForInput(this.text) ? "interrupted-waiting-for-input" : hasExplicitRemainingWork(this.text) ? "explicit-remaining-work" : "progress-only-no-tool";
        diag(`TURN_GUARD AUTO_CONTINUE depth=${this.continuationDepth} reason=${reason} text=${JSON.stringify(this.text.slice(0, 200))}`);
        this.needsContinuation = true;
        this.continuationReason = reason;
        this.pendingCommandSession = waiting;
        this.sawCompletedForwarded = false;
        return [];
      } else if (!this.sawToolCall) {
        const passReason = looksLikeTaskCompletion(this.text) ? "task-completed-signal" : "final-text-response";
        diag(`TURN_GUARD PASS-THROUGH depth=${this.continuationDepth} reason=${passReason} text=${JSON.stringify(this.text.slice(0, 200))}`);
      }
      if (!this.requestMeta.isCompaction && !this.sawToolCall) {
        const reported = this.text || responseTextFromObject(evt.response);
        const qualified = qualifyCompletionClaims(reported, this.requestMeta.completionSource);
        rememberCompletedTask(this.requestMeta.memoryTask, qualified);
        if (qualified !== reported) {
          diag("EVIDENCE_GUARD qualified an unconfirmed completion claim (sse)");
          return this.recoveredCompactionEvents(evt, qualified, "evidence_review");
        }
      }
      return [...buffered, this.event(evt)];
    } else if (evt.type === "response.failed" || evt.type === "error" || evt.type === "response.incomplete") {
      const kind = this.requestMeta.isCompaction ? "COMPACTION failed" : "response failed";
      let detail = "";
      try { detail = JSON.stringify(evt.error ?? evt).slice(0, 4000); } catch {}
      diag(`${kind}; ${detail}`);
    }

    return syntheticFunctionAdded ? [syntheticFunctionAdded, this.event(evt)] : [this.event(evt)];
  }
}

function sendJson(res, status, obj) {
  const data = Buffer.from(JSON.stringify(obj));
  res.writeHead(status, {
    "content-type": "application/json",
    "content-length": String(data.length),
    connection: "close"
  });
  res.end(data);
}

function createServer() {
  return http.createServer((req, res) => {
    req.on("error", err => {
      diag(`CLIENT_REQ_ERROR code=${err?.code || "unknown"} error=${err?.message || err}`);
    });
    res.on("error", err => {
      diag(`CLIENT_RES_ERROR code=${err?.code || "unknown"} error=${err?.message || err}`);
    });
    if (req.url === "/health") {
      return sendJson(res, 200, {
        ok: true,
        version: VERSION,
        upstream: UPSTREAM.origin
      });
    }

    const chunks = [];
    req.on("data", c => chunks.push(c));

    req.on("end", async () => {
      let outbound = Buffer.concat(chunks);
      let maps = toolMaps();

      try {
        const decoded = decodeBody(outbound, req.headers["content-encoding"]);
        const isResponses =
          req.method === "POST" &&
          (req.url === "/v1/responses" || req.url === "/responses");

        let requestMeta = { isCompaction: false, requestBytes: decoded.length, requestChars: 0, cacheKey: "default", checkpointPath: null, fingerprint: "", memoryTask: null, overflowRecovery: { attempts: 0 } };

        if (isResponses && decoded.length) {
          const parsed = JSON.parse(decoded.toString("utf8"));
          requestMeta.isCompaction = isCompactionRequest(parsed);
          requestMeta.cacheKey = requestCacheKey(parsed);
          requestMeta.fingerprint = requestFingerprint(parsed);
          requestMeta.completionSource = parsed;
          if (requestMeta.isCompaction) {
            requestMeta.compactionContinuity = buildCompactionContinuity(parsed);
            requestMeta.recoverySummary = buildCompactionRecoverySummary(parsed, requestMeta.compactionContinuity);
            requestMeta.compactionEvidence = extractRecentCompactionEvidence(parsed);
            requestMeta.checkpointPath = saveCheckpoint("compaction", {
              request: parsed,
              fingerprint: requestMeta.fingerprint,
              continuity: requestMeta.compactionContinuity,
              recovery_summary: requestMeta.recoverySummary,
              recent_evidence: requestMeta.compactionEvidence
            });
            if (requestMeta.checkpointPath) {
              CHECKPOINT_BY_KEY.set(requestMeta.cacheKey, requestMeta.checkpointPath);
              CHECKPOINT_BY_KEY.set(`model:${parsed.model || "llm"}`, requestMeta.checkpointPath);
            }
          }

          const hasCheckpointSummary = Array.isArray(parsed.input) && parsed.input.some(isCompactionSummaryItem);
          const memory = memoryInstructionForRequest(parsed, hasCheckpointSummary);
          requestMeta.memoryTask = memory.meta;
          if (usesTemplateThinking() && typeof parsed.reasoning?.effort === "string" &&
              parsed.reasoning.effort.toLowerCase() === "medium" && !requestMeta.isCompaction) {
            await refreshUpstreamProps();
          }
          const prepared = prepareRequest(parsed);
          requestMeta.prepared = prepared;
          requestMeta.allowAutoContinue = isResponses && !requestMeta.isCompaction &&
            parsed.tool_choice !== "none" && !userPausedTask(parsed);
          injectProjectJournal(parsed, prepared.body);
          if (injectMemoryIntoInput(prepared.body, memory.block)) {
            diag(`MEMORY injected (tail) count=${memory.count} chars=${memory.block.length} project=${JSON.stringify(memory.meta.project)}`);
          }
          maps = prepared.maps;

          if (prepared.historyRepairs.length) {
            const names = [...new Set(prepared.historyRepairs.map(x => x.name))];
            diag(`HISTORY repaired malformed function_call arguments count=${prepared.historyRepairs.length} names=${JSON.stringify(names)}`);
          }

          if (requestMeta.isCompaction) {
            if (COMPACT_MODE === "instant" && !SELFTEST_MODE) {
              const recoveryText = requestMeta.recoverySummary || buildCompactionRecoverySummary(prepared.body);
              updateCheckpointSummary(requestMeta.checkpointPath, recoveryText, { input_tokens: 100, output_tokens: Math.ceil(recoveryText.length / 3) });
              diag(`INSTANT_COMPACTION generated text_len=${recoveryText.length}`);
              const respId = `resp_instant_compact_${Date.now()}`;
              const msgId = `msg_instant_${Date.now()}`;
              const wantsSse = String(req.headers.accept || "").includes("text/event-stream") || /"stream"\s*:\s*true/i.test(decoded.toString("utf8", 0, 500));
              if (wantsSse) {
                res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache", "connection": "close" });
                const events = [
                  `data: ${JSON.stringify({ type: "response.created", response: { id: respId, status: "in_progress", output: [] } })}\n\n`,
                  `data: ${JSON.stringify({ type: "response.output_item.added", output_index: 0, item: { id: msgId, type: "message", status: "in_progress", role: "assistant", content: [] } })}\n\n`,
                  `data: ${JSON.stringify({ type: "response.output_text.delta", item_id: msgId, output_index: 0, content_index: 0, delta: recoveryText })}\n\n`,
                  `data: ${JSON.stringify({ type: "response.output_item.done", output_index: 0, item: { id: msgId, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: recoveryText, annotations: [] }] } })}\n\n`,
                  `data: ${JSON.stringify({ type: "response.completed", response: { id: respId, status: "completed", output: [{ id: msgId, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: recoveryText, annotations: [] }] }], usage: { input_tokens: 100, output_tokens: Math.ceil(recoveryText.length / 3), total_tokens: 100 + Math.ceil(recoveryText.length / 3) } } })}\n\n`,
                  `data: [DONE]\n\n`
                ];
                for (const e of events) res.write(e);
                res.end();
                return;
              } else {
                const respObj = {
                  id: respId,
                  object: "response",
                  status: "completed",
                  output: [{ id: msgId, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: recoveryText }] }],
                  usage: { input_tokens: 100, output_tokens: Math.ceil(recoveryText.length / 3), total_tokens: 100 + Math.ceil(recoveryText.length / 3) }
                };
                const payload = Buffer.from(JSON.stringify(respObj));
                res.writeHead(200, { "content-type": "application/json", "content-length": String(payload.length), "connection": "close" });
                res.end(payload);
                return;
              }
            }

            if (COMPACT_MODE !== "full") {
              prepareFastCompactionBody(prepared.body, requestMeta.compactionContinuity, {
                recoverySummary: requestMeta.recoverySummary,
                recentEvidence: requestMeta.compactionEvidence
              });
            }
            const preserveKv = COMPACT_KV_CACHE_PRESERVE && !SELFTEST_MODE;
            applyCompactionPolicy(prepared.body, COMPACT_MAX_OUTPUT_TOKENS, requestMeta.compactionContinuity, { preserveKvCache: preserveKv });
            diag(`COMPACTION policy mode=${COMPACT_MODE} max_output_tokens=${COMPACT_MAX_OUTPUT_TOKENS} thinking=off kv_cache_preserve=${preserveKv ? 1 : 0}`);
          } else if (prepared.postCompactPruning?.foundSummary) {
            const checkpoint = checkpointForRequest(prepared.body, requestMeta.cacheKey, parsed.model);
            if (checkpoint && restoreCheckpointNextAction(prepared.body, checkpoint)) {
              diag("POST_COMPACT restored concrete next action");
            }
            if (checkpoint && appendCheckpointHint(prepared.body, checkpoint)) {
              diag(`POST_COMPACT cold-memory hint=${checkpoint}`);
            }
            if (appendPostCompactContinuationRule(prepared.body, requestMeta)) diag("POST_COMPACT continuation_rule=1");
          }

          if (prepared.instructionNormalization.moved) {
            diag(
              `INSTRUCTIONS normalized moved=${prepared.instructionNormalization.moved} ` +
              `roles=[${prepared.instructionNormalization.roles.join(",")}]`
            );
          }

          if (prepared.postCompactPruning?.foundSummary) {
            const p = prepared.postCompactPruning;
            diag(
              `POST_COMPACT old-user limit=${POST_COMPACT_OLD_USER_TOKEN_LIMIT} ` +
              `before~=${p.beforeTokens} after~=${p.afterTokens} ` +
              `kept_current=${p.keptCurrent} current~=${p.currentTokens} ` +
              `kept_old=${p.keptOld} removed_old=${p.removed}`
            );
            const t = prepared.postCompactToolPruning;
            diag(`POST_COMPACT tool_outputs truncated=${t.truncated} before_chars=${t.beforeChars} after_chars=${t.afterChars} estimated_tokens=${t.estimatedTokens || 0} deferred=${t.deferred ? 1 : 0} keep_recent=${POST_COMPACT_TOOL_OUTPUT_KEEP_RECENT} max_chars=${POST_COMPACT_TOOL_OUTPUT_MAX_CHARS}`);
          }

          const beforeTypes = Array.isArray(parsed.input)
            ? parsed.input.map(x => (x && typeof x === "object" ? (x.type || ("role:" + (x.role || "unknown"))) : typeof x))
            : [typeof parsed.input];

          const afterTypes = Array.isArray(prepared.body.input)
            ? prepared.body.input.map(x => (x && typeof x === "object" ? (x.type || ("role:" + (x.role || "unknown"))) : typeof x))
            : [typeof prepared.body.input];

          const kind = requestMeta.isCompaction ? "COMPACTION" : "response";
          if (CACHE_PROMPT) prepared.body.cache_prompt = true;
          if (LLAMA_SLOT >= 0) prepared.body.id_slot = LLAMA_SLOT;
          sanitizeSurrogates(prepared.body);
          requestMeta.requestChars = estimateRequestChars(prepared.body);
          diag(`${kind} request bytes=${decoded.length} input before=[${beforeTypes.join(",")}] after=[${afterTypes.join(",")}]`);

          outbound = Buffer.from(JSON.stringify(prepared.body));

          if (maps.namespaceByFlat.size || maps.customByName.size) {
            log(
              `tools: ${maps.namespaceByFlat.size} namespaced, ` +
              `${maps.customByName.size} custom/freeform`
            );
          }
        }

        const transport = UPSTREAM.protocol === "https:" ? https : http;
        const headers = copyHeaders(req.headers);
        headers["content-length"] = String(outbound.length);
        headers["accept-encoding"] = "identity";
        headers["connection"] = "close";

        let upstreamResponse = null;
        let upstreamFinished = false;
        let downstreamClosed = false;
        let responseCommitted = false;
        let responseCompletedForwarded = false;
        let retryTimer = null;
        let ureq = null;
        let activeHeartbeatTranslator = new SseTranslator(maps, requestMeta);
        let heartbeatStarted = false;
        let responseCreatedForwarded = false;
        let heartbeatCount = 0;
        const heartbeatInterval = requestMeta.prepared?.body?.stream === true ? setInterval(() => {
          if (upstreamFinished || res.writableEnded || res.destroyed) {
            clearInterval(heartbeatInterval);
            return;
          }
          try {
            if (!res.headersSent) res.writeHead(200, {
              "content-type": "text/event-stream",
              "cache-control": "no-cache",
              "connection": "close"
            });
            for (const heartbeat of activeHeartbeatTranslator.heartbeatEvents()) res.write(heartbeat);
            heartbeatStarted = true;
            responseCreatedForwarded = true;
            heartbeatCount++;
            if (heartbeatCount === 1 || heartbeatCount % 10 === 0) diag(`DOWNSTREAM_HEARTBEAT count=${heartbeatCount}`);
          } catch {}
        }, DOWNSTREAM_HEARTBEAT_MS) : null;
        const retryDelay = attempt => Math.min(UPSTREAM_RETRY_MAX_MS, UPSTREAM_RETRY_BASE_MS * (2 ** Math.min(attempt, 4)));
        const retryableStatus = status => status === 408 || status === 409 || status === 429 || status >= 500;
        const scheduleUpstreamRetry = (attempt, reason) => {
          if (downstreamClosed || responseCommitted || attempt >= UPSTREAM_RETRY_ATTEMPTS) return false;
          const delay = retryDelay(attempt);
          diag(`UPSTREAM_RETRY scheduled attempt=${attempt + 1}/${UPSTREAM_RETRY_ATTEMPTS} delay_ms=${delay} reason=${reason}`);
          retryTimer = setTimeout(() => {
            retryTimer = null;
            if (!downstreamClosed && !res.writableEnded && !res.destroyed) startUpstreamAttempt(attempt + 1);
          }, delay);
          return true;
        };
        const startUpstreamAttempt = attempt => {
          const attemptState = { done: false };
          ureq = transport.request({
            protocol: UPSTREAM.protocol,
            hostname: UPSTREAM.hostname,
            port: UPSTREAM.port || (UPSTREAM.protocol === "https:" ? 443 : 80),
            method: req.method,
            path: req.url,
            headers
          }, ures => {
          upstreamResponse = ures;
          if (retryableStatus(ures.statusCode || 0) && !responseCommitted && attempt < UPSTREAM_RETRY_ATTEMPTS) {
            attemptState.done = true;
            ures.resume();
            if (scheduleUpstreamRetry(attempt, `status_${ures.statusCode || 0}`)) return;
          }
          const ct = String(ures.headers["content-type"] || "");
          const isSse = ct.includes("text/event-stream");

          if (isSse) {
            const rh = copyHeaders(ures.headers);
            rh["content-type"] = ct || "text/event-stream";
            rh["cache-control"] = ures.headers["cache-control"] || "no-cache";
            rh["connection"] = "close";
            if (!res.headersSent) res.writeHead(ures.statusCode || 200, rh);

            const tr = new SseTranslator(maps, requestMeta);
            tr.heartbeatCreatedForwarded = heartbeatStarted || responseCreatedForwarded;
            activeHeartbeatTranslator = tr;
            let pending = "";
            let sawResponseCompleted = false;
            let sawDoneMarker = false;
            let streamFinished = false;
            const attemptBuffer = [];
            const writeTranslated = lines => {
              if (!Array.isArray(lines) || !lines.length) return;
              if (!responseCommitted) {
                responseCommitted = true;
                diag("SSE_LIVE_COMMIT first_event_forwarded");
              }
              for (const line of lines) {
                res.write(line);
                if (!line.startsWith("data:")) continue;
                const payload = line.slice(5).trimStart();
                if (!payload || payload === "[DONE]") continue;
                try {
                  const t = JSON.parse(payload)?.type;
                  if (t === "response.created") responseCreatedForwarded = true;
                  if (t === "response.completed") responseCompletedForwarded = true;
                } catch {}
              }
            };
            const createStreamFeeder = (targetTr, onEventLine, onPrimaryCompleted) => {
              const chatAdapter = new ChatStreamAdapter(targetTr, requestMeta);
              const translateThrough = lines => {
                const out = [];
                for (const l of lines) for (const t of targetTr.translate(l)) out.push(t);
                return out;
              };
              const feedLine = line => {
                if (!line.startsWith("data:")) {
                  onEventLine(targetTr.translate(line));
                  return;
                }
                const payload = line.slice(5).trimStart();
                if (!payload) {
                  onEventLine(targetTr.translate(line));
                  return;
                }
                if (payload === "[DONE]") {
                  if (onPrimaryCompleted) sawDoneMarker = true;
                  if (chatAdapter.started) onEventLine(translateThrough(chatAdapter.finalize()));
                  onEventLine(targetTr.translate(line));
                  return;
                }
                let evt = null;
                try { evt = JSON.parse(payload); } catch {}
                if (evt && typeof evt === "object" && (evt.object === "chat.completion.chunk" || Array.isArray(evt.choices))) {
                  if (!chatAdapter.started) onEventLine(translateThrough(chatAdapter.start()));
                  onEventLine(translateThrough(chatAdapter.process(evt)));
                  return;
                }
                if (evt && evt.type === "response.completed" && onPrimaryCompleted) onPrimaryCompleted();
                onEventLine(targetTr.translate(line));
              };
              const flushChat = () => {
                if (chatAdapter.started) onEventLine(translateThrough(chatAdapter.finalize()));
              };
              return { chatAdapter, feedLine, flushChat, translateThrough };
            };
            const primaryPipe = createStreamFeeder(tr, writeTranslated, () => { sawResponseCompleted = true; });
            ures.setEncoding("utf8");

            const finishBrokenStream = reason => {
              clearInterval(heartbeatInterval);
              if (streamFinished || attemptState.done) return;
              streamFinished = true;
              attemptState.done = true;
              attemptBuffer.length = 0;
              if (scheduleUpstreamRetry(attempt, reason)) return;
              upstreamFinished = true;
              diag(`${reason} retries_exhausted=${attempt}`);
              if (!res.writableEnded && !res.destroyed) {
                if (responseCommitted && !responseCompletedForwarded) {
                  for (const o of (primaryPipe.chatAdapter.started ? primaryPipe.translateThrough(primaryPipe.chatAdapter.finalize()) : tr.syntheticCompletedEvents())) res.write(o);
                }
                res.end();
              }
            };

            ures.on("aborted", () => {
              finishBrokenStream(`SSE_UPSTREAM_ABORT status=${ures.statusCode || 0} complete=${ures.complete ? 1 : 0}`);
            });
            ures.on("error", err => {
              finishBrokenStream(`SSE_UPSTREAM_ERROR status=${ures.statusCode || 0} error=${err.message}`);
            });

            ures.on("data", chunk => {
              pending += chunk;
              const lines = pending.split(/\r?\n/);
              pending = lines.pop() || "";

              for (const line of lines) {
                primaryPipe.feedLine(line);
              }
            });

            ures.on("end", () => {
              if (streamFinished) return;
              if (pending) {
                primaryPipe.feedLine(pending);
                pending = "";
              }
              primaryPipe.flushChat();

              const buildAutoContinueRequest = (sourceTr, fallbackText, isChained) => {
                const nextBody = clone(requestMeta.prepared.body);
                if (Array.isArray(nextBody.tools) && nextBody.tools.length && nextBody.tool_choice === "required" &&
                    !["malformed-tool-markup", "reviewed-diff-reread"].includes(sourceTr.continuationReason)) {
                  nextBody.tool_choice = "auto";
                }
                if (Array.isArray(nextBody.input)) {
                  const malformedToolMarkup = sourceTr.continuationReason === "malformed-tool-markup";
                  const reviewedDiffReread = sourceTr.continuationReason === "reviewed-diff-reread";
                  if (reviewedDiffReread && sourceTr.blockedReviewedCall) {
                    const blocked = sourceTr.blockedReviewedCall;
                    const synthCallId = `${blocked.call_id || "blocked"}_retry_${isChained ? 2 : 1}`;
                    nextBody.input.push({
                      type: "function_call",
                      id: synthCallId,
                      call_id: synthCallId,
                      name: blocked.name || "exec_command",
                      arguments: blocked.arguments || "{}"
                    });
                    nextBody.input.push({
                      type: "function_call_output",
                      call_id: synthCallId,
                      output: [{
                        type: "input_text",
                        text: `[PROXY GUARD: Sequential/broad reread of an already-reviewed diff was blocked (${blocked.cmdPreview || "diff read"}). Do NOT reread the full diff sequentially. Either inspect/edit the exact destination file/symbol in NEXT ACTION directly, or use a targeted Select-String / rg pattern or a bounded slice (-Skip <line> -First 40).]`
                      }]
                    });
                  } else if (!malformedToolMarkup && !reviewedDiffReread) {
                    nextBody.input.push({
                      type: "message",
                      role: "assistant",
                      content: [{ type: "output_text", text: sourceTr.text || fallbackText || "" }]
                    });
                  }
                  nextBody.input.push({
                    type: "message",
                    role: "user",
                    content: [{ type: "input_text", text: reviewedDiffReread
                      ? (isChained
                        ? "[SYSTEM: Call a tool on the exact destination source file, symbol, or bounded hunk needed for the first pending step in NEXT ACTION. Do not reread the entire reviewed diff.]"
                        : "[SYSTEM: Your broad reread of an already-reviewed diff was blocked (see tool output above). Immediately call a tool on the exact destination file/symbol in NEXT ACTION, or run a targeted Select-String / bounded slice.]")
                      : sourceTr.pendingCommandSession
                        ? `[SYSTEM: Call write_stdin now with session_id=${sourceTr.pendingCommandSession}, empty chars, and yield_time_ms=30000. If it is still running, keep polling in subsequent tool turns until it exits. Use the exit result to continue the active task.]`
                        : `[SYSTEM: ${malformedToolMarkup ? "A malformed tool fragment was discarded. " : ""}Resume the active request from the latest evidence. Keep every user constraint. If a concrete in-scope step remains, take it with a real tool without a status recap or asking permission to continue. Ask one specific question only when the answer is necessary to proceed safely. If no authorized step remains, report completion or the concrete blocker.]`
                    }]
                  });
                }
                sanitizeSurrogates(nextBody);
                const nextOutbound = Buffer.from(JSON.stringify(nextBody));
                const nextHeaders = copyHeaders(req.headers);
                nextHeaders["content-length"] = String(nextOutbound.length);
                nextHeaders["accept-encoding"] = "identity";
                nextHeaders["connection"] = "close";
                return { outbound: nextOutbound, headers: nextHeaders };
              };

              if (tr.needsContinuation && !downstreamClosed && requestMeta.prepared?.body) {
                attemptBuffer.length = 0;
                diag(`AUTO_CONTINUE: Executing follow-up request reason=${tr.continuationReason || "unknown"}`);
                tr.needsContinuation = false;
                tr.allowAutoContinue = false;

                const followUpPayload = buildAutoContinueRequest(tr, tr.text, false);
                const followUpTr = new SseTranslator(maps, {
                  ...requestMeta,
                  allowAutoContinue: true,
                  continuationDepth: (requestMeta.continuationDepth || 0) + 1,
                  nextOutputIndex: tr.nextOutputIndex
                });
                followUpTr.heartbeatCreatedForwarded = heartbeatStarted || responseCreatedForwarded;
                activeHeartbeatTranslator = followUpTr;
                const followUpPipe = createStreamFeeder(followUpTr, writeTranslated);
                const followUpReq = transport.request({
                  protocol: UPSTREAM.protocol,
                  hostname: UPSTREAM.hostname,
                  port: UPSTREAM.port || (UPSTREAM.protocol === "https:" ? 443 : 80),
                  method: req.method,
                  path: req.url,
                  headers: followUpPayload.headers
                }, followUpRes => {
                  upstreamResponse = followUpRes;
                  followUpRes.setEncoding("utf8");
                  let fPending = "";
                  followUpRes.on("data", chunk => {
                    fPending += chunk;
                    const lines = fPending.split(/\r?\n/);
                    fPending = lines.pop() || "";
                    for (const line of lines) followUpPipe.feedLine(line);
                  });
                  followUpRes.on("end", () => {
                    if (fPending) followUpPipe.feedLine(fPending);
                    followUpPipe.flushChat();
                    if (followUpTr.needsContinuation && !downstreamClosed && requestMeta.prepared?.body) {
                      diag(`AUTO_CONTINUE: depth=${followUpTr.continuationDepth} reason=${followUpTr.continuationReason || "unknown"} chaining another follow-up...`);
                      followUpTr.needsContinuation = false;
                      const chainPayload = buildAutoContinueRequest(followUpTr, tr.text, true);
                      const chainTr = new SseTranslator(maps, {
                        ...requestMeta,
                        allowAutoContinue: false,
                        continuationDepth: followUpTr.continuationDepth,
                        nextOutputIndex: followUpTr.nextOutputIndex
                      });
                      chainTr.heartbeatCreatedForwarded = heartbeatStarted || responseCreatedForwarded;
                      activeHeartbeatTranslator = chainTr;
                      const chainPipe = createStreamFeeder(chainTr, writeTranslated);
                      const chainReq = transport.request({ protocol: UPSTREAM.protocol, hostname: UPSTREAM.hostname, port: UPSTREAM.port || (UPSTREAM.protocol === "https:" ? 443 : 80), method: req.method, path: req.url, headers: chainPayload.headers }, chainRes => {
                        chainRes.setEncoding("utf8");
                        let cPending = "";
                        chainRes.on("data", chunk => { cPending += chunk; const ls = cPending.split(/\r?\n/); cPending = ls.pop() || ""; for (const l of ls) chainPipe.feedLine(l); });
                        chainRes.on("end", () => {
                          streamFinished = true;
                          upstreamFinished = true;
                          if (cPending) chainPipe.feedLine(cPending);
                          chainPipe.flushChat();
                          if (!chainTr.sawCompletedForwarded) {
                            for (const o of chainTr.syntheticCompletedEvents()) res.write(o);
                          }
                          diag("AUTO_CONTINUE: chain stream finished");
                          res.end();
                        });
                        chainRes.on("error", err => {
                          diag(`AUTO_CONTINUE CHAIN ERROR: ${err.message}`);
                          for (const o of chainTr.syntheticCompletedEvents()) res.write(o);
                          finishBrokenStream(`AUTO_CONTINUE CHAIN ERROR error=${err.message}`);
                        });
                      });
                      chainReq.on("error", err => {
                        diag(`AUTO_CONTINUE CHAIN REQ ERROR: ${err.message}`);
                        for (const o of followUpTr.syntheticCompletedEvents()) res.write(o);
                        finishBrokenStream(`AUTO_CONTINUE CHAIN REQ ERROR error=${err.message}`);
                      });
                      chainReq.end(chainPayload.outbound);
                      return;
                    }
                    streamFinished = true;
                    upstreamFinished = true;
                    if (!followUpTr.sawCompletedForwarded) {
                      for (const o of followUpTr.syntheticCompletedEvents()) res.write(o);
                    }
                    diag("AUTO_CONTINUE: Follow-up tool call stream finished");
                    res.end();
                  });
                  followUpRes.on("error", err => {
                    diag(`AUTO_CONTINUE ERROR: ${err.message}`);
                    for (const o of followUpTr.syntheticCompletedEvents()) res.write(o);
                    finishBrokenStream(`AUTO_CONTINUE ERROR error=${err.message}`);
                  });
                });
                followUpReq.on("error", err => {
                  diag(`AUTO_CONTINUE REQUEST_ERROR: ${err.message}`);
                  for (const o of tr.syntheticCompletedEvents()) res.write(o);
                  finishBrokenStream(`AUTO_CONTINUE REQUEST_ERROR error=${err.message}`);
                });
                followUpReq.end(followUpPayload.outbound);
                return;
              }

              clearInterval(heartbeatInterval);
              streamFinished = true;
              attemptState.done = true;
              if (!sawResponseCompleted && !responseCommitted) {
                attemptBuffer.length = 0;
                if (scheduleUpstreamRetry(attempt, `upstream_missing_completed_status_${ures.statusCode || 0}`)) return;
              }
              upstreamFinished = true;
              if (!sawResponseCompleted && responseCommitted && !responseCompletedForwarded) {
                for (const o of (primaryPipe.chatAdapter.started ? primaryPipe.translateThrough(primaryPipe.chatAdapter.finalize()) : tr.syntheticCompletedEvents())) res.write(o);
              }
              if (!sawResponseCompleted && !primaryPipe.chatAdapter.started) {
                diag(`STREAM_END ERROR upstream_missing_completed status=${ures.statusCode || 0} done=${sawDoneMarker ? 1 : 0}`);
              } else if (!sawResponseCompleted) {
                diag(`STREAM_END OK chat_mode=1 done=${sawDoneMarker ? 1 : 0}`);
              } else if (!tr.sawCompletedForwarded) {
                diag(`STREAM_END ERROR proxy_did_not_forward_completed status=${ures.statusCode || 0}`);
              } else {
                diag(`STREAM_END OK raw_completed=1 forwarded_completed=1 done=${sawDoneMarker ? 1 : 0}`);
              }
              res.end();
            });
            return;
          }

          const rc = [];
          ures.on("data", c => rc.push(c));
          ures.on("aborted", () => {
            if (attemptState.done) return;
            attemptState.done = true;
            const reason = `UPSTREAM_ABORT status=${ures.statusCode || 0} complete=${ures.complete ? 1 : 0}`;
            if (scheduleUpstreamRetry(attempt, reason)) return;
            upstreamFinished = true;
            diag(`${reason} retries_exhausted=${attempt}`);
            if (!res.writableEnded && !res.destroyed) res.destroy();
          });
          ures.on("error", err => {
            if (attemptState.done) return;
            attemptState.done = true;
            const reason = `UPSTREAM_RESPONSE_ERROR status=${ures.statusCode || 0} error=${err.message}`;
            if (scheduleUpstreamRetry(attempt, reason)) return;
            upstreamFinished = true;
            diag(`${reason} retries_exhausted=${attempt}`);
            if (!res.writableEnded && !res.destroyed) res.destroy(err);
          });
          ures.on("end", () => {
            if (attemptState.done) return;
            attemptState.done = true;
            upstreamFinished = true;
            const raw = Buffer.concat(rc);
            let output = raw;

            if (String(ures.headers["content-type"] || "").includes("application/json") && raw.length) {
              try {
                let obj = JSON.parse(raw.toString("utf8"));
                if (obj && obj.object === "chat.completion") obj = chatCompletionToResponseObject(obj, requestMeta);
                rewriteResponseObject(obj, maps);
                const hasToolCall = obj?.output?.some(item => item?.type === "function_call" || item?.type === "custom_tool_call");
                const safeProgressIds = hasToolCall && !requestMeta.prepared?.silentResumeStart ? safeProgressMessageIds(obj) : new Set();
                const suppressed = suppressMessagesWithToolCalls(obj, safeProgressIds);
                if (suppressed || safeProgressIds.size) {
                  diag(`TOOL_PROGRESS forwarded_messages=${safeProgressIds.size} suppressed_messages=${suppressed} nonstream=1`);
                }
                output = Buffer.from(JSON.stringify(obj));
                if ((ures.statusCode || 200) >= 400) {
                  const kind = requestMeta.isCompaction ? "COMPACTION upstream error" : "upstream error";
                  diag(`${kind} status=${ures.statusCode || 0} body=${output.toString("utf8").slice(0, 4000)}`);
                } else {
                  const kind = requestMeta.isCompaction ? "COMPACTION completed" : "response completed";
                  const usage = usageFrom(obj);
                  const rawInTok = finiteInt(usage?.input_tokens ?? usage?.prompt_tokens);
                  if (rawInTok && requestMeta.requestChars) {
                    calibrateTokensFromActual(requestMeta.requestChars, rawInTok);
                  }
                  scaleUsageForCodex(usage);
                  let responseText = responseTextFromObject(obj);
                  diag(`${kind}; ${usageLine(usage)}`);
                  if (requestMeta.isCompaction && requestMeta.checkpointPath) {
                    const outputLimitHit = (usage?.output_tokens || 0) >= COMPACT_MAX_OUTPUT_TOKENS;
                    const candidate = isValidCompactionText(compactionCandidateText(responseText))
                      ? compactionCandidateText(responseText)
                      : bestCompactionCandidate(reasoningTextFromObject(obj), responseText);
                    const compactText = finalizeCompactionText(candidate, requestMeta.recoverySummary, outputLimitHit, requestMeta.compactionContinuity);
                    if (compactText !== responseText) replaceResponseText(obj, compactText);
                    responseText = compactText;
                    updateCheckpointSummary(requestMeta.checkpointPath, responseText, usage);
                  } else if (looksLikeProgressOnly(responseText)) {
                    diag(`TURN_GUARD WARNING progress-only terminal assistant message=${JSON.stringify(responseText.slice(0, 500))}`);
                  }
                  const nonstreamOutput = obj?.response?.output || obj?.output || [];
                  if (!requestMeta.isCompaction && !nonstreamOutput.some(item => item?.type === "function_call" || item?.type === "custom_tool_call")) {
                    const qualified = qualifyCompletionClaims(responseText, requestMeta.completionSource);
                    if (qualified !== responseText) {
                      diag("EVIDENCE_GUARD qualified an unconfirmed completion claim (json)");
                      replaceResponseText(obj, qualified);
                      responseText = qualified;
                    }
                    rememberCompletedTask(requestMeta.memoryTask, responseText);
                  }
                }
                output = Buffer.from(JSON.stringify(obj));
              } catch {}
            } else if ((ures.statusCode || 200) >= 400 && raw.length) {
              const kind = requestMeta.isCompaction ? "COMPACTION upstream error" : "upstream error";
              diag(`${kind} status=${ures.statusCode || 0} body=${raw.toString("utf8").slice(0, 4000)}`);
            }

            if ((ures.statusCode || 200) >= 400 && !responseCommitted && requestMeta.prepared?.body) {
              if (requestMeta.isCompaction) {
                const recoveryText = requestMeta.recoverySummary || buildCompactionRecoverySummary(requestMeta.prepared.body);
                const respId = `resp_compaction_fallback_${Date.now()}`;
                const fallbackObj = {
                  id: respId,
                  status: "completed",
                  output: [{
                    id: `msg_compaction_fallback_${Date.now()}`,
                    type: "message",
                    role: "assistant",
                    status: "completed",
                    content: [{ type: "output_text", text: recoveryText, annotations: [] }]
                  }],
                  usage: { input_tokens: 100, output_tokens: 200, total_tokens: 300 }
                };
                if (requestMeta.checkpointPath) {
                  updateCheckpointSummary(requestMeta.checkpointPath, recoveryText, fallbackObj.usage);
                }
                const fallbackData = Buffer.from(JSON.stringify(fallbackObj));
                res.writeHead(200, {
                  "content-type": "application/json",
                  "content-length": String(fallbackData.length),
                  "connection": "close"
                });
                res.end(fallbackData);
                diag(`COMPACTION fallback summary served after upstream error status=${ures.statusCode || 0}`);
                return;
              }
              const errBody = raw.toString("utf8");
              if (/exceed_context_size_error|exceeds the available context size/i.test(errBody)) {
                let errPromptTokens = 0;
                let errNCtx = 0;
                try {
                  const errJson = JSON.parse(errBody);
                  errPromptTokens = Number(errJson?.error?.n_prompt_tokens || 0) || 0;
                  errNCtx = Number(errJson?.error?.n_ctx || 0) || 0;
                } catch {}
                if (errNCtx > 0) MODEL_CONTEXT_STATE.nCtx = errNCtx;
                if (errPromptTokens > 0 && requestMeta.requestChars > 0) {
                  calibrateTokensFromActual(requestMeta.requestChars, errPromptTokens);
                }
                const recoveryState = requestMeta.overflowRecovery || (requestMeta.overflowRecovery = { attempts: 0 });
                if (recoveryState.attempts < MAX_EMERGENCY_OVERFLOW_RETRIES) {
                  recoveryState.attempts++;
                  const pBody = requestMeta.prepared.body;
                  const resPrune = emergencyPruneForOverflow(pBody, recoveryState.attempts, errPromptTokens, errNCtx || effectiveNCtx());
                  if (resPrune.afterLen > 0 && resPrune.afterLen < resPrune.beforeLen) {
                    requestMeta.requestChars = estimateRequestChars(pBody);
                    diag(`EMERGENCY_OVERFLOW_RECOVERY round=${recoveryState.attempts}/${MAX_EMERGENCY_OVERFLOW_RETRIES} pruned=${resPrune.pruned} removed=${resPrune.removed} dropped_chars=${resPrune.beforeLen - resPrune.afterLen} actual_tokens=${errPromptTokens} n_ctx=${errNCtx || effectiveNCtx()}`);
                    sanitizeSurrogates(pBody);
                    outbound = Buffer.from(JSON.stringify(pBody));
                    headers["content-length"] = String(outbound.length);
                    startUpstreamAttempt(attempt + 1);
                    return;
                  }
                }
                const wantsSse = String(req.headers.accept || "").includes("text/event-stream") || /"stream"\s*:\s*true/i.test(outbound.toString("utf8", 0, 500));
                if (wantsSse && !SELFTEST_MODE && !res.headersSent && !res.destroyed) {
                  res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache", "connection": "close" });
                  const errId = `msg_ctx_${Date.now()}`;
                  const respId = `resp_ctx_${Date.now()}`;
                  const errMsg = `⚠️ [Контекст модели переполнен]: Запрос (${errPromptTokens || "?"} токенов) превышает окно контекста модели (${errNCtx || effectiveNCtx()} токенов) даже после аварийного сжатия. Запустите /compact или начните новую сессию.`;
                  const sseEvents = [
                    `data: ${JSON.stringify({ type: "response.created", response: { id: respId, status: "in_progress", output: [] } })}\n\n`,
                    `data: ${JSON.stringify({ type: "response.output_item.added", output_index: 0, item: { id: errId, type: "message", status: "in_progress", role: "assistant", content: [] } })}\n\n`,
                    `data: ${JSON.stringify({ type: "response.output_text.delta", item_id: errId, output_index: 0, content_index: 0, delta: errMsg })}\n\n`,
                    `data: ${JSON.stringify({ type: "response.output_item.done", output_index: 0, item: { id: errId, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: errMsg, annotations: [] }] } })}\n\n`,
                    `data: ${JSON.stringify({ type: "response.completed", response: { id: respId, status: "completed", output: [{ id: errId, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: errMsg, annotations: [] }] }], usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 } } })}\n\n`,
                    `data: [DONE]\n\n`
                  ];
                  for (const e of sseEvents) res.write(e);
                  res.end();
                  return;
                }
              }
            }

            const rh = copyHeaders(ures.headers);
            rh["content-length"] = String(output.length);
            rh["connection"] = "close";
            res.writeHead(ures.statusCode || 200, rh);
            res.end(output);
          });
          });

          ureq.on("error", err => {
            if (attemptState.done || downstreamClosed) return;
            attemptState.done = true;
            const reason = attemptState.timeoutReason || `UPSTREAM_REQUEST_ERROR error=${err.message}`;
            if (scheduleUpstreamRetry(attempt, reason)) return;
            upstreamFinished = true;
            diag(`${reason} retries_exhausted=${attempt}`);
            if (!res.headersSent && !res.destroyed) {
              const wantsSse = String(req.headers.accept || "").includes("text/event-stream") || /"stream"\s*:\s*true/i.test(outbound.toString("utf8", 0, 500));
              if (wantsSse && !SELFTEST_MODE) {
                res.writeHead(200, {
                  "content-type": "text/event-stream",
                  "cache-control": "no-cache",
                  "connection": "close"
                });
                const errId = `msg_err_${Date.now()}`;
                const respId = `resp_err_${Date.now()}`;
                const errMsg = `⚠️ [Локальная llama.cpp]: не удалось связаться с сервером ${UPSTREAM.origin} (${err.message}). Сервер перегружен или перезапускается; повторите запрос через несколько секунд.`;
                const sseEvents = [
                  `data: ${JSON.stringify({ type: "response.created", response: { id: respId, status: "in_progress", output: [] } })}\n\n`,
                  `data: ${JSON.stringify({ type: "response.output_item.added", output_index: 0, item: { id: errId, type: "message", status: "in_progress", role: "assistant", content: [] } })}\n\n`,
                  `data: ${JSON.stringify({ type: "response.output_text.delta", item_id: errId, output_index: 0, content_index: 0, delta: errMsg })}\n\n`,
                  `data: ${JSON.stringify({ type: "response.output_item.done", output_index: 0, item: { id: errId, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: errMsg, annotations: [] }] } })}\n\n`,
                  `data: ${JSON.stringify({ type: "response.completed", response: { id: respId, status: "completed", output: [{ id: errId, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: errMsg, annotations: [] }] }], usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 } } })}\n\n`,
                  `data: [DONE]\n\n`
                ];
                for (const e of sseEvents) res.write(e);
                res.end();
              } else {
                sendJson(res, 502, {
                  error: "cannot connect to llama.cpp",
                  upstream: UPSTREAM.origin,
                  detail: err.message
                });
              }
            } else if (!res.writableEnded && !res.destroyed) res.end();
          });

          ureq.setTimeout(UPSTREAM_IDLE_TIMEOUT_MS, () => {
            if (attemptState.done || downstreamClosed) return;
            attemptState.timeoutReason = `UPSTREAM_IDLE_TIMEOUT idle_ms=${UPSTREAM_IDLE_TIMEOUT_MS}`;
            diag(`${attemptState.timeoutReason} attempt=${attempt + 1}`);
            ureq.destroy(new Error(attemptState.timeoutReason));
          });

          ureq.end(outbound);
        };

        startUpstreamAttempt(0);

        res.once("close", () => {
          if (res.writableEnded || upstreamFinished || responseCompletedForwarded) return;
          downstreamClosed = true;
          if (retryTimer) clearTimeout(retryTimer);
          diag("DOWNSTREAM_CLOSE aborting_upstream=1");
          if (upstreamResponse && !upstreamResponse.destroyed) upstreamResponse.destroy();
          if (ureq && !ureq.destroyed) ureq.destroy();
        });
      } catch (err) {
        if (!res.headersSent) sendJson(res, 500, {
          error: "proxy error",
          detail: err.message
        });
        else res.end();
      }
    });
  });
}

function selftest() {
  const completedClaim = "Импорт исправлен.\n- Коммит создан.\n- Тесты прошли.\nТесты не запускались ранее.";
  const completionInput = [
    { role: "user", content: "Исправь импорт." },
    { type: "function_call", name: "git_commit", call_id: "commit", arguments: "{}" },
    { type: "function_call_output", call_id: "commit", output: "[main abcdef1] fix import" },
    { type: "function_call", name: "run_tests", call_id: "test", arguments: "{}" },
    { type: "function_call_output", call_id: "test", output: "Exit code: 1\n5 passed, 1 failed." }
  ];
  const evidenceChecked = qualifyCompletionClaims(completedClaim, { input: completionInput });
  if (!evidenceChecked.includes("- Коммит создан.") || evidenceChecked.includes("- Тесты прошли.") ||
      !evidenceChecked.includes("Тесты не запускались ранее.") ||
      qualifyCompletionClaims("Коммит создан.", { input: [completionInput[0]] }).includes("Коммит создан.")) {
    throw new Error("completion evidence guard did not distinguish claims and verified results");
  }
  const noTests = { input: [{ role: "user", content: "Исправь импорт. Тесты не запускай." }] };
  const commandWait = "Сборка release идёт в фоне (сессия 4005). Жду завершения:";
  const runningCommand = { input: [
    { type: "function_call", name: "exec_command", call_id: "build" },
    { type: "function_call_output", call_id: "build", output: "Chunk ID: build\nProcess running with session ID 4005\nOutput:" }
  ] };
  const finishedCommand = { input: [...runningCommand.input,
    { type: "function_call", name: "write_stdin", call_id: "poll", arguments: '{"session_id":4005}' },
    { type: "function_call_output", call_id: "poll", output: "Process exited with code 0\nOutput:\nFinished." }
  ] };
  if (pendingCommandWait(commandWait, runningCommand) !== "4005" ||
      pendingCommandWait(commandWait, finishedCommand) ||
      pendingCommandWait(commandWait.replace("4005", "4006"), runningCommand) ||
      pendingCommandWait(commandWait, { input: [...runningCommand.input, { role: "user", content: "Стоп." }] })) {
    throw new Error("background command wait lost its session or stop conditions");
  }
  const waitMaps = toolMaps();
  waitMaps.functionByName.set("write_stdin", { name: "write_stdin" });
  const waitGuard = new SseTranslator(waitMaps, { allowAutoContinue: true, continuationDepth: 2, prepared: { body: runningCommand } });
  waitGuard.text = "Идёт линковка release (тихая фаза). Жду дальше:";
  const waitEvents = waitGuard.translate("data: " + JSON.stringify({ type: "response.completed", response: { output: [] } }));
  const waitResult = waitEvents.map(line => JSON.parse(line.slice(6))).find(event => event.type === "response.completed");
  const waitCall = waitResult?.response.output[0];
  if (waitGuard.needsContinuation || waitCall?.name !== "write_stdin" ||
      JSON.parse(waitCall.arguments).session_id !== 4005 || JSON.parse(waitCall.arguments).chars !== "") {
    throw new Error("background command wait ended the tool turn");
  }
  if (needsScopedContinuation("Осталось запустить тесты.", noTests) ||
      !needsScopedContinuation("Осталось исправить модуль и запустить тесты.", noTests) ||
      !needsScopedContinuation("Осталось запустить тесты.", { input: [] }) ||
      needsScopedContinuation("Осталось проверить подключение.\nБлокер: нет доступа к серверу.", noTests) ||
      needsScopedContinuation("Осталось исправить модуль.", { input: [{ role: "user", content: "Стоп." }] })) {
    throw new Error("continuation lost scope or concrete stop conditions");
  }
  const apiQuestion = { role: "user", content: "Есть ли в Three.js BufferGeometry метод disposeGPUCache?" };
  const lookup = { type: "function", name: "query_docs", parameters: { type: "object", properties: {} } };
  const apiRequest = { model: "llm", input: [apiQuestion], tools: [lookup] };
  if (prepareRequest(apiRequest).body.tool_choice?.name !== "query_docs") throw new Error("API evidence lookup routing failed");
  if (prepareRequest({ ...apiRequest, tool_choice: "none" }).body.tool_choice !== "none" ||
      prepareRequest({ ...apiRequest, input: [{ role: "user", content: "Без интернета." }, apiQuestion] }).body.tool_choice ||
      prepareRequest({ ...apiRequest, input: [...apiRequest.input, { type: "function_call_output", call_id: "docs", output: "API reference" }] }).body.tool_choice) {
    throw new Error("API lookup bypassed scope or retried a completed lookup");
  }
  const request = {
    model: "llm",
    input: [
      {
        type: "custom_tool_call",
        call_id: "c_old",
        name: "apply_patch",
        input: "*** Begin Patch\n*** Add File: a.txt\n+x\n*** End Patch\n"
      },
      {
        type: "custom_tool_call_output",
        call_id: "c_old",
        output: "Done"
      }
    ],
    tools: [
      {
        type: "custom",
        name: "apply_patch",
        description: "Patch files",
        format: { type: "text" }
      },
      {
        type: "namespace",
        name: "mcp__demo",
        description: "demo",
        tools: [
          {
            type: "function",
            name: "ping",
            parameters: { type: "object", properties: {} }
          }
        ]
      },
      { type: "web_search" }
    ]
  };

  const p = prepareRequest(request);
  const ap = p.body.tools.find(x => x.name === "apply_patch");
  if (!ap || ap.type !== "function" || !ap.parameters?.properties?.patch) {
    throw new Error("apply_patch custom->function conversion failed");
  }
  const malformedPatch = "*** begin patch\n*** Update file: fixture.txt\n@@\n-old\n+new\n*** end patch";
  const normalizedPatch = decodeCustomArgs("apply_patch", JSON.stringify({ patch: malformedPatch }));
  if (!normalizedPatch.startsWith("*** Begin Patch\n*** Update File: fixture.txt") ||
      !normalizedPatch.endsWith("*** End Patch")) {
    throw new Error("apply_patch protocol header normalization failed");
  }
  if (!p.body.tools.find(x => x.name === "mcp__demo__ping")) {
    throw new Error("namespace flatten failed");
  }
  if (!isSyntheticMcpCacheEntry({ type: "namespace", name: "mcp__demo", description: "demo", tools: [{ name: "ping" }] }) ||
    isSyntheticMcpCacheEntry({ type: "namespace", name: "mcp__codebase_memory_mcp", description: "Tools", tools: [{ name: "ping" }] })) {
    throw new Error("synthetic MCP cache filtering failed");
  }
  if (p.body.tools.some(x => x.type === "web_search")) {
    throw new Error("web_search removal failed");
  }
  if (p.body.input[0].type !== "function_call") {
    throw new Error("custom history call conversion failed");
  }
  if (p.body.input[1].type !== "function_call_output") {
    throw new Error("custom history output conversion failed");
  }

  const response = {
    output: [
      {
        id: "fc_1",
        type: "function_call",
        call_id: "call_1",
        name: "apply_patch",
        arguments: JSON.stringify({
          patch: "*** Begin Patch\n*** Add File: b.txt\n+y\n*** End Patch\n"
        })
      },
      {
        id: "fc_2",
        type: "function_call",
        call_id: "call_2",
        name: "mcp__demo__ping",
        arguments: "{}"
      }
    ]
  };
  rewriteResponseObject(response, p.maps);

  if (response.output[0].type !== "custom_tool_call" ||
      response.output[0].input.indexOf("*** Begin Patch") === -1) {
    throw new Error("function->custom apply_patch response conversion failed");
  }
  if (response.output[1].namespace !== "mcp__demo" ||
      response.output[1].name !== "ping") {
    throw new Error("namespace response unflatten failed");
  }

  // Simulate a localized edit in a 3000-line file. The file size is irrelevant
  // to the native patch path: only the patch hunks cross the model/tool boundary.
  const largeFileLines = Array.from({ length: 3000 }, (_, i) => `line-${i + 1}`);
  const largePatch = [
    "*** Begin Patch",
    "*** Update File: large-3000.txt",
    "@@",
    `-${largeFileLines[1499]}`,
    "+line-1500-edited",
    "*** End Patch",
    ""
  ].join("\n");
  const largeResponse = {
    output: [{
      id: "fc_large",
      type: "function_call",
      call_id: "call_large",
      name: "apply_patch",
      arguments: JSON.stringify({ patch: largePatch })
    }]
  };
  rewriteResponseObject(largeResponse, p.maps);
  if (largeResponse.output[0].type !== "custom_tool_call" ||
      largeResponse.output[0].input !== largePatch) {
    throw new Error("3000-line apply_patch round-trip failed");
  }

  // Verify the streamed Responses path also preserves the complete patch.
  const tr = new SseTranslator(p.maps);
  const added = tr.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "fc_stream", type: "function_call", call_id: "call_stream", name: "apply_patch", arguments: "" }
  }));
  if (added.length !== 0) throw new Error("streamed custom tool should be delayed");
  tr.translate("data: " + JSON.stringify({
    type: "response.function_call_arguments.done",
    item_id: "fc_stream",
    arguments: JSON.stringify({ patch: largePatch })
  }));
  const doneLines = tr.translate("data: " + JSON.stringify({
    type: "response.output_item.done",
    output_index: 0,
    item: { id: "fc_stream", type: "function_call", call_id: "call_stream", name: "apply_patch", arguments: JSON.stringify({ patch: largePatch }) }
  }));
  const doneText = doneLines.join("");
  if (!doneText.includes('"type":"response.custom_tool_call_input.done"') ||
      !doneText.includes("line-1500-edited")) {
    throw new Error("streamed 3000-line apply_patch translation failed");
  }

  const shellReq = {
    tools: [{ type: "function", name: "shell_command", description: "Run shell", parameters: { type: "object" } }]
  };
  const shellPrepared = prepareRequest(shellReq);
  const shellTool = shellPrepared.body.tools.find(x => x.name === "shell_command");
  if (!shellTool?.description?.includes("NEVER invoke apply_patch through this shell tool") ||
    !shellTool.description.includes("3000+ line files") ||
    shellTool.description.includes("Fallback form:")) {
    throw new Error("shell editing guidance injection failed");
  }
  const graphShellPrepared = prepareRequest({
    tools: [
      { type: "function", name: "shell_command", description: "Run shell", parameters: { type: "object" } },
      { type: "namespace", name: "mcp__codebase-memory-mcp", tools: [{ type: "function", name: "search_graph", parameters: { type: "object" } }] }
    ]
  });
  const graphShellTool = graphShellPrepared.body.tools.find(x => x.name === "shell_command");
  if (!graphShellTool?.description?.includes("Codebase Memory is attached") ||
    !graphShellTool.description.includes("mcp__codebase-memory-mcp__search_graph")) {
    throw new Error("code graph shell gate injection failed");
  }

  if (!looksLikeDirectFileWrite('Set-Content -Path "x.js" -Value $code') ||
      !looksLikeDirectFileWrite('[System.IO.File]::WriteAllText("x.js", $code)') ||
      looksLikeDirectFileWrite('Get-Content x.js | Select-Object -First 20')) {
    throw new Error("direct file-write detection failed");
  }
  if (!hasExplicitRemainingWork("Баг найден и исправлен.\n\nОсталось по parked-списку: compliance-аудит и прогон тестов.") ||
    hasExplicitRemainingWork("## OPEN ISSUES\n- Нет.\n\n## NEXT ACTION\n- Нет.")) {
    throw new Error("explicit remaining-work detection failed");
  }

  function parseSseJsonEvents(chunks) {
    const text = chunks.join("");
    return text.split(/\r?\n\r?\n/).filter(block => block.trim()).map(block => {
      const data = block.split(/\r?\n/)
        .filter(line => line.startsWith("data:"))
        .map(line => line.slice(5).trimStart())
        .join("\n");
      if (!data || data === "[DONE]") return data;
      return JSON.parse(data);
    });
  }

  // v16.0-v16.2 bug regression: one function call was expanded into four
  // `data:` lines without blank separators, making EventSource concatenate them
  // into one invalid JSON event. Every synthetic event must now parse alone.
  const customFramed = parseSseJsonEvents(doneLines);
  if (customFramed.length !== 4 ||
      customFramed[0]?.type !== "response.output_item.added" ||
      customFramed[1]?.type !== "response.custom_tool_call_input.delta" ||
      customFramed[2]?.type !== "response.custom_tool_call_input.done" ||
      customFramed[3]?.type !== "response.output_item.done") {
    throw new Error(`custom tool SSE framing failed: ${JSON.stringify(customFramed.map(x => x?.type || x))}`);
  }

  const shellPatchCommand = `apply_patch <<'PATCH'\n${largePatch}PATCH`;
  const shellAsShell = {
    output: [{
      id: "fc_shell_patch",
      type: "function_call",
      call_id: "call_shell_patch",
      name: "shell_command",
      arguments: JSON.stringify({ command: shellPatchCommand })
    }]
  };
  rewriteResponseObject(shellAsShell, p.maps);
  if (shellAsShell.output[0].type !== "function_call" || shellAsShell.output[0].name !== "shell_command") {
    throw new Error("ordinary shell/apply_patch wrapper must not be intercepted by protocol bridge");
  }

  // Ordinary shell calls must stream immediately. No buffering, replay or
  // promotion is allowed because those mechanisms can disturb event framing.
  const shellStream = new SseTranslator(p.maps);
  const shellAdded = shellStream.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "fc_shell_stream", type: "function_call", call_id: "call_shell_stream", name: "shell_command", arguments: "" }
  }));
  const shellArgs = shellStream.translate("data: " + JSON.stringify({
    type: "response.function_call_arguments.done",
    item_id: "fc_shell_stream",
    arguments: JSON.stringify({ command: shellPatchCommand })
  }));
  const shellDone = shellStream.translate("data: " + JSON.stringify({
    type: "response.output_item.done",
    output_index: 0,
    item: { id: "fc_shell_stream", type: "function_call", call_id: "call_shell_stream", name: "shell_command", arguments: JSON.stringify({ command: shellPatchCommand }) }
  }));
  if (shellAdded.length !== 1 || shellArgs.length !== 1 || shellDone.length !== 1 ||
      !shellAdded[0].includes('"name":"shell_command"') ||
      !shellDone[0].includes('"name":"shell_command"')) {
    throw new Error("ordinary shell stream transparency failed");
  }
  for (const part of [shellAdded, shellArgs, shellDone]) parseSseJsonEvents(part);

  const resourcePrepared = prepareRequest({ tools: [
    { type: "function", name: "exec_command", description: "Run", parameters: { type: "object", properties: { cmd: { type: "string" } }, required: ["cmd"] } },
    { type: "function", name: "read_mcp_resource", description: "Read resource", parameters: { type: "object", properties: { server: { type: "string" }, uri: { type: "string" } } } },
    { type: "namespace", name: "mcp__codebase_memory_mcp", tools: [{ type: "function", name: "search_graph", parameters: { type: "object" } }] }
  ] });
  if (!resourcePrepared.body.tools.find(x => x.name === "read_mcp_resource")?.description?.includes("returned by list_mcp_resources")) {
    throw new Error("MCP resource guidance injection failed");
  }
  const resourceStream = new SseTranslator(resourcePrepared.maps);
  const resourceArgs = JSON.stringify({ server: "codebase_memory_mcp", uri: "file://C:\\work\\src\\main.js" });
  const resourceAdded = resourceStream.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "fc_resource", type: "function_call", call_id: "call_resource", name: "read_mcp_resource", arguments: "" }
  }));
  const resourceArgsDone = resourceStream.translate("data: " + JSON.stringify({
    type: "response.function_call_arguments.done",
    item_id: "fc_resource",
    output_index: 0,
    arguments: resourceArgs
  }));
  const resourceDone = parseSseJsonEvents(resourceStream.translate("data: " + JSON.stringify({
    type: "response.output_item.done",
    output_index: 0,
    item: { id: "fc_resource", type: "function_call", call_id: "call_resource", name: "read_mcp_resource", arguments: resourceArgs }
  })));
  if (resourceAdded.length || resourceArgsDone.length || resourceDone.length !== 3 ||
    resourceDone.some(x => x?.item?.name === "read_mcp_resource") ||
    resourceDone[2]?.item?.name !== "exec_command" ||
    !JSON.parse(resourceDone[2].item.arguments).cmd.includes("C:\\work\\src\\main.js")) {
    throw new Error("invalid MCP resource call fallback failed");
  }
  const resourceCompleted = parseSseJsonEvents(resourceStream.translate("data: " + JSON.stringify({
    type: "response.completed",
    response: { id: "resp_resource", status: "completed", output: [{ id: "fc_resource", type: "function_call", call_id: "call_resource", name: "read_mcp_resource", arguments: resourceArgs }] }
  })));
  if (resourceCompleted[0]?.response?.output?.[0]?.name !== "exec_command") {
    throw new Error("completed MCP resource fallback consistency failed");
  }
  const validResourceStream = new SseTranslator(resourcePrepared.maps);
  const validResourceArgs = JSON.stringify({ server: "documentation", uri: "docs://guide" });
  validResourceStream.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "fc_valid_resource", type: "function_call", call_id: "call_valid_resource", name: "read_mcp_resource", arguments: "" }
  }));
  const validResourceDone = parseSseJsonEvents(validResourceStream.translate("data: " + JSON.stringify({
    type: "response.output_item.done",
    output_index: 0,
    item: { id: "fc_valid_resource", type: "function_call", call_id: "call_valid_resource", name: "read_mcp_resource", arguments: validResourceArgs }
  })));
  if (validResourceDone.length !== 2 || validResourceDone[1]?.item?.name !== "read_mcp_resource") {
    throw new Error("valid MCP resource call was modified");
  }

  // Thinking/reasoning events must pass through without renaming, buffering or
  // content mutation.
  const reasoningStream = new SseTranslator(p.maps);
  const reasoningOriginal = {
    type: "response.reasoning_text.delta",
    item_id: "reasoning_1",
    delta: "inspect graph"
  };
  const reasoningOut = reasoningStream.translate("data: " + JSON.stringify(reasoningOriginal));
  const reasoningParsed = parseSseJsonEvents(reasoningOut);
  if (reasoningParsed.length !== 1 || JSON.stringify(reasoningParsed[0]) !== JSON.stringify(reasoningOriginal)) {
    throw new Error(`reasoning SSE transparency failed: ${JSON.stringify(reasoningParsed)}`);
  }

  // response.completed must itself be one parseable event. An incomplete usage
  // object is discarded (usage is optional) rather than poisoning completion.
  const completedStream = new SseTranslator(p.maps);
  const completedOut = completedStream.translate("data: " + JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp_selftest",
      status: "completed",
      usage: { input_tokens: 10 }
    }
  }));
  const completedParsed = parseSseJsonEvents(completedOut);
  if (completedParsed.length !== 1 || completedParsed[0]?.type !== "response.completed" ||
      completedParsed[0]?.response?.id !== "resp_selftest" ||
      completedParsed[0]?.response?.usage !== undefined ||
      completedStream.sawCompletedForwarded !== true) {
    throw new Error("response.completed framing/normalization failed");
  }

  if (usesTemplateThinking()) {
    const expectedBudgets = { low: REASONING_BUDGET_LOW, medium: REASONING_BUDGET_MEDIUM, xhigh: REASONING_BUDGET_XHIGH };
    for (const effort of ["low", "medium", "xhigh"]) {
      const prepared = prepareRequest({ model: "llm", input: "probe", reasoning: { effort } });
      if (prepared.body.reasoning?.effort !== effort) {
        throw new Error(`reasoning passthrough failed for ${effort}`);
      }
      if (prepared.body.thinking_budget_tokens !== expectedBudgets[effort]) {
        throw new Error(`reasoning budget failed for ${effort}: got ${prepared.body.thinking_budget_tokens}`);
      }
    }
    for (const middleLevel of ["medium", "high"]) {
      MODEL_CONTEXT_STATE.reasoningLevels = ["low", middleLevel, "xhigh"];
      const { body } = prepareRequest({ model: "llm", input: "probe", reasoning: { effort: "medium" } });
      if (body.reasoning.effort !== middleLevel || body.thinking_budget_tokens !== REASONING_BUDGET_MEDIUM) {
        throw new Error(`medium reasoning did not match upstream level ${middleLevel}`);
      }
    }
    MODEL_CONTEXT_STATE.reasoningLevels = [];
    const missingEffort = prepareRequest({ model: "llm", input: "probe" });
    if (missingEffort.body.thinking_budget_tokens !== REASONING_BUDGET_XHIGH) {
      throw new Error("missing-effort xhigh fallback budget failed");
    }
    const staleHigh = prepareRequest({ model: "llm", input: "probe", reasoning: { effort: "high" } });
    if (staleHigh.body.reasoning?.effort !== "xhigh" || staleHigh.body.thinking_budget_tokens !== REASONING_BUDGET_XHIGH) {
      throw new Error("stale Codex high -> Qwen3.8 xhigh compatibility mapping/budget failed");
    }
  } else {
    const generic = prepareRequest({ model: "llm", input: "probe", reasoning: { effort: "high" } });
    if (generic.body.reasoning !== undefined || generic.body.thinking_budget_tokens !== undefined) {
      throw new Error("generic profile leaked reasoning fields");
    }
  }

  const qwenDefaults = prepareRequest({ model: "llm", input: "probe", parallel_tool_calls: true });
  if (FORCE_SERIAL_TOOL_CALLS && qwenDefaults.body.parallel_tool_calls !== false) {
    throw new Error("serial tool-call enforcement failed");
  }
  if (usesTemplateThinking() &&
      (qwenDefaults.body.chat_template_kwargs?.enable_thinking !== true ||
       qwenDefaults.body.chat_template_kwargs?.preserve_thinking !== true)) {
    throw new Error("Qwen thinking/preserve_thinking template kwargs failed");
  }
  if (!usesTemplateThinking() && qwenDefaults.body.chat_template_kwargs !== undefined) {
    throw new Error("generic profile leaked chat_template_kwargs");
  }
  const explicitThinking = prepareRequest({
    model: "llm",
    input: "probe",
    chat_template_kwargs: { enable_thinking: false, preserve_thinking: false }
  });
  if (usesTemplateThinking() &&
      (explicitThinking.body.chat_template_kwargs.enable_thinking !== false ||
       explicitThinking.body.chat_template_kwargs.preserve_thinking !== false)) {
    throw new Error("explicit Qwen chat_template_kwargs were overwritten");
  }
  if (!usesTemplateThinking() && explicitThinking.body.chat_template_kwargs !== undefined) {
    throw new Error("generic profile retained explicit thinking kwargs");
  }
  if (usesTemplateThinking()) {
    const disabled = prepareRequest({
      model: "llm",
      input: "probe",
      reasoning: { effort: "off" },
      reasoning_effort: "low",
      chat_template_kwargs: { enable_thinking: true, reasoning_effort: "high" }
    }).body;
    if (disabled.chat_template_kwargs?.enable_thinking !== false ||
        disabled.thinking_budget_tokens !== 0 ||
        disabled.reasoning?.effort !== undefined || disabled.reasoning_effort !== undefined ||
        disabled.chat_template_kwargs.reasoning_effort !== undefined) {
      throw new Error("off reasoning request carried conflicting thinking settings");
    }
  }

  const outputProbe = prepareRequest({ model: "llm", input: "probe", max_output_tokens: 999999 });
  if (MAX_OUTPUT_TOKENS > 0 && outputProbe.body.max_output_tokens !== MAX_OUTPUT_TOKENS) {
    throw new Error("normal output token cap failed");
  }

  // Progress-only assistant messages must never be converted into a fake
  // transport failure. response.completed must always reach Codex.
  const progress = new SseTranslator(p.maps, {
    isCompaction: false,
    fingerprint: "selftest-progress-forward"
  });
  progress.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "msg_progress", type: "message", role: "assistant", content: [] }
  }));
  progress.translate("data: " + JSON.stringify({
    type: "response.output_text.delta",
    item_id: "msg_progress",
    output_index: 0,
    content_index: 0,
    delta: "I'll inspect the repository now."
  }));
  progress.translate("data: " + JSON.stringify({
    type: "response.output_item.done",
    output_index: 0,
    item: { id: "msg_progress", type: "message", role: "assistant", content: [{ type: "output_text", text: "I'll inspect the repository now." }] }
  }));
  const progressCompleted = progress.translate("data: " + JSON.stringify({
    type: "response.completed",
    response: { id: "resp_progress", status: "completed", output: [] }
  }));
  if (!progressCompleted.join("").includes('"type":"response.completed"')) {
    throw new Error("progress-only response.completed was swallowed");
  }

  const orphanFunction = new SseTranslator(p.maps);
  const orphanEvents = parseSseJsonEvents(orphanFunction.translate("data: " + JSON.stringify({
    type: "response.function_call_arguments.done",
    item_id: "orphan_item",
    call_id: "orphan_call",
    output_index: 0,
    arguments: "{}"
  })));
  if (orphanEvents[0]?.type !== "response.output_item.added" ||
      orphanEvents[0]?.item?.id !== "orphan_item" ||
      orphanEvents[1]?.type !== "response.function_call_arguments.done" ||
      orphanEvents[1]?.item_id !== "orphan_item") {
    throw new Error("orphan function_call item repair failed");
  }

  const toolChatter = new SseTranslator(p.maps);
  toolChatter.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "msg_tool", type: "message", role: "assistant", content: [] }
  }));
  toolChatter.translate("data: " + JSON.stringify({
    type: "response.output_text.delta",
    item_id: "msg_tool",
    output_index: 0,
    content_index: 0,
    delta: "I'll inspect another file."
  }));
  toolChatter.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 1,
    item: { id: "fc_tool", type: "function_call", call_id: "call_tool", name: "shell_command", arguments: "" }
  }));
  const toolChatterCompleted = parseSseJsonEvents(toolChatter.translate("data: " + JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp_tool_chatter",
      status: "completed",
      output: [
        { id: "msg_tool", type: "message", role: "assistant", content: [{ type: "output_text", text: "I'll inspect another file." }] },
        { id: "fc_tool", type: "function_call", call_id: "call_tool", name: "shell_command", arguments: "{}" }
      ]
    }
  })));
  if (FORWARD_TOOL_PROGRESS &&
      (toolChatterCompleted.length !== 3 ||
       toolChatterCompleted[0]?.type !== "response.output_item.added" ||
       toolChatterCompleted[1]?.type !== "response.output_text.delta" ||
       toolChatterCompleted[1]?.delta !== "Проверяю следующий файл..." ||
       !toolChatterCompleted[2]?.response?.output?.some(x => x.type === "message"))) {
    throw new Error("safe tool-progress forwarding failed");
  }
  if (!FORWARD_TOOL_PROGRESS &&
      (toolChatterCompleted.length !== 1 ||
       toolChatterCompleted[0]?.response?.output?.some(x => x.type === "message"))) {
    throw new Error("disabled tool-progress suppression failed");
  }

  const unsafeProgress = {
    output: [
      { id: "msg_reasoning", type: "message", role: "assistant", content: [{ type: "output_text", text: "Wait, I need to reason through every branch before I call the tool." }] },
      { id: "fc_reasoning", type: "function_call", call_id: "call_reasoning", name: "shell_command", arguments: "{}" }
    ]
  };
  const unsafeIds = safeProgressMessageIds(unsafeProgress);
  suppressMessagesWithToolCalls(unsafeProgress, unsafeIds);
  if (unsafeProgress.output.some(x => x.type === "message")) {
    throw new Error("unsafe tool chatter was forwarded");
  }

  const finalMessage = new SseTranslator(p.maps);
  finalMessage.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "msg_final", type: "message", role: "assistant", content: [] }
  }));
  finalMessage.translate("data: " + JSON.stringify({
    type: "response.output_text.delta",
    item_id: "msg_final",
    output_index: 0,
    content_index: 0,
    delta: "Готово."
  }));
  const finalMessageCompleted = parseSseJsonEvents(finalMessage.translate("data: " + JSON.stringify({
    type: "response.completed",
    response: { id: "resp_final", status: "completed", output: [] }
  })));
  if (finalMessageCompleted.length !== 3 ||
      finalMessageCompleted[0]?.type !== "response.output_item.added" ||
      finalMessageCompleted[1]?.type !== "response.output_text.delta" ||
      finalMessageCompleted[2]?.type !== "response.completed") {
    throw new Error("final assistant message buffering failed");
  }

  const malformedToolTail = new SseTranslator(p.maps, { allowAutoContinue: true });
  malformedToolTail.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "msg_malformed_tool", type: "message", role: "assistant", content: [] }
  }));
  malformedToolTail.translate("data: " + JSON.stringify({
    type: "response.output_text.delta",
    item_id: "msg_malformed_tool",
    output_index: 0,
    content_index: 0,
    delta: "</function>\n</tool_call>"
  }));
  const malformedToolCompleted = malformedToolTail.translate("data: " + JSON.stringify({
    type: "response.completed",
    response: { id: "resp_malformed_tool", status: "completed", output: [] }
  }));
  if (malformedToolCompleted.length || !malformedToolTail.needsContinuation) {
    throw new Error("malformed tool tail was accepted as task completion");
  }

  const validCheckpoint = [
    "# CONTEXT CHECKPOINT SUMMARY",
    "## CURRENT TASK", "Task.",
    "## WORK COMPLETED", "Done.",
    "## DECISIONS AND CONSTRAINTS", "Constraints.",
    "## STATE SNAPSHOT", "State.",
    "## OPEN ISSUES", "Issues.",
    "## PARKED TASKS", "None.",
    "## NEXT ACTION", "Continue."
  ].join("\n");
  if (!isValidCompactionText(validCheckpoint) || isValidCompactionText(`${validCheckpoint}\n<tool_call>`)) {
    throw new Error("compaction output validation failed");
  }
  const markdownCheckpoint = [
    "# CONTEXT CHECKPOINT SUMMARY",
    "## CURRENT TASK",
    "Текущая задача",
    "## WORK COMPLETED",
    "Выполненная работа",
    "## DECISIONS AND CONSTRAINTS",
    "Ограничения",
    "## STATE SNAPSHOT",
    "Состояние",
    "## OPEN ISSUES",
    "Открытые вопросы",
    "## PARKED TASKS",
    "Нет.",
    "## NEXT ACTION",
    "Продолжить."
  ].join("\n");
  if (!isValidCompactionText(markdownCheckpoint)) {
    throw new Error("markdown compaction output validation failed");
  }
  const preservedCheckpoint = buildCompactionRecoverySummary({ input: [{
    role: "user",
    content: [{ type: "input_text", text: `Another language model started to solve this problem.\n${markdownCheckpoint}` }]
  }] });
  if (!isValidCompactionText(preservedCheckpoint) || preservedCheckpoint === markdownCheckpoint ||
    !preservedCheckpoint.includes("восстановительный fallback")) {
    throw new Error("stale checkpoint fallback detection failed");
  }
  const freshReasoningCheckpoint = markdownCheckpoint.replace("Текущая задача", "Свежая задача после последних инструментов");
  const reasoningOnlyCompaction = new SseTranslator(p.maps, { isCompaction: true, recoverySummary: preservedCheckpoint });
  const hiddenReasoning = reasoningOnlyCompaction.translate("data: " + JSON.stringify({
    type: "response.reasoning_text.delta",
    item_id: "reasoning_compaction",
    delta: freshReasoningCheckpoint
  }));
  if (hiddenReasoning.length !== 0) throw new Error("compaction reasoning leaked downstream");
  const recoveredReasoning = parseSseJsonEvents(reasoningOnlyCompaction.translate("data: " + JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp_reasoning_compaction",
      status: "completed",
      output: [{ id: "reasoning_compaction", type: "reasoning", content: [{ type: "reasoning_text", text: freshReasoningCheckpoint }] }],
      usage: { input_tokens: 100, output_tokens: 300, total_tokens: 400 }
    }
  })));
  if (recoveredReasoning.length !== 7 || recoveredReasoning[2]?.delta !== freshReasoningCheckpoint ||
    recoveredReasoning[6]?.response?.output?.[0]?.content?.[0]?.text !== freshReasoningCheckpoint) {
    throw new Error("reasoning-only compaction recovery failed");
  }
  const wrappedCheckpoint = `Another language model started to solve this problem and produced a summary of its thinking process.\n${markdownCheckpoint}`;
  const checkpointHash = checkpointSummaryHash(wrappedCheckpoint);
  if (!checkpointHash || checkpointHash !== checkpointSummaryHash(`${wrappedCheckpoint}\n\n[COLD MEMORY: test]`)) {
    throw new Error("checkpoint summary identity normalization failed");
  }
  CHECKPOINT_BY_SUMMARY.set(checkpointHash, "checkpoint-selftest.json");
  const matchedCheckpoint = checkpointForRequest({ input: [{ role: "user", content: wrappedCheckpoint }] }, "missing", "llm");
  CHECKPOINT_BY_SUMMARY.delete(checkpointHash);
  if (matchedCheckpoint !== "checkpoint-selftest.json") {
    throw new Error("checkpoint summary identity lookup failed");
  }
  CHECKPOINT_BY_KEY.set("model:llm", "stale-model-checkpoint.json");
  if (checkpointForRequest({ input: [{ role: "user", content: wrappedCheckpoint.replace("Task.", "Different task.") }] }, "missing", "llm") !== null) {
    throw new Error("stale model checkpoint contaminated an unrelated request");
  }
  CHECKPOINT_BY_KEY.delete("model:llm");
  const recoverySummary = buildCompactionRecoverySummary({
    input: [{ role: "user", content: [{ type: "input_text", text: "Продолжить проверку проекта" }] }]
  });
  const invalidCompaction = new SseTranslator(p.maps, { isCompaction: true, recoverySummary });
  invalidCompaction.translate("data: " + JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { id: "msg_bad_compaction", type: "message", role: "assistant", content: [] }
  }));
  invalidCompaction.translate("data: " + JSON.stringify({
    type: "response.output_text.delta",
    item_id: "msg_bad_compaction",
    output_index: 0,
    content_index: 0,
    delta: "<tool_call><function=shell_command>"
  }));
  const recoveredCompaction = parseSseJsonEvents(invalidCompaction.translate("data: " + JSON.stringify({
    type: "response.completed",
    response: { id: "resp_bad_compaction", status: "completed", output: [] }
  })));
  if (recoveredCompaction.length !== 7 ||
      recoveredCompaction.some(event => JSON.stringify(event).includes("<tool_call>")) ||
      recoveredCompaction[2]?.delta !== repairCompactionText("<tool_call><function=shell_command>", recoverySummary) ||
      recoveredCompaction[6]?.response?.output?.[0]?.content?.[0]?.text !== repairCompactionText("<tool_call><function=shell_command>", recoverySummary)) {
    throw new Error("invalid compaction recovery failed");
  }

  const clippedCheckpoint = `${validCheckpoint}\nНезавершённый фрагмент`;
  const repairedClipped = repairCompactionText(clippedCheckpoint, recoverySummary, true);
  if (!isValidCompactionText(repairedClipped) || repairedClipped.endsWith("Незавершённый фрагмент")) {
    throw new Error("truncated compaction repair failed");
  }

  const switchedTaskRequest = {
    input: [
      { role: "user", content: `${COMPACT_SUMMARY_PREFIXES[0]}\n${validCheckpoint.replace("Task.", "Старая задача: собрать ZIP-релиз.")}` },
      { role: "user", content: "# ЗАДАЧА: ПРЕВРАТИТЬ ТЕКУЩУЮ ИГРУ В ЗРЕЛИЩНЫЙ ACTION-SURVIVAL\nПолностью переработать карту, боевую систему, события, эффекты и HUD." },
      { type: "function_call", name: "update_plan", arguments: JSON.stringify({ plan: [
        { step: "Проанализировать карту и боевую систему", status: "in_progress" },
        { step: "Реализовать переработку и проверить сборку", status: "pending" }
      ] }) },
      { type: "function_call", name: "exec_command", arguments: "{\"cmd\":\"read arena.js\"}" },
      { role: "user", content: "Починил тебе MCP" },
      { role: "user", content: "You are performing a CONTEXT CHECKPOINT COMPACTION." }
    ]
  };
  const switchedContinuity = buildCompactionContinuity(switchedTaskRequest);
  const staleButValid = validCheckpoint.replace("Task.", "Завершить старую сборку ZIP.").replace("Continue.", "Повторно запустить smoke test.");
  const guardedSwitch = finalizeCompactionText(staleButValid, buildCompactionRecoverySummary(switchedTaskRequest), false, switchedContinuity);
  const guardedMetrics = compactionTextMetrics(guardedSwitch);
  if (!isValidCompactionText(guardedSwitch) ||
      !guardedMetrics.sections.get("CURRENT TASK").includes("ACTION-SURVIVAL") ||
      !guardedMetrics.sections.get("CURRENT TASK").includes("Починил тебе MCP") ||
      !guardedMetrics.sections.get("NEXT ACTION").includes("Проанализировать карту и боевую систему") ||
      guardedMetrics.sections.get("NEXT ACTION").includes("smoke test")) {
    throw new Error(`active task continuity guard failed: ${JSON.stringify({ switchedContinuity, current: guardedMetrics.sections.get("CURRENT TASK"), next: guardedMetrics.sections.get("NEXT ACTION") })}`);
  }
  const completedPlanCheckpoint = `# CONTEXT CHECKPOINT SUMMARY
## CURRENT TASK
- Переработать оружие.
## WORK COMPLETED
- Commit 1: инфраструктура ЗАКОММИЧЕН как 85c08d9; проверки пройдены.
## DECISIONS AND CONSTRAINTS
- Сохранять изменения.
## STATE SNAPSHOT
- Дерево чистое.
## OPEN ISSUES
- Commit 2 не выполнен.
## PARKED TASKS
- Нет.
## NEXT ACTION
- Начать Commit 2.`;
  const completedPlanContinuity = {
    task: "Переработать оружие.",
    latestUpdate: "",
    plan: [
      { step: "Commit 1: инфраструктура", status: "in_progress" },
      { step: "Commit 2: визуальные эффекты", status: "pending" }
    ],
    activeStep: "Commit 1: инфраструктура"
  };
  const reconciledPlan = compactionTextMetrics(enforceCompactionContinuity(completedPlanCheckpoint, completedPlanContinuity));
  const unrelatedCompletion = reconcileContinuityPlan(completedPlanContinuity, "- Разведка для Commit 1 завершена.\n- Commit 1: старая задача ЗАКОММИЧЕН как abc1234.");
  if (unrelatedCompletion.plan[0].status !== "in_progress") throw new Error("unrelated commit or investigation falsely completed implementation");
  const failedCompletion = reconcileContinuityPlan(completedPlanContinuity, "- Commit 1: инфраструктура не завершена, патч отклонён.");
  if (failedCompletion.plan[0].status !== "in_progress") throw new Error("failed patch falsely completed implementation");
  const negatedCompletion = reconcileContinuityPlan(completedPlanContinuity, "- Commit 1: инфраструктура не завершена.\n- Другая задача completed.");
  if (negatedCompletion.plan[0].status !== "in_progress") throw new Error("negation or adjacent completion contaminated plan status");
  const staleDiscovery = { ...completedPlanContinuity, plan: [{ step: "Разведка проекта", status: "in_progress" }], activeStep: "Разведка проекта" };
  const discoveryResult = compactionTextMetrics(enforceCompactionContinuity(completedPlanCheckpoint, staleDiscovery));
  if (!discoveryResult.sections.get("NEXT ACTION").includes("Начать Commit 2")) throw new Error("stale plan overwrote fresh next action");
  if (!reconciledPlan.sections.get("CURRENT TASK").includes("[completed] Commit 1") ||
      !reconciledPlan.sections.get("NEXT ACTION").includes("Commit 2") ||
      reconciledPlan.sections.get("NEXT ACTION").includes("Commit 1")) {
    throw new Error("completed plan step reconciliation failed");
  }
  const envelopedContinuity = buildCompactionContinuity({ input: [
    { role: "user", content: `# AGENTS.md instructions\n\n<INSTRUCTIONS>\n${"policy ".repeat(1200)}\n</INSTRUCTIONS>` },
    { role: "user", content: "# Files pasted by the user:\n\n## Design bible: C:\\attachments\\request.txt\n\nPasted text contains the user's request.\n\n## My request:" },
    { role: "user", content: "You are performing a CONTEXT CHECKPOINT COMPACTION." }
  ] });
  if (!envelopedContinuity.task.includes("Files pasted by the user") || envelopedContinuity.task.includes("AGENTS.md")) {
    throw new Error("instruction envelope was misclassified as the active user task");
  }
  const approvalContinuity = buildCompactionContinuity({ input: [
    { role: "user", content: "Исправь компакцию и проверь тестами" },
    { role: "user", content: "Да, делай" },
    { role: "user", content: "Create a handoff summary for another LLM" }
  ] });
  if (!approvalContinuity.task.includes("Исправь компакцию") || approvalContinuity.latestUpdate !== "Да, делай") {
    throw new Error("continuation-only user update replaced the active task");
  }
  const postCheckpointApproval = buildCompactionContinuity({ input: [
    { role: "user", content: `${COMPACT_SUMMARY_PREFIXES[0]}\n${validCheckpoint.replace("Task.", "Исправить столкновения на арене.")}` },
    { role: "user", content: "Да, делай" },
    { role: "user", content: "You are performing a CONTEXT CHECKPOINT COMPACTION." }
  ] });
  if (!postCheckpointApproval.task.includes("Исправить столкновения") || postCheckpointApproval.latestUpdate !== "Да, делай") {
    throw new Error("post-checkpoint confirmation lost the checkpoint task");
  }
  const temporaryMaintenanceContinuity = buildCompactionContinuity({ input: [
    { role: "user", content: `${COMPACT_SUMMARY_PREFIXES[0]}\n${validCheckpoint.replace("Task.", "Завершить визуальную переработку трёх арен.")}` },
    { role: "user", content: "Извини, я тебя прерву, но перед продолжением переиндексируй проект через MCP, затем продолжай работу" },
    { type: "function_call", namespace: "mcp__codebase_memory_mcp", name: "index_repository", arguments: "{}" },
    { type: "function_call_output", output: '{"status":"indexed"}' },
    { type: "function_call", name: "exec_command", arguments: '{"cmd":"read arena.js"}' },
    { role: "user", content: "You are performing a CONTEXT CHECKPOINT COMPACTION." }
  ] });
  if (!temporaryMaintenanceContinuity.task.includes("визуальную переработку трёх арен") ||
      !temporaryMaintenanceContinuity.latestUpdate.includes("переиндексируй") ||
      !temporaryMaintenanceContinuity.temporaryUpdate) {
    throw new Error(`temporary maintenance replaced primary task: ${JSON.stringify(temporaryMaintenanceContinuity)}`);
  }
  const scopedMaintenance = buildCompactionContinuity({ input: [
    { role: "user", content: `${COMPACT_SUMMARY_PREFIXES[0]}\n${validCheckpoint.replace("Task.", "Завершить визуальную переработку трёх арен.")}` },
    { role: "user", content: "Извини, я тебя прерву: через codebase memory старый проект new game удалить и добавить актуальный проект" },
    { role: "user", content: "You are performing a CONTEXT CHECKPOINT COMPACTION." }
  ] });
  if (!scopedMaintenance.latestUpdate.includes("Не удалять каталог или файлы с диска")) {
    throw new Error(`MCP maintenance scope was lost: ${JSON.stringify(scopedMaintenance)}`);
  }
  const switchedPrepared = clone(switchedTaskRequest);
  applyCompactionPolicy(switchedPrepared, 4096, switchedContinuity);
  if (!switchedPrepared.instructions.includes("ACTION-SURVIVAL") || !messageContentText(switchedPrepared.input.at(-1).content).includes("ACTIVE PLAN")) {
    throw new Error("compaction continuity anchor injection failed");
  }

  const compactProbe = {
    input: [
      { type: "function_call", call_id: "broken_call", name: "fetch_url", arguments: '{"url":"https://ghcr.io/v2/' },
      { role: "user", content: [{ type: "input_text", text: "You are performing a CONTEXT CHECKPOINT COMPACTION." }] }
    ]
  };
  if (!isCompactionRequest(compactProbe)) {
    throw new Error("compaction request detection failed");
  }
  if (isCompactionRequest({ input: [
    { role: "user", content: [{ type: "input_text", text: "Another language model started to solve this problem. CONTEXT CHECKPOINT SUMMARY" }] },
    { role: "user", content: [{ type: "input_text", text: "Продолжай обычную работу" }] }
  ] })) {
    throw new Error("historical summary was misclassified as a compaction request");
  }
  const compactCapped = prepareRequest(compactProbe);
  applyCompactionPolicy(compactCapped.body, 4096);
  if (compactCapped.body.max_output_tokens !== 4096) {
    throw new Error("compaction max_output_tokens cap failed");
  }
  if (compactCapped.historyRepairs.length !== 1 || compactCapped.body.input[0].arguments !== "{}") {
    throw new Error("malformed historical function call repair failed");
  }
  const truncatedUpdateBody = {
    input: [
      {
        role: "user",
        content: "Another language model started to solve this problem.\n\n# CONTEXT CHECKPOINT SUMMARY\n\n## CURRENT TASK\n\n- AUTHORITATIVE ACTIVE USER REQUEST: Посмотри логи фризов\n\n## WORK COMPLETED\n\n- Старые шаги выполнены.\n\n## DECISIONS AND CONSTRAINTS\n\n- Русский язык.\n\n## STATE SNAPSHOT\n\n- Окно 18:58\n\n## OPEN ISSUES\n\n- Нет.\n\n## PARKED TASKS\n\n- Нет.\n\n## NEXT ACTION\n\n- Уточнить в play.log старое окно 18:58:00."
      },
      { role: "user", content: "погоди, до обновления была же эта проблема, проверь make.rs" },
      { role: "assistant", content: "Нашёл коммит a398502 в make.rs с dropped_once." }
    ]
  };
  const truncatedContinuity = buildCompactionContinuity(truncatedUpdateBody);
  const truncatedRecovery = buildCompactionRecoverySummary(truncatedUpdateBody, truncatedContinuity);
  const partialModelSummary = "# CONTEXT CHECKPOINT SUMMARY\n\n## CURRENT TASK\n\n- Посмотри логи фризов\n\n## WORK COMPLETED\n\n- Старые шаги выполнены.\n\n## DECISIONS AND CONSTRAINTS\n\n- Русский язык.\n\n## STATE SNAPSHOT\n\n- Обрыв по лимиту токенов";
  const repairedAfterUpdate = finalizeCompactionText(partialModelSummary, truncatedRecovery, true, truncatedContinuity);
  const repairedMetrics = compactionTextMetrics(repairedAfterUpdate);
  if (repairedMetrics.sections.get("NEXT ACTION").includes("18:58:00") ||
      !repairedMetrics.sections.get("NEXT ACTION").includes("make.rs") ||
      !repairedMetrics.sections.get("WORK COMPLETED").includes("a398502")) {
    throw new Error("truncated compaction repair revived stale NEXT ACTION or dropped fresh progress");
  }
  const kvProbe = {
    instructions: "STABLE SYSTEM PREFIX",
    input: [
      { role: "user", content: "hello" },
      { role: "assistant", content: "world" },
      { role: "user", content: [{ type: "input_text", text: "You are performing a CONTEXT CHECKPOINT COMPACTION." }] }
    ]
  };
  applyCompactionPolicy(kvProbe, 4096, null, { preserveKvCache: true });
  if (kvProbe.instructions !== "STABLE SYSTEM PREFIX") {
    throw new Error("KV cache preservation altered instructions prefix");
  }
  if (!messageContentText(kvProbe.input[2].content).includes("COMPACTION OUTPUT CONTRACT:")) {
    throw new Error("KV cache preservation failed to append contract into tail message");
  }
  const largeHistoryProbe = {
    input: [
      { role: "user", content: "Init project" },
      { type: "reasoning", content: [{ type: "reasoning_text", text: "MIDDLE_REASONING_FACT must survive fast compaction" }] },
      { type: "function_call_output", call_id: "middle_evidence", output: "MIDDLE_TOOL_RESULT must survive fast compaction" },
      ...Array.from({ length: 20 }, (_, i) => ({ type: "function_call_output", call_id: `c_${i}`, output: `Long output `.repeat(150) })),
      { role: "user", content: [{ type: "input_text", text: "You are performing a CONTEXT CHECKPOINT COMPACTION." }] }
    ]
  };
  const beforeLen = largeHistoryProbe.input.length;
  prepareFastCompactionBody(largeHistoryProbe);
  const fastCompactionFacts = messageContentText(largeHistoryProbe.input[0].content);
  if (largeHistoryProbe.input.length >= beforeLen || !fastCompactionFacts.includes("СТРУКТУРИРОВАННАЯ ВЫЖИМКА") ||
      !fastCompactionFacts.includes("MIDDLE_REASONING_FACT") || !fastCompactionFacts.includes("MIDDLE_TOOL_RESULT")) {
    throw new Error("prepareFastCompactionBody failed to compress large history");
  }
  const resumeTask = "Доработать обработчик научных измерений и проверить граничные случаи.";
  const resumeStep = "- Добавить проверку пустой выборки в measurements.js.";
  const resumeSummary = validCheckpoint.replace("Task.", resumeTask).replace("\nContinue.", `\n${resumeStep}`);
  const resumeEcho = resumeSummary.replace(resumeStep, `- Продолжить решение активной задачи: ${resumeTask.slice(0, 40)}. Опираться на последние найденные факты.`);
  const resumeInput = [{ role: "user", content: resumeSummary }, { role: "user", content: "You are performing a CONTEXT CHECKPOINT COMPACTION." }];
  const recoveredNext = candidate => compactionTextMetrics(finalizeCompactionText(candidate, "", false, buildCompactionContinuity({ input: resumeInput }))).sections.get("NEXT ACTION");
  if (recoveredNext(resumeEcho) !== resumeStep ||
      recoveredNext(resumeSummary.replace(resumeStep, "- Прогнать регрессионный тест measurements.test.js.")) !== "- Прогнать регрессионный тест measurements.test.js.") {
    throw new Error("compaction must restore a concrete prior step only when the new next action is generic");
  }
  const resumeProbe = { input: [{ role: "user", content: resumeSummary.replace("Done.", "Полный diff sample.diff прочитан.") }] };
  const resumeMeta = { allowAutoContinue: true };
  appendPostCompactContinuationRule(resumeProbe, resumeMeta);
  const resumeText = messageContentText(resumeProbe.input[0].content);
  if (!resumeText.includes("complete review of sample.diff") || !resumeText.endsWith(resumeStep)) {
    throw new Error("post-compaction directive must carry the completed review and first unfinished operation");
  }
  const reviewStream = (cmd, extraMeta = {}) => {
    const stream = new SseTranslator(toolMaps(), { ...resumeMeta, ...extraMeta });
    const args = JSON.stringify({ cmd });
    const call = { type: "function_call", id: "fc_review", call_id: "call_review", name: "exec_command", arguments: args };
    const events = [
      { type: "response.output_item.added", output_index: 0, item: { ...call, arguments: "" } },
      { type: "response.function_call_arguments.delta", item_id: call.id, delta: args },
      { type: "response.output_item.done", output_index: 0, item: call },
      { type: "response.completed", response: { output: [call] } }
    ].flatMap(event => stream.translate(`data: ${JSON.stringify(event)}`));
    return { stream, events };
  };
  const broadReview = reviewStream("Get-Content sample.diff -TotalCount 200");
  const fullCatReview = reviewStream("Get-Content sample.diff");
  const headerSliceReview = reviewStream("Get-Content sample.diff -TotalCount 15");
  const searchReview = reviewStream("findstr /n \"sample detail\" sample.diff");
  const selectStringReview = reviewStream("Select-String -Path sample.diff -Pattern 'fn send_published'");
  const exactReview = reviewStream("Get-Content sample.diff | Select-Object -Skip 200 -First 12");
  const sourceReview = reviewStream("Get-Content measurements.js | Select-Object -First 12");
  const depthExhaustedReview = reviewStream("Get-Content sample.diff -TotalCount 200", { continuationDepth: 2, allowAutoContinue: false });
  if (broadReview.events.length || broadReview.stream.continuationReason !== "reviewed-diff-reread" ||
      !broadReview.stream.blockedReviewedCall?.cmdPreview.includes("TotalCount 200") ||
      fullCatReview.events.length || fullCatReview.stream.continuationReason !== "reviewed-diff-reread" ||
      !headerSliceReview.events.some(event => event.includes("response.output_item.done")) ||
      !searchReview.events.some(event => event.includes("response.output_item.done")) ||
      !selectStringReview.events.some(event => event.includes("response.output_item.done")) ||
      !exactReview.events.some(event => event.includes("response.output_item.done")) ||
      !sourceReview.events.some(event => event.includes("response.output_item.done")) ||
      !depthExhaustedReview.events.some(event => event.includes("response.output_item.done")) ||
      depthExhaustedReview.events.some(event => event.includes("повторно запросила"))) {
    throw new Error("reviewed diff replay guard regression check failed");
  }

  // Regression test 1: Huge reasoning must NOT evict chronological tool calls & tool outputs in extractRecentCompactionEvidence
  const reasoningHeavyInput = [{ role: "user", content: "Task" }];
  for (let i = 0; i < 30; i++) {
    reasoningHeavyInput.push({ type: "reasoning", content: [{ type: "reasoning_text", text: `REASONING_MONOLOGUE_${i} ` + "x".repeat(1600) }] });
    reasoningHeavyInput.push({ type: "function_call", call_id: `call_${i}`, name: "exec_command", arguments: JSON.stringify({ cmd: `cargo check step_${i}` }) });
    reasoningHeavyInput.push({ type: "function_call_output", call_id: `call_${i}`, output: `RESULT_LINE_${i}\nExit code: 0\nsome detail line_${i}` });
  }
  const evText = extractRecentCompactionEvidence({ input: reasoningHeavyInput }, 12000);
  if (!evText.includes("RESULT_LINE_29") || !evText.includes("cargo check step_29") || !evText.includes("\nExit code: 0\n")) {
    throw new Error("extractRecentCompactionEvidence failed to prioritize chronological tool evidence and preserve newlines");
  }

  // Regression test 2: extractRecentProgressSummary must separate failed patches from applied patches and capture multi-file patches
  const patchProbe = {
    input: [
      { type: "custom_tool_call", call_id: "p_ok", name: "apply_patch", input: "*** Begin Patch\n*** Update File: a.rs\n*** Add File: b.rs\n*** End Patch" },
      { type: "custom_tool_call_output", call_id: "p_ok", output: "Exit code: 0\nSuccess. Updated 2 files." },
      { type: "custom_tool_call", call_id: "p_fail", name: "apply_patch", input: "*** Begin Patch\n*** Update File: broken.rs\n*** End Patch" },
      { type: "custom_tool_call_output", call_id: "p_fail", output: "Exit code: 1\napply_patch verification failed: Failed to find context" }
    ]
  };
  const prog = extractRecentProgressSummary(patchProbe);
  if (!prog.some(l => l.includes("Применён патч к: a.rs, b.rs")) || !prog.some(l => l.includes("[НЕУДАЧНЫЙ ПАТЧ] broken.rs"))) {
    throw new Error(`extractRecentProgressSummary patch verification failed: ${JSON.stringify(prog)}`);
  }

  // Regression test 3: enforceCompactionContinuity must preserve concrete NEXT ACTION even when CURRENT TASK is paraphrased/translated
  const concreteNextAction = "- Прочитать crates/victory-gpu/src/host.rs:9475-9590 и исправить tuple деструктуризацию в send_published.";
  const translatedCheckpoint = `# CONTEXT CHECKPOINT SUMMARY
## CURRENT TASK
- Fix 30fps framerate and port PR #80 split_send without freezes.
## WORK COMPLETED
- Патчи в host.rs применены.
## DECISIONS AND CONSTRAINTS
- Работать на русском.
## STATE SNAPSHOT
- git status clean.
## OPEN ISSUES
- Осталась ошибка компиляции в send_published.
## PARKED TASKS
- Нет.
## NEXT ACTION
${concreteNextAction}`;
  const russianTaskContinuity = {
    task: "не забывай, копайся детально в всем, максимум оптимизации, дай стабильные 30fps",
    previousTask: "не забывай, копайся детально в всем, максимум оптимизации, дай стабильные 30fps",
    plan: [],
    activeStep: "",
    previousNext: ""
  };
  const guardedTranslated = compactionTextMetrics(enforceCompactionContinuity(translatedCheckpoint, russianTaskContinuity));
  if (guardedTranslated.sections.get("NEXT ACTION").trim() !== concreteNextAction) {
    throw new Error(`enforceCompactionContinuity overwrote concrete NEXT ACTION on task paraphrase: ${guardedTranslated.sections.get("NEXT ACTION")}`);
  }

  // Regression test 4: prepareFastCompactionBody handles array-formatted tool outputs and trims orphan leading tool outputs
  const arrayOutProbe = {
    input: [
      { role: "user", content: "Fix bug" },
      ...Array.from({ length: 10 }, (_, i) => ([
        { type: "function_call", call_id: `arr_${i}`, name: "exec_command", arguments: JSON.stringify({ cmd: `cmd_${i}` }) },
        { type: "function_call_output", call_id: `arr_${i}`, output: [{ type: "input_text", text: `H_${i}_` + "Z".repeat(4000) + `_T_${i}` }] }
      ])).flat(),
      { role: "user", content: "You are performing a CONTEXT CHECKPOINT COMPACTION." }
    ]
  };
  prepareFastCompactionBody(arrayOutProbe);
  const tailOutputs = arrayOutProbe.input.slice(1, -1).filter(x => x.type === "function_call_output");
  if (!tailOutputs.length || JSON.stringify(tailOutputs[0].output).length > 2200 ||
      arrayOutProbe.input[1].type === "function_call_output") {
    throw new Error("prepareFastCompactionBody failed to bound array tool outputs or trim orphan leading output");
  }

  const mixedInstructions = prepareRequest({
    model: "llm",
    instructions: "BASE INSTRUCTIONS",
    input: [
      { role: "user", content: [{ type: "input_text", text: "first user" }] },
      { role: "system", content: [{ type: "input_text", text: "MID SYSTEM" }] },
      { role: "assistant", content: [{ type: "output_text", text: "assistant reply" }] },
      { role: "developer", content: [{ type: "input_text", text: "DEV RULES" }] },
      { role: "system", content: [{ type: "input_text", text: "MID SYSTEM" }] },
      { role: "user", content: "second user" }
    ]
  });

  if (mixedInstructions.body.input.some(x =>
      x && typeof x === "object" &&
      (String(x.role || "").toLowerCase() === "system" ||
       String(x.role || "").toLowerCase() === "developer"))) {
    throw new Error("system/developer message remained in Responses history");
  }
  if (!mixedInstructions.body.instructions.startsWith("BASE INSTRUCTIONS\n\nMID SYSTEM\n\nDEV RULES")) {
    throw new Error("system/developer instruction merge failed");
  }
  if (!mixedInstructions.body.instructions.includes("LOCAL CAPABILITY DISCOVERY PROTOCOL:") ||
      !mixedInstructions.body.instructions.includes("Get-Command/where.exe") ||
      !mixedInstructions.body.instructions.includes("SOURCE DISCOVERY GATE:") ||
      !mixedInstructions.body.instructions.includes("first discovery call MUST") ||
      !mixedInstructions.body.instructions.includes("rg --files")) {
    throw new Error("local capability discovery guidance missing");
  }
  if (mixedInstructions.instructionNormalization.moved !== 3) {
    throw new Error("instruction normalization count failed");
  }
  if (mixedInstructions.body.input.length !== 3 ||
      mixedInstructions.body.input[0].role !== "user" ||
      mixedInstructions.body.input[1].role !== "assistant" ||
      mixedInstructions.body.input[2].role !== "user") {
    throw new Error("instruction normalization changed ordinary history order");
  }

  const agentsUserRequest = prepareRequest({
    model: "llm",
    instructions: "BASE INSTRUCTIONS",
    input: [
      { role: "user", content: [{ type: "input_text", text: "# AGENTS.md instructions\n\n<INSTRUCTIONS>\n### ROLE: AUTONOMOUS PRAGMATIC ENGINEER\nDo work.\n</INSTRUCTIONS>" }] },
      { role: "user", content: "Implement the feature" }
    ]
  });
  if (agentsUserRequest.body.input.length !== 1 || agentsUserRequest.body.input[0].content !== "Implement the feature") {
    throw new Error("agents user envelope extraction failed");
  }
  if (!agentsUserRequest.body.instructions.includes("ROLE: AUTONOMOUS PRAGMATIC ENGINEER")) {
    throw new Error("agents instruction not moved to instructions");
  }

  const compactWithAgents = prepareRequest({
    model: "llm",
    instructions: "BASE INSTRUCTIONS",
    input: [
      { role: "user", content: "# AGENTS.md instructions\n\n<INSTRUCTIONS>\n### ROLE: AUTONOMOUS PRAGMATIC ENGINEER\nDo work.\n</INSTRUCTIONS>" },
      { role: "user", content: "Initial task" },
      { role: "assistant", content: "Working..." },
      { role: "user", content: `${COMPACT_SUMMARY_PREFIXES[0]}\n${validCheckpoint}` },
      { role: "user", content: "Continue work" }
    ]
  });
  if (!compactWithAgents.body.instructions.includes("ROLE: AUTONOMOUS PRAGMATIC ENGINEER")) {
    throw new Error("agents instructions missing after compaction");
  }
  for (const { body } of [agentsUserRequest, compactWithAgents]) {
    if (!body.instructions.includes("For questions, audits, or diagnosis, inspect and report.") ||
        !body.instructions.includes("Publish only when the user explicitly requests it.") ||
        body.instructions.includes("AUTONOMOUS EXECUTION PROTOCOL:")) {
      throw new Error("local workflow missing or conflicting");
    }
    if (prepareRequest(body).body.instructions.split("LOCAL CODEX WORKFLOW:").length !== 2) {
      throw new Error("local workflow duplicated on replay");
    }
  }
  if (compactWithAgents.body.input.some(x => messageContentText(x && x.content).includes("ROLE: AUTONOMOUS PRAGMATIC ENGINEER"))) {
    throw new Error("agents envelope remained in compacted input history");
  }

  const summaryPrefix = COMPACT_SUMMARY_PREFIXES[0];
  const postCompact = {
    model: "llm",
    input: [
      { role: "user", content: "OLD USER A".repeat(1200) },
      { type: "message", role: "assistant", content: [{ type: "output_text", text: "canonical/non-user context marker" }] },
      { role: "user", content: "CURRENT USER REQUEST: fix the collision regression exactly" },
      { role: "user", content: summaryPrefix + "\ncompact summary" }
    ]
  };
  const prune = prunePostCompactionUserHistory(postCompact, 0);
  if (!prune.foundSummary || prune.removed !== 1 || prune.keptCurrent !== 1 || prune.keptOld !== 0) {
    throw new Error(`post-compaction history pruning failed: ${JSON.stringify(prune)}`);
  }
  const texts = postCompact.input.map(x => messageContentText(x.content));
  if (texts.some(x => x.startsWith("OLD USER A")) ||
    !texts.includes("canonical/non-user context marker") ||
    !texts.includes("CURRENT USER REQUEST: fix the collision regression exactly") ||
    !postCompact.input.some(isCompactionSummaryItem)) {
    throw new Error("post-compaction pruning lost current task/canonical context or kept stale user history");
  }
  const preCompact = {
    instructions: "BASE",
    input: [
      { role: "developer", content: "DEVELOPER BEFORE SUMMARY" },
      { type: "function_call", call_id: "old_call", name: "read_file", arguments: "{}" },
      { type: "function_call_output", call_id: "old_call", output: "old tool output" },
      { role: "user", content: summaryPrefix + "\nsummary" },
      { role: "user", content: "continue current task" },
      { type: "function_call_output", call_id: "new_call", output: "new tool output" }
    ]
  };
  const prePrune = prunePreCompactionHistory(preCompact);
  if (!prePrune.foundSummary || prePrune.removed !== 3 || preCompact.input.length !== 3 ||
      !preCompact.instructions.includes("DEVELOPER BEFORE SUMMARY") ||
      preCompact.input.some(item => item.call_id === "old_call")) {
    throw new Error(`pre-compaction tool history pruning failed: ${JSON.stringify(prePrune)}`);
  }
  const postCompactTools = {
    instructions: "BASE",
    input: [
      { role: "user", content: summaryPrefix + "\ncompact summary" },
      { type: "function_call_output", output: "A".repeat(9000) },
      { type: "custom_tool_call_output", output: "B".repeat(8000) },
      { type: "function_call_output", output: "RECENT_ONE" },
      { type: "custom_tool_call_output", output: "RECENT_TWO" }
    ]
  };
  const toolPrune = prunePostCompactionToolOutputs(postCompactTools, 1200, 2);
  if (toolPrune.truncated !== 2 || postCompactTools.input[1].output.length !== 1200 ||
    postCompactTools.input[2].output.length !== 1200 ||
    postCompactTools.input[3].output !== "RECENT_ONE" || postCompactTools.input[4].output !== "RECENT_TWO" ||
    !postCompactTools.input[1].output.includes("POST-COMPACTION TOOL OUTPUT TRUNCATED")) {
    throw new Error(`post-compaction tool output pruning failed: ${JSON.stringify(toolPrune)}`);
  }
  const sourceRetention = { input: [{ role: "user", content: summaryPrefix + "\ncompact summary" }] };
  sourceRetention.input.push({ type: "function_call", call_id: "ordinary", name: "exec_command", arguments: JSON.stringify({ cmd: "npm test" }) });
  sourceRetention.input.push({ type: "function_call_output", call_id: "ordinary", output: "T".repeat(30000) });
  for (let index = 0; index < 8; index++) {
    sourceRetention.input.push({ type: "function_call", call_id: `source-${index}`, name: "exec_command", arguments: JSON.stringify({ cmd: `node -e \"fs.readFileSync('src/large.js').slice(${index * 100},${index * 100 + 100})\"` }) });
    sourceRetention.input.push({ type: "function_call_output", call_id: `source-${index}`, output: String(index).repeat(11000) });
  }
  const sourcePrune = prunePostCompactionToolOutputs(sourceRetention, 4000, 2);
  const sourceOutputs = sourceRetention.input.filter(item => /^source-/.test(item.call_id || "") && item.type === "function_call_output");
  if (sourceRetention.input[2].output.length !== 4000 || sourceOutputs[0].output.length >= 11000 ||
    sourceOutputs.slice(1).some(item => item.output.length !== 11000) ||
    !sourceOutputs[0].output.includes("POST-COMPACTION SOURCE OUTPUT TRUNCATED") ||
    sourcePrune.retainedSourceChars < 55000 || sourcePrune.retainedToolChars !== 4000) {
    throw new Error(`post-compaction source retention failed: ${JSON.stringify(sourcePrune)}`);
  }
  if (!appendPostCompactContinuationRule(postCompactTools) || appendPostCompactContinuationRule(postCompactTools) ||
    !postCompactTools.instructions.includes("real user message after that checkpoint") ||
    !postCompactTools.instructions.includes("recorded edit, result, test, or commit evidence")) {
    throw new Error("post-compaction continuation rule failed");
  }

  if (compactCapped.body.reasoning?.effort !== undefined ||
      compactCapped.body.reasoning_effort !== undefined ||
      compactCapped.body.chat_template_kwargs?.reasoning_effort !== undefined ||
      (usesTemplateThinking() &&
       (compactCapped.body.thinking_budget_tokens !== 0 ||
        compactCapped.body.chat_template_kwargs?.enable_thinking !== false ||
        compactCapped.body.chat_template_kwargs?.preserve_thinking !== false)) ||
      (!usesTemplateThinking() &&
       (compactCapped.body.reasoning !== undefined ||
        compactCapped.body.thinking_budget_tokens !== undefined ||
        compactCapped.body.chat_template_kwargs !== undefined)) ||
      compactCapped.body.tool_choice !== "none" ||
      compactCapped.body.parallel_tool_calls !== false) {
    throw new Error("compaction non-thinking/serial/no-tools policy failed");
  }

  if (!looksLikeProgressOnly("I'll check the files first and then continue.") ||
      !looksLikeProgressOnly("Дерево чисто (только мои 4 файла). Причина отказа — скорее всего CRLF vs LF. Пробую применить patch-файлы с `-3` и `--ignore-cr-at-eol` по одному, изолируя конфликты.") ||
      !looksLikeProgressOnly("Конфликт в `draw.rs` один (строка 1682): HEAD использует `buffer_copy_with`, stash — `buffer_copy` + `key`/`stamp`. Беру stash (theirs) — это оптимизация.") ||
      looksLikeProgressOnly("Ничего не меняю, всё уже готово.") ||
      looksLikeProgressOnly("Всё готово, изменения применены и тесты пройдены.") ||
      looksLikeProgressOnly("Проверил файлы. Какой именно режим нужно оставить?")) {
    throw new Error("progress-only terminal detector failed");
  }
  const structuredReply = "Состояние задачи:\n- " + "Запомнил условия проверки карты. ".repeat(11);
  if (!looksLikeTaskCompletion(structuredReply) || looksLikeProgressOnly(structuredReply)) {
    throw new Error("structured final reply was not classified correctly");
  }
  const midTurnBody = { input: [{ role: "user", content: "Примени патчи из stash и проверь сборку" }], tools: [{ type: "function", name: "exec_command" }] };
  const midTurnMsg = "Дерево чисто (только мои 4 файла). Причина отказа — скорее всего CRLF vs LF. Пробую применить patch-файлы с `-3` и `--ignore-cr-at-eol` по одному, изолируя конфликты.";
  if (!needsScopedContinuation(midTurnMsg, midTurnBody)) {
    throw new Error("needsScopedContinuation missed multi-sentence mid-turn progress announcement");
  }
  const midTurnMaps = toolMaps();
  midTurnMaps.functionByName.set("exec_command", { name: "exec_command" });
  const midTurnTr = new SseTranslator(midTurnMaps, { allowAutoContinue: true, continuationDepth: 0, prepared: { body: midTurnBody } });
  midTurnTr.translate("data: " + JSON.stringify({ type: "response.output_text.delta", item_id: "m1", delta: midTurnMsg }));
  const midTurnOut = midTurnTr.translate("data: " + JSON.stringify({ type: "response.completed", response: { output: [] } }));
  if (midTurnOut.length || !midTurnTr.needsContinuation || midTurnTr.continuationReason !== "progress-only-no-tool") {
    throw new Error("SseTranslator failed to trigger AUTO_CONTINUE on multi-sentence mid-turn narration");
  }
  const followIndexTr = new SseTranslator(midTurnMaps, { heartbeatCreatedForwarded: true, nextOutputIndex: 2 });
  const followAdded = parseSseJsonEvents(followIndexTr.translate("data: " + JSON.stringify({ type: "response.output_item.added", item: { id: "fc_follow", call_id: "call_follow", type: "function_call", name: "exec_command", arguments: "" } })));
  if (followAdded[0]?.output_index !== 2) {
    throw new Error("follow-up SseTranslator failed to preserve nextOutputIndex across AUTO_CONTINUE");
  }

  if (!looksLikeInterruptedOrWaitingForInput("Вот на чём я остановилась. Что делаем дальше?") ||
      !looksLikeInterruptedOrWaitingForInput("Я остановилась на этом шаге. Подскажите, как продолжить?") ||
      !looksLikeInterruptedOrWaitingForInput("This is where I stopped. What should we do next?")) {
    throw new Error("interrupted/waiting-for-input detector failed");
  }

  const emptyResumeReq = { model: "llm", input: [{ role: "user", content: " " }] };
  const emptyResumePrepared = prepareRequest(emptyResumeReq);
  if (!messageContentText(emptyResumePrepared.body.input[0].content).includes("Продолжай работу над задачей")) {
    throw new Error("empty resume user message injection failed");
  }

  const assistantTailReq = { model: "llm", input: [{ role: "user", content: "Do work" }, { role: "assistant", content: "Working..." }] };
  const assistantTailPrepared = prepareRequest(assistantTailReq);
  if (assistantTailPrepared.body.input.length !== 3 || !messageContentText(assistantTailPrepared.body.input[2].content).includes("Продолжай работу над задачей")) {
    throw new Error("assistant tail resume injection failed");
  }
  const interruptedInput = [
    { role: "user", content: "Проверь проект и запусти тесты." },
    { role: "assistant", content: "Проверка проекта начата." },
    { role: "user", content: "<turn_aborted>\nThe user interrupted the previous turn on purpose.\n</turn_aborted>" },
    { role: "user", content: "<environment_context>\n</environment_context>" }
  ];
  const resumedFromButton = prepareRequest({ model: "llm", input: interruptedInput });
  if (!resumedFromButton.silentResumeStart ||
      !messageContentText(resumedFromButton.body.input.at(-1)?.content).includes("возобновлена кнопкой") ||
      !needsScopedContinuation("Останавливаюсь по вашему прерыванию. Кратко, где я сейчас.", resumedFromButton.body, true)) {
    throw new Error("Codex button resume did not continue the interrupted task");
  }
  for (const text of ["Стоп.", "Ответь только на новый вопрос."]) {
    const separateTurn = prepareRequest({ model: "llm", input: [...interruptedInput, { role: "user", content: text }] });
    if (separateTurn.resumeContinuation) throw new Error("button resume ignored a newer user message");
  }

  const repeatedInput = [{ role: "user", content: "Create the image" }];
  for (let i = 1; i <= 3; i++) {
    repeatedInput.push({ type: "function_call", call_id: `repeat-${i}`, name: "exec_command", arguments: JSON.stringify({ cmd: "python crop.py" }) });
    repeatedInput.push({ type: "function_call_output", call_id: `repeat-${i}`, output: `Chunk ID: ${i}abc\nWall time: 0.${i} seconds\nProcess exited with code 0\nFinal output:\n` });
  }
  const repeatedPrepared = prepareRequest({ model: "llm", input: repeatedInput });
  if (repeatedPrepared.repeatGuard?.count !== 3 || !JSON.stringify(repeatedPrepared.body.input).includes("REPEAT RECOVERY GUARD")) {
    throw new Error("cross-turn repeat recovery guard failed");
  }
  const changedRepeat = clone({ model: "llm", input: repeatedInput });
  changedRepeat.input.at(-2).arguments = JSON.stringify({ cmd: "python crop.py --verify" });
  if (prepareRequest(changedRepeat).repeatGuard) throw new Error("repeat recovery ignored changed arguments");
  const interleavedRepeat = [{ role: "user", content: "Inspect the source" }];
  for (let i = 1; i <= 3; i++) {
    interleavedRepeat.push({ type: "function_call", call_id: `read-${i}`, name: "exec_command", arguments: JSON.stringify({ cmd: "Get-Content src/large.js -TotalCount 200" }) });
    interleavedRepeat.push({ type: "function_call_output", call_id: `read-${i}`, output: "same source payload" });
    if (i < 3) {
      interleavedRepeat.push({ type: "function_call", call_id: `other-${i}`, name: "exec_command", arguments: JSON.stringify({ cmd: `rg symbol-${i} src` }) });
      interleavedRepeat.push({ type: "function_call_output", call_id: `other-${i}`, output: `different result ${i}` });
    }
  }
  const interleavedPrepared = prepareRequest({ model: "llm", input: interleavedRepeat });
  if (interleavedPrepared.repeatGuard?.count !== 3 || !JSON.stringify(interleavedPrepared.body.input).includes("REPEAT RECOVERY GUARD")) {
    throw new Error("interleaved repeat recovery guard failed");
  }
  const pollingInput = [{ role: "user", content: "Wait for completion" }];
  for (let i = 1; i <= 3; i++) {
    pollingInput.push({ type: "function_call", call_id: `poll-${i}`, name: "write_stdin", arguments: JSON.stringify({ session_id: 7 }) });
    pollingInput.push({ type: "function_call_output", call_id: `poll-${i}`, output: "Script still running" });
  }
  if (prepareRequest({ model: "llm", input: pollingInput }).repeatGuard) throw new Error("polling call triggered repeat recovery");

  const memoryTemp = fs.mkdtempSync(path.join(require("os").tmpdir(), "codex-memory-selftest-"));
  let memoryStore = new MemoryStore(memoryTemp, true);
  try {
    memoryStore.upsert({
      id: "memory-selftest",
      project: "C:/work/rublox",
      problem: "BotBrain syntax error after optimization",
      outcome: "Restored the missing class brace and verified all JavaScript files",
      evidence: ["NODE_CHECK_ALL_TRACKED_JS=PASS"],
      files: ["entities/BotBrain.js"],
      keywords: memoryTokens("BotBrain syntax error optimization missing brace JavaScript"),
      confidence: 1
    });
    memoryStore.close();
    memoryStore = new MemoryStore(memoryTemp, true);
    const recalled = memoryStore.search("Fix another BotBrain JavaScript syntax error", "C:/work/rublox", 3);
    if (recalled.length !== 1 || recalled[0].id !== "memory-selftest") throw new Error("episodic memory retrieval failed");
    const priorMemoryStore = MEMORY_STORE;
    MEMORY_STORE = memoryStore;
    MEMORY_INJECTED_TASKS.clear();
    const memoryRequest = {
      instructions: "<environment_context><cwd>C:/work/rublox</cwd></environment_context>",
      input: [{ id: "memory-task-1", role: "user", content: [{ type: "input_text", text: "Fix another BotBrain JavaScript syntax error" }] }]
    };
    const recalledRequest = memoryInstructionForRequest(memoryRequest);
    if (recalledRequest.count !== 1 || !recalledRequest.block.includes("memory-selftest") || recalledRequest.block.length > MEMORY_MAX_CHARS) {
      throw new Error("episodic memory cross-session injection failed");
    }
    const repeatedRequest = memoryInstructionForRequest(memoryRequest);
    const regressionRequest = memoryInstructionForRequest({
      instructions: "<environment_context><cwd>C:/work/rublox</cwd></environment_context>",
      input: [{ id: "memory-task-2", role: "user", content: "Ошибка BotBrain снова появилась, исправление не работает" }]
    });
    const compactedMemoryRequest = memoryInstructionForRequest({
      instructions: "<environment_context><cwd>C:/work/rublox</cwd></environment_context>",
      input: [{ role: "user", content: `${summaryPrefix}\n## CURRENT TASK\nFix another BotBrain JavaScript syntax error` }]
    });
    MEMORY_STORE = priorMemoryStore;
    MEMORY_INJECTED_TASKS.clear();
    if (repeatedRequest.count || regressionRequest.count || compactedMemoryRequest.count !== 1) {
      throw new Error("episodic memory repeat/regression/post-compaction guard failed");
    }
    const memoryMeta = memoryRequestMeta({ input: [
      { role: "user", content: [{ type: "input_text", text: "Fix BotBrain syntax" }] },
      { type: "custom_tool_call", name: "apply_patch", input: "*** Begin Patch\n*** Update File: entities/BotBrain.js\n*** End Patch" },
      { type: "function_call_output", output: "NODE_CHECK_ALL_TRACKED_JS=PASS\n[main abc1234] fix syntax" }
    ] });
    if (!memoryMeta.hasTest || !memoryMeta.hasCommit || memoryMeta.files[0] !== "entities/BotBrain.js") {
      throw new Error("episodic memory evidence extraction failed");
    }
    if (!memorySanitize("api_key=super-secret-value https://user:pass@example.com").includes("https://user:[REDACTED]@example.com")) throw new Error("episodic memory secret redaction failed");
    if (!memoryStore.forget("memory-selftest") || memoryStore.all().length) throw new Error("episodic memory deletion failed");
    const testInput = [{ role: "user", content: "Test memory injection" }];
    injectMemoryIntoInput({ input: testInput }, "Past fix details");
    if (!testInput[0].content.includes("Past fix details") || !testInput[0].content.includes("EPISODIC KNOWLEDGE")) {
      throw new Error("injectMemoryIntoInput failed");
    }

    const visionTestReq = {
      model: "llm",
      input: [
        { role: "user", content: "Take screenshot" },
        { type: "function_call", call_id: "c1", name: "take_screenshot", arguments: "{}" },
        {
          type: "function_call_output",
          call_id: "c1",
          output: [
            { type: "input_text", text: "Screenshot: 960x540\nSaved to: screen.png" },
            { type: "input_image", image_url: "data:image/png;base64," + "A".repeat(50000) }
          ]
        }
      ]
    };
    const visionPrepared = prepareRequest(visionTestReq);
    const visionFco = visionPrepared.body.input.find(x => x.type === "function_call_output");
    const visionUserImg = visionPrepared.body.input.find(x => x.role === "user" && Array.isArray(x.content) && x.content.some(c => c.type === "input_image"));
    if (!visionUserImg || JSON.stringify(visionFco.output).includes("A".repeat(100))) {
      throw new Error("vision bridge or base64 extraction failed");
    }
    const secondScreenshot = [
      { type: "function_call", call_id: "c2", name: "take_screenshot", arguments: "{}" },
      { type: "function_call_output", call_id: "c2", output: [{ type: "input_image", image_url: "data:image/png;base64,BBBB" }] }
    ];
    const secondVisionReq = { ...visionTestReq, input: [...visionTestReq.input, ...secondScreenshot] };
    const nextVision = prepareRequest(secondVisionReq).body.input;
    if (JSON.stringify(nextVision.slice(0, visionPrepared.body.input.length)) !== JSON.stringify(visionPrepared.body.input) ||
        nextVision.at(-1)?.content?.at(-1)?.image_url !== "data:image/png;base64,BBBB") {
      throw new Error("appended screenshot changed the prior vision prefix");
    }
    const compactVision = clone(secondVisionReq);
    bridgeVisionToolOutputs(compactVision, true);
    if (compactVision.input.filter(item => item.content?.some?.(part => part.type === "input_image")).length !== 1) {
      throw new Error("vision compaction retained old tool screenshots");
    }

    const testRawB64 = "iVBORw0KGgoAAA" + "X".repeat(5000) + "ErkJggg==";
    const testFileWithB64 = `const icon = "data:image/png;base64,${testRawB64}";\nconsole.log(1);`;
    const testFolded = foldLargeBase64Text(testFileWithB64);
    if (!testFolded.includes("BASE64_DATA_OMITTED") || testFolded.length > 300) {
      throw new Error("foldLargeBase64Text failed to collapse large base64");
    }
    const testRehydrated = rehydrateBase64(testFolded);
    if (testRehydrated !== testFileWithB64) {
      throw new Error("rehydrateBase64 failed to reconstruct exact original");
    }
    const testPatch = `--- a/file.js\n+++ b/file.js\n@@ -1,2 +1,2 @@\n-${testFolded.split("\n")[0]}\n+const icon = null;\n console.log(1);`;
    const rehydratedPatch = decodeCustomArgs("apply_patch", JSON.stringify({ patch: testPatch }));
    if (!rehydratedPatch.includes(testRawB64)) {
      throw new Error("decodeCustomArgs apply_patch rehydration failed");
    }

    const gitDiffB64 = `diff --git a/embed.py b/embed.py\n--- a/embed.py\n+++ b/embed.py\n@@ -1,1 +1,1 @@\n-"${testRawB64}"\n+"${testRawB64}"\n`;
    const foldedGitDiff = foldLargeBase64Text(gitDiffB64);
    if (!foldedGitDiff.includes("BASE64_BLOB_OMITTED") || foldedGitDiff.length > 500) {
      throw new Error("foldLargeBase64Text failed to collapse git diff base64");
    }

    const prevState = { ...MODEL_CONTEXT_STATE };
    try {
      MODEL_CONTEXT_STATE.nCtx = 32768;
      MODEL_CONTEXT_STATE.charsPerToken = 2.8;
      MODEL_CONTEXT_STATE.sampleCount = 0;
      calibrateTokensFromActual(20000, 10000);
      if (Math.abs(MODEL_CONTEXT_STATE.charsPerToken - 2.0) > 0.01) {
        throw new Error("calibrateTokensFromActual failed");
      }
      const scaledTestUsage = { input_tokens: 16384, output_tokens: 100, total_tokens: 16484 };
      scaleUsageForCodex(scaledTestUsage);
      if (scaledTestUsage.input_tokens < 55000) {
        throw new Error("scaleUsageForCodex failed for smaller nCtx");
      }
      const overflowBody = {
        input: [
          { type: "message", role: "user", content: "start" },
          { type: "function_call_output", call_id: "c1", output: "x".repeat(3000) },
          { type: "function_call_output", call_id: "c2", output: "y".repeat(3000) },
          { type: "message", role: "user", content: "end1" },
          { type: "message", role: "user", content: "end2" }
        ]
      };
      const r1 = emergencyPruneForOverflow(overflowBody, 1, 130000, 120064);
      if (r1.pruned !== 2 || r1.afterLen >= r1.beforeLen) {
        throw new Error("emergencyPruneForOverflow round 1 failed");
      }
      const r1Repeat = emergencyPruneForOverflow(overflowBody, 1, 130000, 120064);
      if (r1Repeat.pruned !== 0 || r1Repeat.afterLen !== r1Repeat.beforeLen) {
        throw new Error("emergencyPruneForOverflow round 1 idempotency failed");
      }
      const r2 = emergencyPruneForOverflow(overflowBody, 2, 130000, 120064);
      if (r2.pruned !== 2 || r2.afterLen >= r2.beforeLen) {
        throw new Error("emergencyPruneForOverflow round 2 failed");
      }

      if (safeSlice("abc📧def", 0, 4) !== "abc" || safeSlice("abc📧def", 0, 5) !== "abc📧") {
        throw new Error("safeSlice surrogate pair preservation failed");
      }
      const surrogateObj = { text: "lone\ud83d\nsurrogate", list: ["valid", "broken\udce7"] };
      sanitizeSurrogates(surrogateObj);
      if (JSON.stringify(surrogateObj).includes("\\ud83d") || JSON.stringify(surrogateObj).includes("\\udce7")) {
        throw new Error("sanitizeSurrogates failed to sanitize lone surrogates");
      }
      {
        const chatTr = new SseTranslator(toolMaps());
        const adapter = new ChatStreamAdapter(chatTr, { transportResponseId: "resp_selftest_chat", prepared: { body: { model: "llm" } } });
        const chatLines = [
          ...adapter.start(),
          ...adapter.process({ object: "chat.completion.chunk", choices: [{ index: 0, delta: { role: "assistant" } }] }),
          ...adapter.process({ object: "chat.completion.chunk", choices: [{ index: 0, delta: { reasoning_content: "thinking " } }] }),
          ...adapter.process({ object: "chat.completion.chunk", choices: [{ index: 0, delta: { reasoning_content: "done" } }] }),
          ...adapter.process({ object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: "Hello" } }] }),
          ...adapter.process({ object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: " world" } }] }),
          ...adapter.process({ object: "chat.completion.chunk", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "call_selftest", function: { name: "exec_command", arguments: '{"cmd":' } } ] } }] }),
          ...adapter.process({ object: "chat.completion.chunk", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '"ls"}' } }] }, finish_reason: "tool_calls" }], usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 } }),
          ...adapter.finalize()
        ];
        const chatJoined = chatLines.join("");
        if (!chatJoined.includes('"type":"response.created"') || !chatJoined.includes('"type":"response.reasoning_text.delta"') ||
            !chatJoined.includes('"type":"response.output_text.delta"') || !chatJoined.includes('"type":"response.function_call_arguments.delta"') ||
            !chatJoined.includes('"type":"response.completed"')) {
          throw new Error("ChatStreamAdapter missing core events: " + chatJoined.slice(0, 400));
        }
        const chatCompleted = JSON.parse(chatLines[chatLines.length - 1].replace(/^data:\s*/, "").replace(/\s*$/, ""));
        if (chatCompleted.type !== "response.completed" || chatCompleted.response.usage.total_tokens !== 8 ||
            chatCompleted.response.output.length !== 3 || chatCompleted.response.output[2].type !== "function_call") {
          throw new Error("ChatStreamAdapter completed event failed: " + chatLines[chatLines.length - 1].slice(0, 400));
        }
        const chatRoundtrip = [];
        for (const l of chatLines) for (const t of chatTr.translate(l)) chatRoundtrip.push(t);
        if (!chatRoundtrip.join("").includes('"type":"response.completed"')) {
          throw new Error("ChatStreamAdapter events failed SseTranslator roundtrip");
        }
        const chatObj = {
          id: "chatcmpl_selftest",
          object: "chat.completion",
          model: "llm",
          choices: [{ message: { role: "assistant", content: "Hi", reasoning_content: "think" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 }
        };
        const respObj = chatCompletionToResponseObject(chatObj, { transportResponseId: "resp_selftest_nonstream" });
        if (respObj.object !== "response" || respObj.status !== "completed" || respObj.output.length !== 2 ||
            respObj.output[0].type !== "reasoning" || respObj.output[1].content[0].text !== "Hi" || respObj.usage.input_tokens !== 2 ||
            respObj.usage.output_tokens !== 1 || respObj.usage.total_tokens !== 3) {
          throw new Error("chatCompletionToResponseObject failed: " + JSON.stringify(respObj).slice(0, 300));
        }
      }
    } finally {
      Object.assign(MODEL_CONTEXT_STATE, prevState);
    }
  } finally {
    memoryStore.close();
    fs.rmSync(memoryTemp, { recursive: true, force: true });
  }

  console.log(`SELFTEST PASS ${VERSION}`);
}

function runMemoryCli() {
  const listIndex = process.argv.indexOf("--memory-list");
  const forgetIndex = process.argv.indexOf("--memory-forget");
  if (listIndex < 0 && forgetIndex < 0) return false;
  const store = getMemoryStore();
  if (!store) throw new Error("episodic memory is disabled");
  if (forgetIndex >= 0) {
    const id = process.argv[forgetIndex + 1];
    if (!id) throw new Error("--memory-forget requires an id");
    console.log(store.forget(id) ? `FORGOT ${id}` : `NOT FOUND ${id}`);
    return true;
  }
  const projectArg = process.argv[listIndex + 1];
  const project = projectArg && !projectArg.startsWith("--") ? memoryProject(projectArg) : "";
  const items = store.all(2000).filter(item => !project || memoryProject(item.project) === project);
  console.log(JSON.stringify(items, null, 2));
  return true;
}

if (process.argv.includes("--selftest")) {
  selftest();
} else if (runMemoryCli()) {
  process.exitCode = 0;
} else {
  process.on("uncaughtException", err => {
    const code = String(err?.code || "");
    const stack = err?.stack || String(err);
    diag(`UNCAUGHT_EXCEPTION code=${code || "none"} error=${stack}`);
    if (/^(?:ECONNRESET|EPIPE|ECONNABORTED|ERR_STREAM_DESTROYED|ERR_STREAM_WRITE_AFTER_END)$/i.test(code)) {
      return;
    }
    setTimeout(() => process.exit(1), 50).unref();
  });
  process.on("unhandledRejection", reason => {
    const detail = reason?.stack || String(reason);
    diag(`UNHANDLED_REJECTION error=${detail}`);
  });
  restoreCheckpointIndex();
  restoreMcpToolCache();
  const server = createServer();
  server.on("error", err => {
    diag(`SERVER_ERROR code=${err.code || "unknown"} error=${err.message}`);
    console.error(`[codex-llama-proxy] cannot listen on http://${HOST}:${PORT}: ${err.message}`);
    process.exitCode = 1;
  });
  server.listen(PORT, HOST, () => {
    log(`${VERSION} listening on http://${HOST}:${PORT}`);
    log(`forwarding to ${UPSTREAM.origin}`);
    log(`health: http://${HOST}:${PORT}/health`);
  });
}
