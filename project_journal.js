"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { createHash, randomBytes } = require("node:crypto");

const digest = value => createHash("sha256").update(value).digest("hex");
const MAX_RECORDS = 6;

function projectKey(cwd) {
  const value = String(cwd || "").trim();
  if (!value) return "";
  if (/^(?:[a-z]:[\\/]|\\\\)/i.test(value)) {
    const root = path.win32.parse(value).root;
    const normalized = path.win32.normalize(value).replace(/[\\/]+$/, "");
    return normalized.length > root.replace(/[\\/]+$/, "").length ? digest(normalized.toLowerCase()) : "";
  }
  const normalized = path.posix.normalize(value).replace(/\/+$/, "");
  return value.startsWith("/") && normalized ? digest(normalized) : "";
}

class ProjectJournal {
  constructor(directory) {
    this.directory = directory;
    this.pinned = new Map();
  }

  read(key) {
    if (!/^[a-f0-9]{64}$/.test(key)) return [];
    try {
      const file = path.join(this.directory, `${key}.json`);
      if (fs.statSync(file).size > 192 * 1024) return [];
      const { version, records } = JSON.parse(fs.readFileSync(file, "utf8"));
      return version === 1 && Array.isArray(records) ? records.slice(0, MAX_RECORDS) : [];
    } catch {
      return [];
    }
  }

  write(key, record) {
    if (!/^[a-f0-9]{64}$/.test(key) || !record?.id || !record.task) return false;
    const file = path.join(this.directory, `${key}.json`);
    const temporary = `${file}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
    try {
      const existing = this.read(key);
      const previous = existing.find(item => item.id === record.id);
      const merged = { ...previous, ...record };
      merged.files = [...new Set([...(record.files || []), ...(previous?.files || [])])].slice(0, 14);
      merged.failures = [...new Set([...(record.failures || []), ...(previous?.failures || [])])].slice(0, 6);
      merged.evidence = [...new Set([...(record.evidence || []), ...(previous?.evidence || [])])].slice(0, 8);
      const records = [merged, ...existing.filter(item => item.id !== record.id)].slice(0, MAX_RECORDS);
      fs.mkdirSync(this.directory, { recursive: true, mode: 0o700 });
      fs.writeFileSync(temporary, JSON.stringify({ version: 1, records }), { encoding: "utf8", mode: 0o600 });
      fs.renameSync(temporary, file);
      return true;
    } catch {
      try { fs.unlinkSync(temporary); } catch {}
      return false;
    }
  }

  hint(key, anchor, task, tokens) {
    if (!key || !anchor || !task) return "";
    const pin = digest(`${key}\n${anchor}`);
    if (this.pinned.has(pin)) return this.pinned.get(pin);
    const query = new Set(tokens(task));
    const found = this.read(key).map(record => ({
      record,
      relevance: tokens(`${record.task} ${(record.files || []).join(" ")}`).filter(word => query.has(word)).length
    })).filter(entry => entry.relevance > 0).sort((a, b) => b.relevance - a.relevance).slice(0, 2);
    const block = found.map(({ record }) => [
      `Prior task: ${record.task}`,
      record.work && `Recorded progress: ${record.work}`,
      record.architecture && `Architecture notes: ${record.architecture}`,
      record.decisions && `Prior decisions: ${record.decisions}`,
      record.issues && `Open issues at that time: ${record.issues}`,
      record.next && `Prior next step: ${record.next}`,
      record.files?.length && `Files: ${record.files.slice(0, 4).join(", ")}`,
      record.failures?.length && `Failed attempts: ${record.failures.slice(0, 2).join("; ")}`
    ].filter(Boolean).join("\n")).join("\n\n").slice(0, 2400);
    this.pinned.set(pin, block);
    if (this.pinned.size > 256) this.pinned.delete(this.pinned.keys().next().value);
    return block;
  }
}

module.exports = { ProjectJournal, projectKey };
