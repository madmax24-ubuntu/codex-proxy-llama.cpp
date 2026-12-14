"use strict";

const fs = require("node:fs");
const path = require("node:path");

function createSkillCatalog(home) {
  let expires = 0;
  let catalog = "";
  return function getSkillCatalog() {
    if (Date.now() < expires) return catalog;
    const entries = new Map();
    for (const root of [path.join(home, "skills"), path.join(home, ".agents", "skills"), path.join(home, "skills", ".system")]) {
      let directories;
      try {
        directories = fs.readdirSync(root, { withFileTypes: true });
      } catch {
        continue;
      }
      for (const directory of directories.sort((a, b) => a.name.localeCompare(b.name))) {
        if (entries.size >= 24) break;
        if (!(directory.isDirectory() || directory.isSymbolicLink()) ||
            !/^[a-z0-9][a-z0-9_-]*$/i.test(directory.name)) continue;
        const file = path.join(root, directory.name, "SKILL.md");
        try {
          if (fs.statSync(file).size > 128 * 1024) continue;
          const header = fs.readFileSync(file, "utf8").match(/^\uFEFF?---\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/)?.[1];
          const description = header?.match(/^description:[ \t]*(.*)$/m)?.[1]
            ?.trim().replace(/^["']|["']$/g, "");
          if (!description || !/[\p{L}\p{N}]/u.test(description) || entries.has(directory.name)) continue;
          entries.set(directory.name, `${directory.name}: ${description.slice(0, 190)} — ${JSON.stringify(file)}`);
        } catch {}
      }
    }
    catalog = [...entries.values()].join("\n");
    expires = Date.now() + 5000;
    return catalog;
  };
}

function findSkillHint(catalog, task, suggested = "") {
  const mentioned = task.match(/(?:^|\s)\$([a-z0-9][a-z0-9_-]*)(?=\s|[.,;!?]|$)/i)?.[1];
  const name = mentioned || suggested || (
    /\bplaywright\b/i.test(task) && /(?:\b(?:test|spec|fixture)\w*\b|тест|проверк)/iu.test(task)
      ? "playwright-best-practices" : ""
  );
  return name ? catalog.split("\n").find(line => line.toLowerCase().startsWith(`${name.toLowerCase()}:`)) || "" : "";
}

function readSkillHint(hint) {
  const location = hint.lastIndexOf(' — "');
  if (location < 0) return null;
  try {
    const file = JSON.parse(hint.slice(location + 3));
    if (path.basename(file) !== "SKILL.md" || fs.statSync(file).size > 12 * 1024) return null;
    const content = fs.readFileSync(file, "utf8").replace(/^\uFEFF?---\r?\n[\s\S]*?\r?\n---[ \t]*\r?\n/, "").trim();
    return content ? { name: hint.slice(0, hint.indexOf(":")), content } : null;
  } catch {
    return null;
  }
}

module.exports = { createSkillCatalog, findSkillHint, readSkillHint };
