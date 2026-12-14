"use strict";

const registryCache = new Map();
const publicPublishers = new Set([
  "openai/skills",
  "anthropics/skills",
  "vercel-labs/skills",
  "vercel-labs/agent-skills",
  "grafana/skills"
]);

function skillRoute(task) {
  const text = String(task || "");
  if (/(?:не ищи скилл|без интернета|без поиска|do not search|don't browse|no web search)/iu.test(text)) return null;
  const named = text.match(/(?:^|\s)\$([a-z0-9][a-z0-9_-]{1,63})(?=\s|[.,;!?]|$)/i)?.[1];
  if (named) return { query: named.toLowerCase(), keywords: named.toLowerCase().split(/[-_]/).filter(word => word.length > 1), named: true };
  const direct = text.match(/(?:найди скилл|find skill)\s+([a-z][a-z0-9-]{1,40}(?: [a-z][a-z0-9-]{1,30}){0,2})(?=[.!?,;:]?\s*$)/iu)?.[1];
  if (direct) return { query: direct.toLowerCase(), keywords: direct.toLowerCase().split(/[ -]/) };
  const routes = [
    { when: /(?:нейрослоп|ai[- ]?slop|фронтенд-дизайн|redesign.*(?:\bui\b|interface)|(?:доработ|передел|улучш).{0,36}(?:дизайн|интерфейс))/iu, local: "frontend-design", query: "frontend design UI", keywords: ["frontend", "design"] },
    { when: /\bplaywright\b.{0,70}(?:тест|e2e|fixture|browser)|(?:тест|e2e).{0,70}\bplaywright\b/iu, local: "playwright-best-practices", query: "playwright testing", keywords: ["playwright"] },
    { when: /\bpdf\b.{0,70}(?:извлеч|проверь|рендер|extract|render)|(?:извлеч|рендер|extract|render).{0,70}\bpdf\b/iu, local: "pdf", query: "pdf documents", keywords: ["pdf"] },
    { when: /(?:\bsmarttube\b|\badb\b.{0,90}(?:андроид|android|звук|audio)|(?:андроид|android|звук|audio).{0,90}\badb\b)/iu, query: "android adb debugging", keywords: ["adb"] },
    { when: /(?:реверс|reverse.engineer|анти.?тампер|anti.tamper|обфускац|obfuscat).{0,90}(?:защит|аудит|protect|audit)|(?:защит|аудит|protect|audit).{0,90}(?:реверс|reverse.engineer|анти.?тампер|anti.tamper|обфускац|obfuscat)/iu, query: "software release security hardening", keywords: ["hardening", "security"] },
    { when: /(?:\breact\b.{0,70}(?:производительност|рендер|performance|best practices|оптимиз)|(?:производительност|рендер|performance|оптимиз).{0,70}\breact\b)/iu, query: "react best practices", keywords: ["react"], exclude: "react-native" },
    { when: /\b(?:three\.?(?:js)|webgl|wgsl)\b.{0,90}(?:шейдер|shader|материал)|(?:шейдер|shader).{0,90}\b(?:three\.?js|webgl|wgsl)\b/iu, query: "threejs shaders", keywords: ["threejs", "shaders"] },
    { when: /\bgrafana\b.{0,90}(?:dashboard|дашборд)|(?:dashboard|дашборд).{0,90}\bgrafana\b/iu, query: "grafana dashboards", keywords: ["grafana", "dashboard"] },
    { when: /\b(?:kubernetes|k8s|helm)\b.{0,90}(?:deploy|сетев|манифест|разв[её]рт|чарт)|(?:deploy|манифест|разв[её]рт|чарт).{0,90}\b(?:kubernetes|k8s|helm)\b/iu, query: "kubernetes deployment helm", keywords: ["kubernetes", "helm"] }
  ];
  return routes.find(route => route.when.test(text)) || null;
}

function registryCandidates(payload, route) {
  const candidates = Array.isArray(payload?.skills) ? payload.skills : [];
  return candidates.filter(item =>
    typeof item?.source === "string" && /^[a-z0-9][a-z0-9-]*\/[a-z0-9][a-z0-9._-]*$/i.test(item.source) &&
    typeof item.skillId === "string" && /^[a-z0-9][a-z0-9_-]{0,80}$/i.test(item.skillId) &&
    (!route.exclude || !item.skillId.includes(route.exclude)) &&
    (route.named ? item.skillId.toLowerCase() === route.query : route.keywords.some(word =>
      item.skillId.toLowerCase().split(/[-_]/).some(term => term.startsWith(word))))
  ).sort((a, b) => Number(publicPublishers.has(b.source.toLowerCase())) - Number(publicPublishers.has(a.source.toLowerCase())));
}

async function readPublishedSkill(source, slug, signal) {
  const folders = [...new Set([slug, slug.replace(/^vercel-/, "")])];
  const files = folders.flatMap(folder => [`skills/${folder}/SKILL.md`, `skills/.curated/${folder}/SKILL.md`]);
  const results = await Promise.allSettled(files.map(async file => {
    const response = await fetch(`https://raw.githubusercontent.com/${source}/HEAD/${file}`, { signal, redirect: "error" });
    if (!response.ok || Number(response.headers.get("content-length")) > 16 * 1024) return "";
    const text = await response.text();
    const frontmatter = /^---\r?\n[\s\S]*?\r?\n---[ \t]*\r?\n/;
    if (text.length > 16 * 1024 || !frontmatter.test(text)) return null;
    const content = text.replace(frontmatter, "").trim();
    return content ? { content, original: `https://github.com/${source}/blob/HEAD/${file}` } : null;
  }));
  return results.find(result => result.status === "fulfilled" && result.value)?.value;
}

async function discoverSkill(route) {
  const key = route.query;
  const cached = registryCache.get(key);
  if (cached?.expires > Date.now()) return cached.value;
  const signal = AbortSignal.timeout(4500);
  const url = new URL("https://skills.sh/api/search");
  url.searchParams.set("q", key);
  url.searchParams.set("limit", "16");
  const response = await fetch(url, { signal, redirect: "error" });
  if (!response.ok) return null;
  const match = registryCandidates(await response.json(), route)[0];
  const result = match ? { source: match.source, name: match.skillId,
    url: `https://skills.sh/${match.source}/${match.skillId}`, content: "" } : null;
  if (result && publicPublishers.has(result.source.toLowerCase())) {
    Object.assign(result, await readPublishedSkill(result.source, result.name, signal));
  }
  registryCache.set(key, { value: result, expires: Date.now() + (result?.content ? 3_600_000 : 300_000) });
  if (registryCache.size > 64) registryCache.delete(registryCache.keys().next().value);
  return result;
}

module.exports = { skillRoute, registryCandidates, discoverSkill };
