"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const { LessonBook, hash } = require("../technical_lessons");

test("verified lessons decay, require independent projects and never leak raw data", t => {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), "lesson-test-"));
  t.after(() => fs.rmSync(temp, { recursive: true, force: true }));
  let now = Date.now();
  const book = new LessonBook(temp, () => {}, () => now);
  const example = project => ({
    project, projectJournalId: hash(project + "test"),
    learning: { run: hash(project), edits: 1, lastCheck: 1, records: [
      { runner: "python", action: "imports", kind: "dependency", solved: true, fixedAt: 1, raw: "SECRET" }
    ] }
  });
  const a = example("/private/app"), b = example("/private/api"), c = example("/else");
  const hint = m => book.hint(m,"ModuleNotFoundError in python");
  book.finish(a,false);
  assert.equal(hint(a),"");
  book.finish(a,true);
  book.finish(a,true);
  assert.equal(book.read().length,1);
  assert.match(hint(a),/import statements/);
  assert.equal(hint(c),"");
  book.finish(b,true);
  assert.match(hint(c),/Module resolution/);
  assert.doesNotMatch(hint(c),/import statements/);
  assert.doesNotMatch(fs.readFileSync(book.file,"utf8"),/private|SECRET/);
  book.reject(b.project,b.projectJournalId);
  assert.equal(hint(b),"");
  assert.equal(hint(c),"");
  now += 45 * 86400000;
  assert.equal(hint({...a,learning:{...a.learning,run:hash("next")}}),"");
  now += 50 * 86400000;
  assert.equal(book.read().length,0);
  fs.writeFileSync(book.file, "invalid");
  assert.equal(hint(c),"");
  book.finish(c,true);
  assert.equal(fs.readFileSync(book.file,"utf8"),"invalid");
});

const { spawn } = require("node:child_process");
const { once } = require("node:events");

const http = require("node:http");
const net = require("node:net");


const { setTimeout: delay } = require("node:timers/promises");

test("proxy learns only from verified repairs, isolates projects and rejects bad fixes", { timeout: 90_000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "qwen-project-continuity-"));
  const socket = net.createServer().listen(0, "127.0.0.1");
  await once(socket, "listening");
  const port = socket.address().port;
  await new Promise(resolve => socket.close(resolve));
  const origin = `http://127.0.0.1:${port}`;
  const outbound = [];
  const upstream = http.createServer(async (req, res) => {
    if (req.url === "/v1/responses") {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      outbound.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
    }
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ status: "completed", output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "Готово." }] }] }));
  }).listen(0, "127.0.0.1");
  await once(upstream, "listening");
  let proc;
  async function stop() {
    if (!proc || proc.exitCode !== null || proc.signalCode) return;
    const exited = once(proc, "exit");
    proc.kill();
    await exited;
  }
  async function start() {
    proc = spawn(process.execPath, [process.env.CODEX_TEST_PROXY_SCRIPT || path.resolve(__dirname, "..", "proxy.js")], {
      windowsHide: true,
      env: {
        ...process.env,
        LLAMA_UPSTREAM: `http://127.0.0.1:${upstream.address().port}`,
        CODEX_PROXY_HOST: "127.0.0.1",
        CODEX_PROXY_PORT: String(port),
        CODEX_COMPACT_MODE: "instant",
        CODEX_PROXY_DIAG: path.join(dir, "test.log"),
        CODEX_CHECKPOINT_DIR: path.join(dir, "checkpoints"),
        CODEX_MEMORY_DIR: path.join(dir, "memory"),
        CODEX_PROJECT_JOURNAL: "1",
        CODEX_MCP_TOOL_CACHE: path.join(dir, "tools.json"),
        CODEX_MEMORY_ENABLED: "1", CODEX_FEEDBACK_LEARNING: "1", CODEX_TECHNICAL_LEARNING: "1", CODEX_HOME: dir
      }
    });
    for (let i = 0; i < 80; i++) {
      if (proc.exitCode !== null) throw new Error(`proxy exited ${proc.exitCode}`);
      try {
        if ((await fetch(origin + "/health", { signal: AbortSignal.timeout(200) })).ok) return;
      } catch {}
      await delay(50);
    }
    throw new Error("proxy failed to start");
  }
  const user = content => ({ type: "message", role: "user", content });
  const environment = cwd => user(`<environment_context>\n<cwd>${cwd}</cwd>\n</environment_context>`);
  const cwd = path.join(dir, "project-a");
  async function request(input, thread = "original-thread") {
    const response = await fetch(origin + "/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "llm", input, metadata: { thread_id: thread }, stream: false }),
      signal: AbortSignal.timeout(3000)
    });
    assert.equal(response.status, 200);
    return (await response.json()).output[0].content[0].text;
  }
  const compact = (...input) => request([...input, user("Create a handoff summary for another LLM")]);
  try {
    await start();
    const technicalFile = path.join(dir,"memory","technical-lessons.json");
    const lessonInput = [environment(cwd), user("Исправь ошибку импорта модуля в Python")];
    const command = (id, cmd, output) => [
      {type:"function_call",name:"exec_command",arguments:JSON.stringify({cmd}),call_id:id},
      {type:"function_call_output",output,call_id:id}
    ];
    const error = command("bad1","python -m pytest","Process exited with code 1\nOutput:\nModuleNotFoundError: SECRET");
    const edit = [
      {type:"custom_tool_call",name:"apply_patch",call_id:"edit1",input:"*** Begin Patch\n*** Update File: app.py\n@@\n-import SECRET\n+from . import core\n*** End Patch"},
      {type:"custom_tool_call_output",call_id:"edit1",output:"Success. Updated the following files:\nM app.py"}
    ];
    const pass = command("good1","python -m pytest","Process exited with code 0\nOutput:\n3 passed");
    await request([...lessonInput,...error,...pass],"no-edit");
    await request([...lessonInput,...error,...edit,...command("other","npm test","Exit code: 0\n2 passed")],"wrong-command");
    await request([...lessonInput,...error,{...edit[0],input:edit[0].input.replace("app.py","test_app.py")},edit[1],...pass],"test-edited");
    const votes = () => fs.existsSync(technicalFile) ? JSON.parse(fs.readFileSync(technicalFile,"utf8")).events : [];
    assert.equal(votes().filter(x=>x.vote===1).length,0);
    await request([...lessonInput,...error,...edit,...pass],"corrected");
    assert.equal(votes().filter(x=>x.vote===1).length,1);
    assert.doesNotMatch(fs.readFileSync(technicalFile,"utf8"),/SECRET|app\.py/);
    await stop();
    await start();
    const another = user("Почини ModuleNotFoundError в Python");
    await request([environment(cwd),another],"retry");
    assert.match(JSON.stringify(outbound.at(-1)),/Prior technical evidence/);
    await request([environment(path.join(dir,"unrelated")),another],"other-project");
    assert.doesNotMatch(JSON.stringify(outbound.at(-1)),/Prior technical evidence/);
    await request([...lessonInput,...error],"new-thread");
    assert.match(JSON.stringify(outbound.at(-1)),/Prior technical evidence/);
    await request([...lessonInput,...error,...edit,...pass,{role:"assistant",type:"message",content:"Готово."},user("Ничего не изменилось.")],"corrected");
    assert.equal(votes().filter(x=>x.vote===1).length,0);
    const patchBad = [{...edit[0],call_id:"h1",input:edit[0].input.replace("SECRET","WRONG")},{...edit[1],call_id:"h1",output:"apply_patch verification failed: Failed to find expected lines"}];
    const compacted = await request([...lessonInput,...patchBad,user("Create a handoff summary for another LLM")],"compact");
    let again = compacted;
    for (let i=0;i<5;i++) {
      again = await request([environment(cwd),user(again),user("Продолжай."),user("Create a handoff summary for another LLM")],"compact");
      assert.match(again,/failed-edit/);
    }
    await stop();
    await start();
    await request([environment(cwd),user(again),...edit,...pass],"compact");
    assert.ok(votes().some(x=>x.kind==="patch" && x.vote===1));
    const schemaBad = [{...error[0],name:"mcp__test__fetch",arguments:'{"field":123}'},{...error[1],output:'MCP error: invalid arguments'}];
    const schemaGood = [{...schemaBad[0],call_id:"ok2",arguments:'{"field":"ok"}'},{...error[1],call_id:"ok2",output:'{"ok":true,"count":3}'}];
    await request([environment(cwd),user("Проверь данные"),...schemaBad,...schemaGood],"schema");
    assert.ok(votes().some(x=>x.kind==="schema" && x.vote===1));
    await request([environment(cwd),user("Проверь данные"),...schemaBad,{...schemaGood[0],arguments:schemaBad[0].arguments},schemaGood[1]],"same");
    assert.equal(votes().filter(x=>x.kind==="schema").length,1);
    await request([...lessonInput,...error,...edit,{...error[0],call_id:"bad2"},{...error[1],call_id:"bad2"}],"failed-again");
    assert.ok(votes().some(x=>x.kind==="dependency" && x.vote===-1 && x.action==="unresolved"));
    const pending = command("async", "python -m pytest", "Process running with session ID 4287");
    const poll = [
      { type: "function_call", name: "write_stdin", arguments: '{"session_id":4287,"chars":""}', call_id: "poll" },
      { type: "function_call_output", call_id: "poll", output: "Process exited with code 0\nOutput:\n3 passed" }
    ];
    await request([...lessonInput,...error,...edit,...pending],"pending");
    assert.equal(votes().filter(x=>x.kind==="dependency" && x.vote===1).length,0);
    await request([...lessonInput,...error,...edit,...pending,...poll],"pending");
    assert.equal(votes().filter(x=>x.kind==="dependency" && x.vote===1).length,1);
    await request([...lessonInput,...error,...pending,...edit,...poll],"stale-result");
    assert.equal(votes().filter(x=>x.kind==="dependency" && x.vote===1).length,1);

  } finally {
    await stop();
    await new Promise(resolve => upstream.close(resolve));
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
