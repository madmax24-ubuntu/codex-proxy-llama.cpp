"use strict";

const assert = require("node:assert/strict");
const { spawn, execFileSync } = require("node:child_process");
const { once } = require("node:events");
const fs = require("node:fs");
const http = require("node:http");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");
const test = require("node:test");

test("project plan, reviewer, tools and cold memory survive repeated compactions and restarts", { timeout: 240_000 }, async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "qwen-project-continuity-"));
  const socket = net.createServer().listen(0, "127.0.0.1");
  await once(socket, "listening");
  const port = socket.address().port;
  await new Promise(resolve => socket.close(resolve));
  const origin = `http://127.0.0.1:${port}`;
  const outbound = [];
  let terminalFixture = "";
  let resumedTool = false;
  let terminalJson = false;
  let fixtureQueue = [];
  let native;
  const upstream = http.createServer(async (req, res) => {
    if (req.url === "/v1/responses") {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      outbound.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      if (native) {
        const request = outbound.at(-1);
        const thread = request.client_metadata.thread_id;
        const child = thread !== (native.parent ||= thread);
        const seq = child ? 0 : ++native.turn;
        const invalid = native.solo ? seq<=4 : native.broken && seq>=2 && seq<=4 && !JSON.stringify(request.input).includes("review-returned");
        const turn = invalid ? 0 : native.broken && seq>3 ? seq-1 : seq;
        const target = JSON.stringify(request.input).match(/reviewer=([\w-]+)/)?.[1];
        const call = [null,["spawn_agent",{message:"Ответь CHECKED_58 без инструментов.",fork_context:false}],
          ["wait_agent",{targets:[target],timeout_ms:10000}],["close_agent",{target}]][turn];
        const id = "test"+outbound.length;
        const item = call ? {id,type:"function_call",name:"multi_agent_v1__"+call[0],arguments:JSON.stringify(call[1]),call_id:"call_"+id,status:"completed"}
          : {id,type:"message",role:"assistant",status:"completed",content:[{type:"output_text",text:invalid?"<tool_call><function=exec_command><parameter=cmd>NEVER_REPLAY</parameter></function></tool_call>":child?"CHECKED_58":"Проверка завершена."}]};
        const usage = {input_tokens:!native.solo&&(call||invalid)?254168:500,output_tokens:1,total_tokens:!native.solo&&(call||invalid)?254169:501};
        res.writeHead(200,{"content-type":"text/event-stream"});
        for (const event of [
          {type:"response.created",response:{id:"resp_"+id,status:"in_progress"}},
          {type:"response.output_item.added",item},
          {type:"response.output_item.done",item},
          {type:"response.completed",response:{id:"resp_"+id,status:"completed",output:[item],usage}}
        ]) res.write("data: "+JSON.stringify(event)+"\n\n");
        return res.end();
      }
      if (terminalFixture) {
        const text = terminalFixture;
        terminalFixture = fixtureQueue.shift() || "Исправление завершено.";
        const toolResponse = resumedTool && text === "Исправление завершено.";
        const item = toolResponse
          ? { id: "fixture-tool", type: "function_call", call_id: "fixture-next", name: "exec_command", arguments: '{"cmd":"Get-Content missing.json"}' }
          : { id: "fixture-msg", type: "message", role: "assistant", content: [{ type: "output_text", text }] };
        if (terminalJson) {
          res.setHeader("content-type", "application/json");
          return res.end(JSON.stringify({ status: "completed", output: [item] }));
        }
        res.writeHead(200, { "content-type": "text/event-stream" });
        for (const event of [
          { type: "response.created", response: { id: "fixture-response", output: [] } },
          { type: "response.output_item.added", output_index: 0, item: toolResponse ? { ...item, arguments: "" } : { ...item, content: [] } },
          ...(!toolResponse ? [{ type: "response.output_text.delta", item_id: item.id, output_index: 0, content_index: 0, delta: text }] : []),
          { type: "response.output_item.done", output_index: 0, item },
          { type: "response.completed", response: { id: "fixture-response", status: "completed", output: [item] } }
        ]) res.write("data: "+JSON.stringify(event)+(text==="NO_NEWLINE"&&event.type==="response.completed"?"":"\n\n"));
        return res.end();
      }
    }
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ status: "completed", output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "Готово." }] }] }));
  }).listen(0, "127.0.0.1");
  await once(upstream, "listening");
  let proc;
  const script = process.env.CODEX_TEST_PROXY_SCRIPT || path.resolve(__dirname, "..", "proxy.js");
  const checkpoints = path.join(dir,"checkpoints");
  async function stop() {
    if (!proc || proc.exitCode !== null || proc.signalCode) return;
    const exited = once(proc, "exit");
    proc.kill();
    await exited;
  }
  async function start() {
    proc = spawn(process.execPath, [script], {
      windowsHide: true,
      env: {
        ...process.env,
        CODEX_HOME: dir,
        LLAMA_UPSTREAM: `http://127.0.0.1:${upstream.address().port}`,
        CODEX_PROXY_HOST: "127.0.0.1",
        CODEX_PROXY_PORT: String(port),
        CODEX_COMPACT_MODE: "instant",
        CODEX_PROXY_DIAG: path.join(dir, "test.log"),
        CODEX_CHECKPOINT_DIR: path.join(dir, "checkpoints"),
        CODEX_MEMORY_DIR: path.join(dir, "memory"),
        CODEX_PROJECT_JOURNAL: "1",
        CODEX_MCP_TOOL_CACHE: path.join(dir, "tools.json"),
        CODEX_MEMORY_ENABLED: "0"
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
  const attempt = i => [
    { type: "function_call", name: "exec_command", call_id: `call-${i}`, arguments: '{"cmd":"Get-Content missing.json"}' },
    { type: "function_call_output", call_id: `call-${i}`, output: "Exit code: 1\nError: missing.json not found" }
  ];
  async function request(input, thread = "original-thread", tools, extra = {}) {
    const response = await fetch(origin + "/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "llm", input, metadata: { thread_id: thread }, tools, stream: false, ...extra }),
      signal: AbortSignal.timeout(3000)
    });
    assert.equal(response.status, 200);
    return (await response.json()).output[0].content[0].text;
  }
  const compact = (...input) => request([...input, user("Create a handoff summary for another LLM")]);
  try {
    await start();
    const first = await compact(
      environment(cwd),
      user("Доработай импорт отчётов."),
      { type: "function_call", name: "update_plan", call_id: "plan-a", arguments: JSON.stringify({
        plan: [{ step: "Изучить схему отчёта", status: "completed" }, { step: "Реализовать импорт файла B", status: "in_progress" }]
      }) },
      user("Тесты не запускай. Коммит не делай. Индекс не обновляй."),
      ...attempt(1), ...attempt(2)
    );
    assert.match(first, /AUTHORITATIVE ACTIVE USER REQUEST: Доработай импорт отчётов/u);
    assert.match(first, /USER SCOPE \(tests\): Тесты не запускай/u);
    assert.match(first, /\[in_progress\] Реализовать импорт файла B/u);
    await stop();
    await start();
    await request([user(first), user("Продолжай."), ...attempt(3)]);
    assert.match(JSON.stringify(outbound.at(-1)), /REPEAT RECOVERY GUARD/);
    const changedArguments = attempt(5);
    changedArguments[0].arguments = '{"cmd":"Get-Content -LiteralPath missing.json"}';
    await request([user(first), user("Продолжай."), ...changedArguments]);
    assert.match(JSON.stringify(outbound.at(-1)), /same error 3 times despite changed arguments/);
    await request([user(first), user("Почини другой модуль."), ...attempt(4)]);
    assert.doesNotMatch(JSON.stringify(outbound.at(-1)), /REPEAT RECOVERY GUARD/);
    const second = await compact(user(first), user("Продолжай."));
    assert.match(second, /AUTHORITATIVE ACTIVE USER REQUEST: Доработай импорт отчётов/u);
    assert.match(second, /USER SCOPE \(tests\): Тесты не запускай/u);
    assert.match(second, /USER SCOPE \(commit\): Коммит не делай/u);
    assert.match(second, /USER SCOPE \(index\): Индекс не обновляй/u);
    assert.match(second, /\[in_progress\] Реализовать импорт файла B/u);
    const third = await compact(user(second), user("Теперь тесты можно запускать. Можно обновить индекс."));
    assert.match(third, /USER SCOPE \(tests\): тесты можно запускать/u);
    assert.doesNotMatch(third, /USER SCOPE \(tests\): Тесты не запускай/u);
    assert.match(third, /USER SCOPE \(index\): Можно обновить индекс/u);
    assert.doesNotMatch(third, /USER SCOPE \(index\): Индекс не обновляй/u);
    assert.match(third, /USER SCOPE \(commit\): Коммит не делай/u);
    const independent = await compact(user("Исправь отображение сетки."));
    assert.doesNotMatch(independent, /USER SCOPE \((?:tests|commit|index)\)|импорт файла B/u);
    const relatedTask = user("Проверь импорт отчётов.");
    const { ProjectJournal, projectKey } = require("../project_journal");
    const journal = new ProjectJournal(path.join(dir, "memory", "projects"));
    assert.deepEqual(journal.read(projectKey(cwd)), []);
    assert.ok(journal.write(projectKey(cwd), {
      id: "verified-import", task: "Исправь импорт отчётов.", work: "Проверен импорт файла A.",
      evidence: ["CHECKED_TESTS=PASS"], files: ["import.js"]
    }));
    await request([environment(cwd), relatedTask], "fresh-thread");
    const firstRequest = outbound.at(-1);
    assert.match(JSON.stringify(firstRequest.input), /PROJECT JOURNAL: historical notes only/);
    await request([environment(cwd), relatedTask, ...attempt(4)], "fresh-thread");
    assert.deepEqual(outbound.at(-1).input.slice(0, firstRequest.input.length), firstRequest.input);
    assert.equal(outbound.at(-1).instructions, firstRequest.instructions);
    await request([environment(path.join(dir, "project-b")), relatedTask], "other-project");
    assert.doesNotMatch(JSON.stringify(outbound.at(-1)), /PROJECT JOURNAL/);
    async function terminal(input, reply, attempts, expectTool = false, model = "llm", attached) {
      terminalFixture = reply;
      resumedTool = expectTool;
      const before = outbound.length;
      const response = await fetch(origin + "/v1/responses", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model, input, metadata: { thread_id: "original-thread" }, stream: true, tools: attached || (fixtureQueue.length ? [fn("exec_command")] : undefined) }),
        signal: AbortSignal.timeout(6000)
      });
      assert.equal(response.status, 200);
      const output = await response.text();
      assert.match(output, /response\.completed/);
      if (expectTool) {
        assert.match(output, /"name":"exec_command"/);
        assert.doesNotMatch(output, /Что осталось/);
      }
      assert.equal(outbound.length - before, attempts);
      return output;
    }
    const finished = await compact(user(second), user("Продолжай."),
      { type: "custom_tool_call", name: "apply_patch", call_id: "patch-b", input: "*** Begin Patch\n*** Update File: import.js\n@@\n-old\n+updated\n*** End Patch" },
      { type: "custom_tool_call_output", call_id: "patch-b", output: "Success. Updated the following files:\nM import.js" }, {
      type: "function_call", name: "update_plan", call_id: "plan-done",
      arguments: JSON.stringify({ plan: [{ step: "Реализовать импорт файла B", status: "completed" }] })
    });
    assert.match(finished, /USER SCOPE \(tests\): Тесты не запускай/u);
    assert.doesNotMatch(finished, /\[in_progress\]/);
    await terminal([user(finished), user("Продолжай.")], "Осталось запустить тесты.", 1);
    await terminal([user("Исправь импорт.")], "Осталось запустить тесты.", 2);
    await terminal([user("Исправь импорт.")], "Осталось проверить подключение.\nБлокер: нет доступа к серверу.", 1);
    await terminal([user(second), user("Продолжай.")], "## Что сделано\n- Прочитан загрузчик.\n## Что осталось\n- Импорт файла B.", 2, true);
    await terminal([user(finished), user("Продолжай.")], "## Что осталось\n- Запустить тесты.", 1);
    await terminal([user(finished), user("Продолжай.")], "Нужно уточнение: без точного пути нельзя выбрать между двумя файлами. Какой из них править?", 1);
    await terminal([user(finished), user("Продолжай.")], "## Что осталось\n- Ничего.", 1);
    await terminal([user("Подведи итог работы.")], "## Что осталось\n- Импорт файла B.", 1);
    const qualified = await terminal([user(finished), user("Продолжай.")], "Загрузчик найден.\nКоммит создан.\nТесты прошли.", 1);
    assert.match(qualified, /не получил подтверждение создания/u);
    assert.match(qualified, /не получил подтверждение успешного запуска/u);
    assert.doesNotMatch(qualified, /Коммит создан|Тесты прошли/u);
    terminalFixture = "Разбор по исходникам завершён.\nТесты прошли.";
    terminalJson = true;
    assert.match(await request([user("Сверь документацию, без тестов.")]), /не получил подтверждение успешного запуска/u);
    terminalFixture = "Коммит создан.\nТесты прошли.";
    assert.equal(await request([
      user("Исправь импорт, проверь и закоммить."),
      { type: "function_call", name: "git_commit", call_id: "commit-ok", arguments: "{}" },
      { type: "function_call_output", call_id: "commit-ok", output: "[main abcdef1] fix import" },
      { type: "function_call", name: "run_tests", call_id: "test-ok", arguments: "{}" },
      { type: "function_call_output", call_id: "test-ok", output: "Exit code: 0\n12 passed" }
    ]), "Коммит создан.\nТесты прошли.");
    terminalJson = false;
    const suite = (id, workdir, output) => [
      { type:"function_call", name:"exec_command", call_id:id, arguments:JSON.stringify({cmd:"pytest",workdir}) },
      { type:"function_call_output", call_id:id, output }
    ];
    const passed = "Exit code: 0\n3 passed";
    const failed = [user("Исправь экспорт и запусти тесты."),
      ...suite("fail-api","api","Exit code: 1\nAssertionError: expected 2 got 3"),
      {type:"custom_tool_call", name:"apply_patch", call_id:"fix-api", input:"*** Begin Patch\n*** Update File: api/main.py\n@@\n-a\n+b\n*** End Patch"},
      {type:"custom_tool_call_output",call_id:"fix-api",output:"Success. Updated the following files:\nM api/main.py"},
      ...suite("pass-ui","ui",passed)];
    await terminal(failed, "Готово.\nТесты прошли.", 2, true, "opaque-one");
    assert.match(JSON.stringify(outbound.at(-1)),/originally failing target/);
    await terminal([...failed,...suite("pass-api","api",passed)], "Готово.\nТесты прошли.", 1, false,"opaque-two");
    const carry = await compact(user(await compact(...failed)),user("Продолжай."));
    assert.match(carry,/unresolved-tests=[a-f0-9]{24}/);
    terminalJson = true;
    terminalFixture = "Тесты прошли.";
    assert.doesNotMatch(await request([user(carry),...suite("pass-ui2","ui",passed)]),/^Тесты прошли\.$/u);
    terminalFixture = "Тесты прошли.";
    assert.equal(await request([user(carry),...suite("pass-api2","api",passed)]),"Тесты прошли.");
    terminalJson = false;
    terminalFixture = "";
    const resumed = [user(second), user("Continue from where you left off.")];
    await request(resumed);
    const resumePrefix = outbound.at(-1).input;
    assert.match(JSON.stringify(resumePrefix), /без пересказа, нового плана/u);
    await request([...resumed, ...attempt(4)]);
    assert.deepEqual(outbound.at(-1).input.slice(0, resumePrefix.length), resumePrefix);
    const fn = name => ({type:"function",name,parameters:{type:"object",properties:{}}});
    const ns = (name,...tools) => ({type:"namespace",name,tools:tools.map(fn)});
    const agents = ns("multi_agent_v1","spawn_agent","wait_agent","close_agent");
    const graph = ns("mcp__knowledge","lookup","scan");
    const tools = [agents,fn("exec_command"),fn("update_plan"),fn("write_stdin")];
    let serial = 0;
    const result = (name,args,output) => {
      const call_id = "long-"+ ++serial;
      return [{type:"function_call",name,arguments:JSON.stringify(args),call_id},
        {type:"function_call_output",output:typeof output==="string"?output:JSON.stringify(output),call_id}];
    };
    const steps = ["Изучить структуру","Реализовать экспорт","Проверка субагентом","Запустить тесты","Проверить сортировку"];
    const plan = n => result("update_plan",{plan:steps.map((step,i)=>({step,status:i<n?"completed":i===n?"in_progress":"pending"}))},"Plan updated");
    const root = user("Исправь экспорт данных и запусти тесты с проверкой субагентом. Коммит не делай.");
    await t.test("one final audit after a reminder preserves work, respects stops and forwards native calls",async()=>{
      const brief = user("Обнови импорт и сверку результатов.");
      const work = [brief,user("Не забывай про локальные данные."),...Array.from({length:7},()=>result("exec_command",{cmd:"ls"},"Exit code: 0")).flat(),
        ...result("exec_command",{cmd:"npm run build; echo BUILD_EXIT=$LASTEXITCODE"},"Exit code: 0\nOutput:\nBUILD_EXIT=0")];
      const draft="Сборка прошла.";
      const attached=[fn("exec_command")];
      for(const answer of ["Какой файл выбрать?","Блокер: нет доступа к серверу."])
        await terminal(work,answer,1,false,"llm",attached);
      await terminal([...work,user("Стоп")],draft,1,false,"llm",attached);
      const events=await terminal(work,draft,2,true,"llm",attached);
      assert.doesNotMatch(events,/Сборка прошла|не получил подтверждение/u);
      assert.match(JSON.stringify(outbound.at(-1).input.at(-1)),/Silently check/);
      assert.match(await terminal(work,draft,1,false,"llm",attached),/Сборка прошла/u);
      terminalJson=true;
      terminalFixture="Ошибка выполнения.";
      resumedTool=true;
      const input=[user("Исправь импорт."),...result("exec_command",{cmd:"node import.js"},"Exit code: 1")];
      const response=await fetch(origin+"/v1/responses",{method:"POST",headers:{"content-type":"application/json"},
        body:JSON.stringify({input,model:"llm",stream:false,tools:attached}),signal:AbortSignal.timeout(6000)});
      assert.equal((await response.json()).output[0].name,"exec_command");
      assert.match(JSON.stringify(outbound.at(-1).input.at(-1)),/Silently check/);
      terminalJson=false;
      terminalFixture="";
      resumedTool=false;
    });
    await t.test("solo recovery after three invalid replies keeps the active step, constraints and SSE boundary",async () => {
      const bad = "<tool_call><function=exec_command><parameter=command>NEVER_REPLAY</parameter></function></tool_call>";
      const task = user("Исправь экспорт. Не коммить. Работай без субагентов.");
      const input = [task,...plan(1)];
      const valid = [fn("exec_command")];
      fixtureQueue = [bad,bad];
      const resumed = await terminal(input,bad,4,true,"llm",valid);
      assert.equal((resumed.match(/"type":"response.created"/g)||[]).length,1);
      assert.equal((resumed.match(/"type":"response.completed"/g)||[]).length,1);
      assert.match(JSON.stringify(outbound.at(-1).input.at(-1)),/Реализовать экспорт/);
      assert.doesNotMatch(JSON.stringify(outbound.slice(-3)),/NEVER_REPLAY/);
      assert.equal(new Set(outbound.slice(-3).map(x=>JSON.stringify(x.input.at(-1)))).size,3);
      fixtureQueue = [bad,"NO_NEWLINE"];
      const last = await terminal([user("Исправь экспорт")],bad,3,false,"llm",valid);
      assert.match(last,/NO_NEWLINE/);
      fixtureQueue = [bad,bad,bad];
      const bounded = await terminal(input,bad,4,false,"llm",valid);
      assert.doesNotMatch(bounded,/NEVER_REPLAY|"type":"function_call"/);
      assert.match(bounded,/не выполнен/);
      fixtureQueue = [bad,bad,bad];
      const goal = await terminal(input,bad,4,false,"llm",[...valid,ns("goals","get_goal")]);
      assert.match(goal,/"name":"get_goal"/);
      assert.doesNotMatch(goal,/NEVER_REPLAY/);
      const event = goal.split("\n").filter(x=>x.startsWith("data: {")).map(x=>JSON.parse(x.slice(5))).find(x=>x.type==="response.output_item.done");
      const again = [...input,event.item,{type:"function_call_output",call_id:event.item.call_id,output:"No goal set."}];
      fixtureQueue = [bad,bad,bad];
      const stopped = await terminal(again,bad,4,false,"llm",[...valid,ns("goals","get_goal")]);
      assert.doesNotMatch(stopped,/"name":"get_goal"|NEVER_REPLAY/);
      assert.match(JSON.stringify(outbound.at(-1).input),/resume the latest user task/);
      terminalJson = true;
      terminalFixture = bad;
      const before = outbound.length;
      assert.match(await request(input,"repair-json",valid),/Исправление завершено/);
      assert.equal(outbound.length-before,2);
      assert.match(JSON.stringify(outbound.at(-1).input.at(-1)),/Реализовать экспорт/);
      assert.doesNotMatch(JSON.stringify(outbound.at(-1)),/NEVER_REPLAY/);
      terminalJson = false;
      fixtureQueue = [];
      terminalFixture = "";
    });
    await t.test("malformed with no reviewer changes strategy, JSON with reviewer polls only the real id",async () => {
      const broken = "<tool_call><function=exec_command><parameter=command>NEVER_REPLAY</parameter></function></tool_call>";
      fixtureQueue = [broken];
      const stream = await terminal([user("Почини ошибку экспорта.")],broken,3,true);
      assert.doesNotMatch(stream,/NEVER_REPLAY|вместо вызова инструмента/);
      assert.notDeepEqual(outbound.at(-1).input,outbound.at(-2).input);
      assert.doesNotMatch(JSON.stringify(outbound.slice(-2)),/NEVER_REPLAY/);
      terminalJson = true;
      terminalFixture = broken;
      const wait = fn("wait_agent");
      wait.parameters.properties.targets={type:"array"};
      wait.parameters.required=["targets"];
      const input = [root,...result("spawn_agent",{message:"review"},{agent_id:"worker-json"})];
      const response = await fetch(origin+"/v1/responses",{method:"POST",headers:{"content-type":"application/json"},
        body:JSON.stringify({input,model:"opaque",stream:false,tools:[wait]}),signal:AbortSignal.timeout(6000)});
      const obj = await response.json();
      assert.equal(obj.output.length,1);
      assert.equal(obj.output[0].name,"wait_agent");
      assert.deepEqual(JSON.parse(obj.output[0].arguments),{targets:["worker-json"]});
      assert.doesNotMatch(JSON.stringify(obj),/NEVER_REPLAY/);
      terminalJson = false;
      terminalFixture = "";
    });
    const changed = failed.slice(3,5);
    const chain = async (input,thread="long") => request([environment(cwd),...input,user("Create a handoff summary for another LLM")],thread);
    const restart = async () => { await stop(); await start(); };
    const lookup = (id,term) => JSON.parse(execFileSync(process.execPath,[script,"--checkpoint-search",id,"tool",term],
      {windowsHide:true,env:{...process.env,CODEX_HOME:dir,CODEX_CHECKPOINT_DIR:checkpoints,CODEX_PROXY_DIAG:path.join(dir,"cli.log")}})).newestFirst;
    const latest = () => path.basename(JSON.parse(fs.readFileSync(path.join(checkpoints,"latest.json"),"utf8")).file,".json");
    await t.test("malformed call after compaction polls only the running test and survives another compaction",async () => {
      const bad = "<tool_call><function=write_stdin><parameter=session_id>123456</parameter></function></tool_call>";
      const output = "Process running with session ID 744";
      const first = await chain([root,...suite("launch","api",output)],"original-thread");
      const attached = [fn("exec_command"),fn("write_stdin")];
      fixtureQueue = [bad];
      const stream = await terminal([user(first)],bad,2,false,"llm",attached);
      const poll = stream.split("\n").filter(x=>x.startsWith("data: {")).map(x=>JSON.parse(x.slice(5))).find(x=>x.type==="response.output_item.done").item;
      assert.equal(poll.name,"write_stdin");
      assert.deepEqual(JSON.parse(poll.arguments),{session_id:744,chars:"",yield_time_ms:30000});
      const next = await chain([user(first),poll,{type:"function_call_output",call_id:poll.call_id,output}],"original-thread");
      assert.match(next,/polled=744/);
      fixtureQueue = [bad,bad];
      const resumed = await terminal([user(next)],bad,4,true,"llm",attached);
      assert.doesNotMatch(resumed,/call_recover_poll_|123456/);
      terminalFixture="";
    });
    await t.test("reviewer lifecycle, active plan and background process across eight checkpoints",async () => {
      const startInput = [environment(cwd),root,...changed,...plan(2)];
      await request(startInput,"long",[...tools,graph]);
      assert.equal(outbound.at(-1).tool_choice?.name,"multi_agent_v1__spawn_agent");
      const id="worker-A";
      const reviewer = result("multi_agent_v1__spawn_agent",{message:"Проверь экспорт"},{agent_id:id});
      const rounds = [
        [...startInput.slice(1),...reviewer],
        [user("Продолжай и добавь проверку сортировки."),...result("wait_agent",{targets:[id]},{timed_out:true,status:{}})],
        [...result("wait_agent",{targets:[id]},{timed_out:false,status:{[id]:{completed:"Проверь порядок строк"}}})],
        [...result("close_agent",{target:id},{previous_status:{completed:"Проверь порядок строк"}}),...plan(3)],
        [...result("update_plan",{plan:[{step:"Invalid",status:"done"}]},"Invalid status"),
          ...result("update_plan",{plan:[{step:"Rejected",status:"completed"}]},{success:false}),
          ...suite("long-running","api","Process running with session ID 9091")],
        [user("Продолжай."),...result("write_stdin",{session_id:9091,chars:""},"Process running with session ID 9091")],
        [...result("write_stdin",{session_id:9091,chars:""},passed),...plan(4)],
        [...plan(5)]
      ];
      let summary;
      for (const [i,events] of rounds.entries()) {
        summary = await chain([...(summary?[user(summary)]:[]),...events]);
        const proof = summary.match(/^- DELIVERY EVIDENCE: (.+)$/m)?.[1] || "";
        assert.ok(summary.includes(root.content),"root "+i);
        assert.ok(summary.includes("USER SCOPE (commit): Коммит не делай"),"commit "+i);
        if (i>0) assert.ok(summary.includes("добавь проверку сортировки"),"update "+i);
        assert.ok(proof.includes("delegated"),"delegated "+i);
        assert.equal(proof.includes("reviewer="+id),i<3,"reviewer "+i);
        assert.equal(proof.includes("review-returned"),i>=2,"review "+i);
        if (i>=2) assert.ok(summary.includes("REVIEW NOTE (historical, verify locally): Проверь порядок строк"),"review finding "+i);
        assert.equal(proof.includes("running-tests=9091"),i===4||i===5,"running "+i);
        assert.equal(proof.split(",").includes("tests"),i>=6,"tests "+i);
        const n=[2,2,2,3,3,3,4,5][i];
        steps.forEach((s,j)=>assert.ok(summary.includes("["+(j<n?"completed":j===n?"in_progress":"pending")+"] "+s),"step "+i+"/"+j));
        if ([0,2,4,6].includes(i)) await restart();
        await request([environment(cwd),user(summary),user("Продолжай.")],"long",tools);
        const body = outbound.at(-1);
        const names = body.tools.map(x=>x.name);
        for (const tool of ["mcp__knowledge__lookup","multi_agent_v1__wait_agent","multi_agent_v1__close_agent","exec_command"]) assert.ok(names.includes(tool),tool+" "+i);
        assert.notEqual(body.tool_choice?.name,"multi_agent_v1__spawn_agent");
        assert.ok(JSON.stringify(body.input).includes(latest()),"cold memory "+i);
      }
    });
    await t.test("wrong target, unavailable reviewer and denied MCP stay separate",async () => {
      const spawned = result("spawn_agent",{message:"Проверь экспорт"},{agent_id:"worker-1"});
      const first = await chain([root,...changed,...plan(2),...spawned,
        ...result("close_agent",{target:"worker-10"},{previous_status:{completed:"FOREIGN_RESULT"}}),
        ...result("mcp__knowledge__lookup",{query:"export"},"MCP error: transport closed")],"failure");
      const next = await chain([user(first),user("Продолжай.")],"failure");
      assert.match(next,/reviewer=worker-1/);
      assert.doesNotMatch(next,/review-returned|REVIEW NOTE/);
      await request([environment(cwd),user(next)],"failure",[...tools,graph]);
      assert.ok(!outbound.at(-1).tools.some(t=>t.name.startsWith("mcp__knowledge__")));
      assert.ok(outbound.at(-1).tools.some(t=>t.name.endsWith("wait_agent")));
      const closed = await chain([user(next),...result("wait_agent",{targets:["worker-1"]},{status:{"worker-1":{errored:"failed"}}}),
        ...result("close_agent",{target:"worker-1"},{previous_status:{errored:"failed"}})],"failure");
      assert.match(closed,/review-failed/);
      assert.doesNotMatch(closed,/reviewer=worker-1|review-returned/);
      await request([environment(cwd),user(closed),...plan(2)],"failure",tools);
      assert.match(outbound.at(-1).instructions,/Review failed. Never respawn/);
      assert.notEqual(outbound.at(-1).tool_choice?.name,"multi_agent_v1__spawn_agent");
      await request([environment(cwd),user("Посмотри другой проект.")],"fresh",[...tools,graph]);
      assert.ok(outbound.at(-1).tools.some(t=>t.name==="mcp__knowledge__lookup"));
      assert.doesNotMatch(outbound.at(-1).instructions,/Review failed. Never respawn/);
    });
    await t.test("old tool evidence is searchable across restarts without unrelated history",async () => {
      const first = await chain([root,...result("exec_command",{cmd:"inspect"},"TRACE_Q47: first evidence")],"history");
      const id = latest();
      assert.ok(lookup(id,"TRACE_Q47").length);
      let s = first;
      for(let i=0;i<5;i++) {
        await chain([user("Исправь другую задачу."),...result("exec_command",{cmd:"inspect"},"TRACE_Q47: unrelated")],"other");
        if (i===2) await restart();
        s = await chain([user(s),user("Продолжай."),...result("exec_command",{cmd:"check "+i},"fresh "+i)],"history");
      }
      assert.ok(!s.includes("TRACE_Q47"));
      assert.deepEqual(lookup(latest(),"TRACE_Q47"),["TRACE_Q47: first evidence"]);
      await chain([user(s),user("Создай отдельный отчёт по новой задаче.")],"history");
      assert.deepEqual(lookup(latest(),"TRACE_Q47"),[]);
    });
    await t.test("shared prompt cache cannot swap parent and child checkpoint hints",async () => {
      const send = (thread_id,input) => request([environment(cwd),...input],"shared",tools,
        {prompt_cache_key:"shared",client_metadata:{thread_id}});
      const records = [];
      for (const thread of ["parent","child"]) {
        const summary = await send(thread,[root,user("Create a handoff summary for another LLM")]);
        records.push({thread,summary,id:latest()});
      }
      await restart();
      for (const {thread,summary,id} of records) {
        await send(thread,[user(summary),user("Продолжай.")]);
        assert.ok(JSON.stringify(outbound.at(-1).input).includes(id),thread);
        await send("unrelated",[user(summary)]);
        assert.doesNotMatch(JSON.stringify(outbound.at(-1).input),/COLD MEMORY:/);
      }
    });
    for (const mode of ["solo","broken","normal"]) await t.test("Codex CLI recovery and delegation: "+mode, {skip:!process.env.CODEX_TEST_CLI},async () => {
      const solo = mode==="solo", broken = mode==="broken";
      const home = fs.mkdtempSync(path.join(dir,"cli-"));
      const catalog = execFileSync(process.env.PYTHON || "python", [
        "-X","utf8","-c","import install; print(install.render_catalog(install.build_settings(install.parser().parse_args())))",
        "--skip-probe","--non-interactive","--codex-home",home,"--model","llm","--context-window","262144","--usable-context","262000"
      ],{cwd:path.resolve(__dirname,".."),windowsHide:true});
      fs.writeFileSync(path.join(home,"model_catalog.json"),catalog);
      fs.writeFileSync(path.join(home,"config.toml"),[
        'model="llm"','model_provider="llamacpp_proxy"','model_catalog_json='+JSON.stringify(path.join(home,"model_catalog.json")),
        "model_context_window=284783","model_auto_compact_token_limit=254140","[agents]","enabled=true",
        "max_concurrent_threads_per_session=1","max_depth=1","[model_providers.llamacpp_proxy]",'name="local"',
        'base_url="'+origin+'/v1"','wire_api="responses"'
      ].join("\n"));
      const start = outbound.length;
      native = {turn:0,broken,solo};
      const cli = spawn(process.env.CODEX_TEST_CLI,["exec","--skip-git-repo-check","--sandbox","read-only","--json",
        solo ? "Исправь формулировку отчёта. Работай без субагентов." : "Проведи тест делегирования. Вызови одного субагента для проверки и дождись ответа, затем закрой его. Файлы не трогай."],
        {windowsHide:true,cwd:home,env:{...process.env,CODEX_HOME:home},stdio:["ignore","pipe","pipe"],timeout:40000});
      let log="",errors="";
      cli.stdout.setEncoding("utf8").on("data",chunk => log+=chunk);
      cli.stderr.setEncoding("utf8").on("data",chunk => errors+=chunk);
      assert.equal((await once(cli,"close"))[0],0,errors.slice(-450));
      const calls = outbound.slice(start);
      const parent = calls.filter(r=>r.client_metadata.thread_id===native.parent);
      const children = calls.filter(r=>r.client_metadata.thread_id!==native.parent);
      native = null;
      if (solo) {
        assert.equal(children.length,0);
        assert.equal(parent.length,5);
        assert.match(JSON.stringify(parent[4].input),/resume the latest user task/);
        assert.match(log,/Проверка завершена/);
        assert.doesNotMatch(log,/NEVER_REPLAY|вместо вызова инструмента|turn.failed/);
        return;
      }
      assert.equal(children.length,1);
      assert.ok(!children[0].tools.some(x=>x.name.endsWith("spawn_agent")));
      assert.ok(parent.length>=4);
      assert.match(parent[0].tools.find(x=>x.name.endsWith("wait_agent")).description,/"targets":\["<agent_id>"\]/);
      assert.match(parent[0].tools.find(x=>x.name.endsWith("close_agent")).description,/"target":"<agent_id>"/);
      const snapshots = [parent[1],parent[broken?3:2],parent[broken?4:3]].map(r=>JSON.stringify(r?.input));
      if (broken) {
        assert.doesNotMatch(log,/NEVER_REPLAY|вместо вызова инструмента|turn.failed/);
        assert.match(log,/"tool":"wait(?:_agent)?"/);
        assert.doesNotMatch(JSON.stringify(parent[2].input),/NEVER_REPLAY/);
      }
      snapshots.forEach(s=>assert.match(s,/COLD MEMORY:/));
      assert.match(snapshots[0],/delegated,reviewer=/);
      assert.match(snapshots[1],/review-returned/);
      assert.match(snapshots[2],/review-returned/);
      assert.doesNotMatch(snapshots[2],/reviewer=/);
      assert.match(log,/CHECKED_58/);
      assert.doesNotMatch(log,/Прокси не подтвердил|turn.failed/);
    });
  } finally {
    await stop();
    await new Promise(resolve => upstream.close(resolve));
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
