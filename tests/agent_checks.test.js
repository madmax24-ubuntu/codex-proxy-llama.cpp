"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const Module = require("node:module");
const filename = process.env.CODEX_TEST_PROXY_SCRIPT || path.resolve(__dirname, "../proxy.js");
const source = fs.readFileSync(filename, "utf8");
const end = source.lastIndexOf('if (process.argv.includes("--selftest"))');
assert.ok(end > 0);
const proxy = new Module(filename);
proxy.filename = filename;
proxy.paths = Module._nodeModulePaths(path.dirname(filename));
process.argv.push("--selftest");
process.env.CODEX_MEMORY_ENABLED = "0";
process.env.LLAMA_UPSTREAM = "http://127.0.0.1:1";
proxy._compile(source.slice(0, end) + "module.exports={completionProof,checkpointProof,prepareRequest,unfinishedDelivery,qualifyCompletionClaims,SseTranslator,recoverReviewerWait,recoverSoloCall,deliveryScope,deliveryPlan,needsScopedContinuation,structuredCheckpoint,finalizeCompactionText}", filename);
const { completionProof, checkpointProof, prepareRequest, unfinishedDelivery, qualifyCompletionClaims } = proxy.exports;
const user = content => ({ role: "user", content });
test("malformed text cannot supply an agent id, replay a shell call or bypass a stop", () => {
  const { SseTranslator,recoverReviewerWait } = proxy.exports;
  const call = (name,args,output) => [
    {type:"function_call",namespace:"multi_agent_v1",name,call_id:name,arguments:JSON.stringify(args)},
    {type:"function_call_output",call_id:name,output:JSON.stringify(output)}
  ];
  const worker = call("spawn_agent",{message:"review"},{agent_id:"real-14"});
  const input = [user("Исправь экспорт с проверкой субагентом"),...worker];
  const tools = [{type:"namespace",name:"multi_agent_v1",tools:[{type:"function",name:"wait_agent",
    parameters:{type:"object",properties:{targets:{type:"array"},timeout_ms:{type:"number"}},required:["targets"]}}]}];
  const source = {input,tools};
  const prepared = prepareRequest(source);
  const maps = prepared.maps;
  const wait = body => recoverReviewerWait(body,maps);
  assert.equal(wait({...source,tool_choice:"none"}),null);
  assert.equal(wait({...source,tool_choice:{type:"function",name:"exec_command"}}),null);
  assert.equal(recoverReviewerWait(source,prepareRequest({input,tools:[]}).maps),null);
  for (const tail of [[user("Стоп")],[user("Не жди")],[user("Почини другой файл")],
    call("close_agent",{target:"real-14"},{previous_status:{completed:"done"}}),
    call("wait_agent",{targets:["real-14"]},{status:{"real-14":{completed:"done"}}}),
    call("wait_agent",{targets:["real-14"]},{status:{"real-14":{failed:true}}})]) {
    assert.equal(wait({input:[...input,...tail]}),null);
  }
  const broken = "<tool_call><function=exec_command><parameter=command>NEVER_REPLAY fake-42</parameter></function></tool_call>";
  const send = (tr,text) => tr.translate("data: "+JSON.stringify({type:"response.completed",response:{status:"completed",output:[
    {type:"message",role:"assistant",content:[{type:"output_text",text}]}
  ]}}));
  const translator = depth => new SseTranslator(maps,{prepared,completionSource:source,allowAutoContinue:depth<2,continuationDepth:depth});
  const first = translator(0);
  assert.deepEqual(send(first,broken),[]);
  assert.deepEqual(first.translate("data: [DONE]"),[]);
  for (const depth of [1,2]) {
    const stream = send(translator(depth),broken);
    assert.doesNotMatch(stream.join(""),/NEVER_REPLAY|fake-42|exec_command/);
    const events = stream.map(s=>JSON.parse(s.slice(5)));
    assert.equal(events.filter(x=>x.type==="response.completed").length,1);
    const item = events.find(x=>x.type==="response.output_item.done").item;
    assert.equal(item.name,"wait_agent");
    assert.equal(item.namespace,"multi_agent_v1");
    assert.deepEqual(JSON.parse(item.arguments).targets,["real-14"]);
    assert.deepEqual(events.at(-1).response.output,[item]);
    assert.doesNotMatch(send(translator(depth),"Готово.").join(""),/call_review_/);
  }
});
const task = user("Исправь импорт и запусти тесты");
const ok = "Process exited with code 0\nOutput:\n3 passed";
const bad = "Process exited with code 1\nOutput:\nAssertionError: expected 2 got 3";
let sequence = 0;
const pair = (cmd, output, workdir = "api", name = "exec_command") => {
  const call_id = "tool" + ++sequence;
  return [{ type: "function_call", call_id, name, arguments: JSON.stringify({ cmd, workdir }) },
    { type: "function_call_output", call_id, output }];
};
const carry = proof => checkpointProof("- DELIVERY EVIDENCE: " + proof.join(","));
test("PowerShell exit markers verify one check, including a poll after compaction",()=>{
  for (const [command,marker,kind] of [["npm run build","BUILD_EXIT","build"],["pytest","TEST_EXIT","tests"]]) {
    const cmd = command + "; echo " + marker + "=$LASTEXITCODE";
    const good = ok+"\r\n"+marker+"=0\r\r\n";
    assert.ok(completionProof(pair(cmd,good)).includes(kind));
    for (const output of [ok,good+marker+"=1",bad+"\n"+marker+"=0",ok+"\n"+marker+"=1",good+marker+"=0"])
      assert.ok(!completionProof(pair(cmd,output)).includes(kind));
    assert.ok(!completionProof(pair(command+"; echo "+marker+"=0",good)).includes(kind));
    const failed=carry(completionProof(pair(cmd,ok+"\n"+marker+"=4")));
    assert.ok(failed.includes("failed-"+kind));
    assert.ok(completionProof(pair(command,ok),failed).includes(kind));
    const active=carry(completionProof(pair(cmd,"Process running with session ID 95\nOutput:")));
    const poll=pair("",good,"api","write_stdin");
    poll[0].arguments='{"session_id":95,"chars":""}';
    assert.ok(completionProof(poll,active).includes(kind));
    poll[1].output=ok;
    assert.ok(!completionProof(poll,active).includes(kind));
  }
  const input=[task,...pair("npm run build",bad)];
  assert.match(qualifyCompletionClaims("Сборка прошла. Изменён импорт.",{input}),/Изменён импорт/);
});
test("solo fallback polls a confirmed check once, never an id from text or an unrelated service",()=>{
  const {recoverSoloCall} = proxy.exports;
  const tools = [{type:"function",name:"write_stdin",parameters:{type:"object",properties:{}}}];
  const maps = prepareRequest({input:[task],tools}).maps;
  const active = "Process running with session ID 781\nOutput:\n";
  const check = pair("pytest -q",active);
  const input = [task,...check];
  const fallback = data=>recoverSoloCall({input:data},maps,false);
  const item = fallback(input);
  assert.equal(item.name,"write_stdin");
  assert.deepEqual(JSON.parse(item.arguments),{session_id:781,chars:"",yield_time_ms:30000});
  assert.equal(fallback([...input,item,{type:"function_call_output",call_id:item.call_id,output:active}]),null);
  for (const data of [[task,...pair("npm run dev",active)],[task,...pair("pytest",ok+"\n"+active)],
    [task,...check,...pair("go test ./...",active.replace("781","999"))],[...input,user("Стоп")],
    [user("Исправь экспорт, но не жди завершения."),...check],[user("Не используй инструменты."),...check]]) {
    assert.equal(fallback(data),null);
  }
  assert.equal(recoverSoloCall({input,tool_choice:"none"},maps,true),null);
});
const edit = [{ type: "custom_tool_call", name: "apply_patch", call_id: "patch", input: "*** Begin Patch\n*** Update File: app.py\n@@\n-a\n+b\n*** End Patch" },
  { type: "custom_tool_call_output", call_id: "patch", output: "Success. Updated the following files:\nM app.py" }];
for (const [kind, cmd, other] of [["tests","pytest tests/api","pytest tests/ui"],["build","npm run build","cargo build"],["tests","node --test","npm test"],["tests","python3 -m pytest","go test ./..."]]) {
  test(cmd + " cannot be cleared by a different suite or working directory", () => {
    const failure = pair(cmd, bad);
    const proof = carry(carry(completionProof([...failure, ...edit])));
    assert.ok(proof.includes("failed-" + kind));
    for (const wrong of [pair(other, ok), pair(cmd, ok, "ui")]) {
      const partial = completionProof(wrong, proof);
      assert.ok(partial.includes("failed-" + kind));
      assert.ok(!partial.includes(kind));
      const repaired = completionProof(pair(cmd, ok), carry(partial));
      assert.ok(repaired.includes(kind));
      assert.ok(!repaired.includes("failed-" + kind));
    }
  });
}
for (const output of ["0 passed", "Ran 0 tests in 0.1s", "no tests ran in 0.01s", "1 failed, 0 passed", '{"isError":true}', '{"success":false}', '{"failed":2}', "3 skipped", "0 tests collected"]) {
  test("invalid success " + output, () => {
    const input = [task,...edit,...pair("pytest", "Exit code: 0\nOutput:\n" + output)];
    assert.ok(!completionProof(input).includes("tests"));
    assert.ok(unfinishedDelivery("Готово.", { input }));
    assert.notEqual(qualifyCompletionClaims("Тесты прошли.", { input }), "Тесты прошли.");
  });
}
test("valid results, help, async sessions, constraints", () => {
  for (const output of ["3 passed, 1 skipped","10 passed", "ℹ tests 3\nℹ pass 3\nℹ fail 0", "Ran 10 tests in 1.0s\nOK"]) {
    assert.ok(completionProof(pair("pytest", "Exit code: 0\n" + output)).includes("tests"));
  }
  for (const cmd of ["npm test --help","pytest --collect-only","pytest --version","go test -list .","cargo test --no-run","node check.js","npx playwright test --list"]) assert.ok(!completionProof(pair(cmd, ok)).includes("tests"),cmd);
  for (const cmd of ["npx jest","vitest run","npx playwright test","npm run test:api","pnpm exec vitest run","bun test","deno test"]) assert.ok(completionProof(pair(cmd,ok)).includes("tests"),cmd);
  const poll = pair("",ok,"api","write_stdin");
  poll[0].arguments = '{"session_id":405,"chars":""}';
  for (const workdir of ["ui","api"]) {
    const active = carry(completionProof([...pair("pytest",bad),...edit,...pair("pytest","Process running with session ID 405",workdir)]));
    assert.equal(completionProof(poll, active).includes("tests"),workdir === "api");
  }
  for (const prompt of ["Только посмотри, ничего не меняй","Explain the failure, do not edit", "Исправь импорт, тесты не запускай"]) {
    assert.ok(!unfinishedDelivery("Готово.", {input:[user(prompt),...pair("pytest",bad)]}),prompt);
  }
});
test("guidance on first failure is stable with memory disabled", () => {
  for (const model of ["llm","local-b","unlisted/opaque"]) {
    const input = [task, ...pair("pytest", bad)];
    const prepared = items => prepareRequest({model,input:items}).body.input;
    const response = prepared(input).at(-1);
    assert.match(JSON.stringify(response.output),/CHECK DIAGNOSTIC.*Assertion failed/);
    assert.deepEqual(prepared([...input,...edit]).find(x=>x.call_id===response.call_id && x.output),response);
    assert.equal(input.at(-1).output, bad);
    for (const pairItems of [pair("rg text","Exit code: 1"),pair("cat log","Exit code: 0\nOutput:\nAssertionError"),pair("pytest",ok),pair("pytest","Process running with session ID 555")]) {
      assert.doesNotMatch(JSON.stringify(prepared([task,...pairItems])),/CHECK DIAGNOSTIC/);
    }
  }
});

test("first error routing distinguishes real failures, examples and structured output", () => {
  const route = (call,output) => JSON.stringify(prepareRequest({input:[task,call,output]}).body.input.at(-1));
  for (const [message,hint] of [
    ["ModuleNotFoundError: x",/Module resolution/],["SyntaxError",/Parsing failed/],
    ["error TS1234",/Type mismatch/],["Build failed",/first compiler/],
    ["CommandNotFoundException",/Command unavailable/],["FileNotFoundError",/Path unavailable/],
    ["access denied",/access boundary/],["timed out",/duplicate side effects/]
  ]) {
    assert.match(route(...pair("pytest", "Exit code: 1\nOutput:\n"+message)), hint);
    assert.doesNotMatch(route(...pair("cat sample", "Exit code: 0\nOutput:\n"+message)),/CHECK DIAGNOSTIC/);
  }
  const mcp = output => route(...pair("read",output,"app","mcp__demo__inspect"));
  assert.match(mcp('{"isError":true,"message":"invalid arguments"}'),/currently exposed parameters/);
  assert.match(mcp("MCP error: transport closed"),/restore transport/);
  assert.doesNotMatch(mcp('{"ok":true,"example":{"isError":true,"message":"invalid arguments"}}'),/CHECK DIAGNOSTIC/);
  assert.match(route(edit[0],{...edit[1],output:"apply_patch verification failed"}),/Patch context mismatch/);
  assert.doesNotMatch(route(...edit),/CHECK DIAGNOSTIC/);
});

test("status, stale verification and unsupported completion claims", () => {
  for (const data of [{exit_code:0,success:false},{exitCode:0,status:"pending"},{exitCode:0,failed:1},{exit_code:-1}]) {
    assert.ok(!completionProof(pair("pytest",JSON.stringify(data))).includes("tests"));
  }
  assert.ok(completionProof(pair("pytest",'{"exit_code":0,"passed":12}')).includes("tests"));
  for (const content of ["Run the tests","Исправь импорт и запусти тесты"]) {
    const input = [user(content),...pair("pytest",ok),...edit];
    assert.ok(unfinishedDelivery("Done.", {input}));
    for (const claim of ["All 12 tests passed.","Все 12 тестов прошли.","Tests: 12 passed","Тесты — пройдены."]) {
      assert.notEqual(qualifyCompletionClaims(claim,{input}),claim);
      assert.equal(qualifyCompletionClaims(claim,{input:[...input,...pair("pytest",ok)]}),claim);
    }
    assert.equal(qualifyCompletionClaims("Тесты не прошли.",{input}),"Тесты не прошли.");
  }
});

test("multiple failures are independent and command metadata is not exposed", () => {
  const first = pair("pytest -k SECRET_CASE",bad);
  first[0].arguments = JSON.stringify({cmd:"pytest -k SECRET_CASE",workdir:"SECRET_DIR",env:{MODE:"SECRET"}});
  const proof = carry(completionProof([...first,...pair("npm test",bad),...edit,...pair("npm test",ok)]));
  assert.doesNotMatch(JSON.stringify(proof),/SECRET/);
  assert.ok(proof.includes("failed-tests"));
  assert.ok(!completionProof(pair("pytest -k SECRET_CASE",ok,"SECRET_DIR"),proof).includes("tests"));
  assert.ok(completionProof([first[0],{...first[1],output:ok}],proof).includes("tests"));
});

test("512 histories with independent runners, statuses, async polling and compactions", () => {
  const commands = ["pytest","python -m unittest","node --test","npm test","go test ./...","dotnet test","pnpm test","cargo test"];
  const errors = [bad,"Exit code: 0\n1 failed","Exit code: -1\nOutput:\nerror","Exit code: 0\nOutput:\n"+'{"success":false}'];
  for (const cmd of commands) for (const output of errors) for (let mask=0;mask<16;mask++) {
    let proof = completionProof([...pair(cmd,output),...edit]);
    if (mask & 1) proof = carry(carry(proof));
    const wd = mask & 2 ? "other" : "api";
    const rerun = mask & 4 ? "yarn test" : cmd;
    if (mask & 8) {
      proof = carry(completionProof(pair(rerun,"Process running with session ID 178",wd),proof));
      const poll = pair("",ok,wd,"write_stdin");
      poll[0].arguments = '{"session_id":178,"chars":""}';
      proof = completionProof(poll,proof);
    } else proof = completionProof(pair(rerun,ok,wd),proof);
    assert.equal(proof.includes("tests"),!(mask & 6),JSON.stringify({cmd,output,mask,proof}));
    assert.equal(proof.includes("failed-tests"),!!(mask & 6));
    assert.ok(completionProof(pair(cmd,ok),proof).includes("tests"));
  }
});

test("conversational implementation, corrections, status and explicit limits",()=>{
  const {deliveryScope,deliveryPlan,needsScopedContinuation,structuredCheckpoint,finalizeCompactionText}=proxy.exports;
  const planner={type:"function",name:"update_plan",parameters:{type:"object",properties:{}}};
  const source=text=>({input:[user(text)],tools:[planner]});
  const requests=[
    "вот, делаем все сами, карта, объекты, персонажи, оружие, анимации, физика, звуки, все рендерим сами через наши инструменты",
    "ты можешь сделать менее топорные анимации и физику, а то персонаж почти не двигается и так вся анимация",
    "Ты можешь сделать нормальный экспорт, импорт и валидацию, тесты тоже нужны?",
    "т.е ты абсолютно все сделал, звук переработал, объекты переделал? тут работы много а ты за несколько минут уже результат",
    "улучши мой сканер, чтобы сеть не нагружалась, скорость была быстрая, устройства все находил",
    "можешь переделать импорт, очередь, отчеты, а то щас половина криво работает",
    "can you make the import reliable, deduplicate rows, add a report and test all three?"
  ];
  for (const text of requests) {
    const body=source(text);
    assert.ok(deliveryScope(body).large,text);
    assert.equal(prepareRequest(body).body.tool_choice?.name,"update_plan",text);
  }
  for(const text of ["а что ты сделал?","можешь ли ты вообще сделать отчет, график, тесты?",
    "просто посмотри, ничего не меняй","объясни как переделать импорт, вывод, отчеты",
    "добавь одну точку","сделай импорт, очередь, сверку, без плана","why is this broken?","погоди, пока не трогай"]) {
    assert.notEqual(prepareRequest(source(text)).body.tool_choice?.name,"update_plan",text);
  }
  const review = source("Ты — read-only ревьюер. НЕ редактируй файлы. Исходная задача: добавь очередь, отмену, размер и тесты.");
  assert.ok(deliveryScope(review).readOnly);
  assert.notEqual(prepareRequest(review).body.tool_choice?.name,"update_plan");
  const b=source(requests[0]);
  assert.ok(needsScopedContinuation("Аудит подтверждён. Осталась одна проблема. Исправляю: меняю формат данных.",b));
  assert.ok(needsScopedContinuation("Результаты получены. Исправляю: пересчёт сумм.",b));
  assert.ok(!needsScopedContinuation("Блокер: нет доступа к серверу.",b));
  assert.ok(!needsScopedContinuation("Исправляю: перенос. Какой формат выбрать?",b));
  const rejected=[{type:"function_call",name:"update_plan",call_id:"p",arguments:JSON.stringify({plan:[{step:"x",status:"in_progress"}]})},
    {type:"function_call_output",call_id:"p",output:"unsupported call: mcp__task_planupdate_plan"}];
  assert.equal(deliveryPlan({...deliveryScope(b),turn:rejected}).length,0);
  assert.equal(structuredCheckpoint("","unstructured draft only"),"");
  const headings=["CURRENT TASK","WORK COMPLETED","DECISIONS AND CONSTRAINTS","STATE SNAPSHOT","OPEN ISSUES","PARKED TASKS","NEXT ACTION"];
  let summary="# CONTEXT CHECKPOINT SUMMARY\n\n"+headings.map(h=>"## "+h+"\n\n- Проверить импорт и сверить результат.").join("\n\n");
  for(let i=0;i<3;i++){
    summary=finalizeCompactionText(summary+"\nToken target 1400-2600. My draft is too short.\nLet me write it fully in Russian.",summary,true);
    assert.doesNotMatch(summary,/Token target|My draft|Let me write/);
    assert.match(summary,/NEXT ACTION\n\n- Проверить импорт/);
  }
});
