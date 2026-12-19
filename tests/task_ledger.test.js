"use strict";

const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const os=require("node:os");
const Module=require("node:module");
const {TaskLedger,attachmentText}=require("../task_ledger");
const filename=process.env.CODEX_TEST_PROXY_SCRIPT || path.resolve(__dirname,"..","proxy.js");
const source=fs.readFileSync(filename,"utf8");
const root=fs.mkdtempSync(path.join(os.tmpdir(),"scope-test-"));
process.env.CODEX_HOME=root;
process.env.CODEX_CHECKPOINT_DIR=path.join(root,"checkpoints");
process.env.CODEX_MEMORY_ENABLED="0";
process.env.LLAMA_UPSTREAM="http://127.0.0.1:1";
process.argv.push("--selftest");
test.after(()=>fs.rmSync(root,{recursive:true,force:true}));
function load() {
  const instance=new Module(filename);
  instance.filename=filename;
  instance.paths=Module._nodeModulePaths(path.dirname(filename));
  instance._compile(source.slice(0,source.lastIndexOf('if (process.argv.includes("--selftest"))'))+
    "module.exports={allowLedgerRetry,deliveryReport,saveCheckpoint,updateCheckpointSummary,ledgerWait,sendLedgerWait,completionProof,ledgers,trackRequirements,ledgerPolicy,ledgerDecision,prepareRequest,SseTranslator,buildCompactionContinuity,buildCompactionRecoverySummary}",filename);
  return instance.exports;
}
const file=path.join(root,"attachments","test-id","pasted-text.txt");
const attached=f=>'# Files pasted by the user:\n\n## "Request": '+f+"\n\nPasted text contains the user's request.\n\n## My request:\n";
const user=content=>({type:"message",role:"user",content});
const pair=(id,name,a,out)=>[{type:"function_call",name,arguments:JSON.stringify(a),call_id:id},
  {type:"function_call_output",call_id:id,output:typeof out==="string"?out:JSON.stringify(out)}];
const edit=id=>pair(id,"apply_patch",{input:"edit "+id},"Success. Updated the following files:\nM app.js");
const plan=pair("plan","update_plan",{plan:[{step:"Only one small piece",status:"completed"}]},"Plan updated");
const tools=["exec_command","spawn_agent","wait_agent","close_agent"].map(name=>({type:"function",name,parameters:{type:"object",properties:{message:{type:"string"}}}}));
const make=(input,thread="original")=>({input,tools,instructions:"Use one available subagent before finalizing.",metadata:{thread_id:thread}});
const send=(api,body,text="Готово. Остальное вне подтверждённого объёма.")=>{
  api.trackRequirements(body);
  const prepared=api.prepareRequest(body);
  api.ledgerPolicy(body,prepared.body);
  const tr=new api.SseTranslator(prepared.maps,{allowAutoContinue:true,completionSource:body,prepared});
  const events=tr.translate("data: "+JSON.stringify({type:"response.completed",response:{status:"completed",output:[
    {type:"message",role:"assistant",content:[{type:"output_text",text}]}
  ]}})).map(line=>JSON.parse(line.slice(5)));
  return {events,tr,ledger:api.ledgers.get(body),call:events.at(-1)?.response?.output?.find(x=>x.type==="function_call")};
};
test("partial review survives restart, shorter plans and three compactions, then resumes only real gaps",()=>{
  fs.mkdirSync(path.dirname(file),{recursive:true});
  const brief=Array.from({length:15},(_,i)=>"## "+(i+1)+". Area "+(i+1)+"\n- Test behavior "+(i+1)+"\n- Verify details").join("\n");
  fs.writeFileSync(file,brief);
  let api=load();
  const input=[user(attached(file)),...edit("first"),...plan];
  const first=send(api,make(input));
  assert.equal(first.call?.name,"spawn_agent");
  assert.ok(JSON.parse(first.call.arguments).message.includes("Test behavior 15"));
  assert.equal(first.ledger.pending().length,15);
  fs.unlinkSync(file);
  const review=Array.from({length:15},(_,i)=>"R"+(i+1)+(i===5?" OPEN no collision tests":" PASS tests pass in module "+i)).join("\n");
  let next=[...input,first.call,{type:"function_call_output",call_id:first.call.call_id,output:'{"agent_id":"critic"}'},
    ...pair("wait","wait_agent",{targets:["critic"]},{status:{critic:{completed:review}}}),
    ...pair("close","close_agent",{target:"critic"},{previous_status:{completed:review}})];
  for(let i=0;i<3;i++){
    const body=make([...next,user("Create a handoff summary for another LLM")]);
    api.trackRequirements(body);
    const ledger=api.ledgers.get(body);
    assert.equal(ledger.state.key,first.ledger.state.key);
    assert.deepEqual(ledger.pending().map(r=>r.id),["R6"]);
    const cont=api.buildCompactionContinuity(body);
    cont.register={key:ledger.state.key,outline:ledger.outline()};
    const checkpoint=api.buildCompactionRecoverySummary(body,cont);
    assert.match(checkpoint,/SCOPE ITEM: R6 open/);
    api=load();
    next=[user(checkpoint),user("Продолжай"),...plan];
  }
  const rejected=send(api,make(next),"Готово. R6 PASS all done (verified).");
  assert.equal(rejected.events.length,0);
  assert.match(rejected.tr.deliveryGaps.join(" "),/R6.*no collision tests/s);
  assert.equal(rejected.tr.continuationReason,"delivery-review");
  const fixed=send(api,make([...next,...edit("second")]));
  assert.equal(fixed.call?.name,"spawn_agent");
  const pass=review.replace("OPEN no collision tests","PASS covered by collision.test.js");
  const finished=send(api,make([...next,...edit("second"),fixed.call,{type:"function_call_output",call_id:fixed.call.call_id,output:'{"agent_id":"new"}'},
    ...pair("closed","close_agent",{target:"new"},{previous_status:{completed:pass}})]),"Выполнено, все проверки подтверждены.");
  assert.equal(finished.ledger.pending().length,0);
  assert.equal(finished.events.at(-1).type,"response.completed");
  assert.ok(!finished.call);
  assert.equal(send(api,make([...next,user("Стоп")])).call,undefined);
  assert.equal(send(api,make([...next,user("Расскажи о другом проекте")])).ledger,undefined);
  assert.notEqual(send(api,make(input,"other")).ledger.state.key,undefined);
  assert.ok(send(api,make(input,"other")).ledger.state.missing);
});
test("no path escape, trusted cancellation only, revision-safe review",()=>{
  const target=path.join(root,"private.txt");
  fs.writeFileSync(target,"do not load");
  assert.ok(attachmentText(attached(target),root).missing);
  const l=new TaskLedger(root,"private").open({identity:"first",source:"1. Parse\n2. Render\n3. Verify",updates:["И ещё экспорт","Отмени R2"],home:root});
  assert.equal(l.state.items[1].status,"cancelled");
  assert.equal(l.state.items.length,4);
  l.assess("R3 PASS verified correctly",false);
  assert.equal(l.state.items[2].status,"open");
  l.assess("R3 OPEN still missing tests\nR3 PASS verified correctly",true);
  assert.equal(l.state.items[2].status,"open");
});

test("real verification permits one fresh review without a gratuitous edit, respects cancellation and isolation",()=>{
  const api=load();
  const original=user("Реализуй изменения\n1. Добавь экспорт\n2. Добавь импорт\n3. Проверь ошибки");
  const input=[original,...edit("change"),...plan,user("Отмени R3")];
  const start=send(api,make(input,"amend"));
  assert.equal(start.ledger.state.items.find(r=>r.body.includes("импорт")).status,"cancelled");
  assert.doesNotMatch(JSON.parse(start.call.arguments).message,/Добавь импорт/);
  const review=start.ledger.pending().map(r=>r.id+" OPEN needs a real check").join("\n");
  const answer=(call,id)=>[call,{type:"function_call_output",call_id:call.call_id,output:JSON.stringify({agent_id:id})},
    ...pair(id,"close_agent",{target:id},{previous_status:{completed:review}})];
  const checked=[...input,...answer(start.call,"review1"),...pair("proof","exec_command",{cmd:"node --test"},"Process exited with code 0\npassed")];
  const second=send(api,make(checked,"amend"));
  assert.equal(second.call.name,"spawn_agent");
  const retry=send(api,make([...checked,...answer(second.call,"review2"),...pair("again","exec_command",{cmd:"node --test"},"Process exited with code 0\npassed")],"amend"));
  assert.ok(!retry.call);
  assert.equal(retry.tr.continuationReason,"delivery-review");
  assert.equal(send(api,make([original,...edit("another")],"separate")).ledger.state.items.some(r=>r.status==="cancelled"),false);
});
test("multiple attached documents, inline request and explicit no delegation",()=>{
  const api=load();
  fs.writeFileSync(file,"## A\nfirst section\n## B\nsecond section");
  const other=path.join(path.dirname(file),"second.md");
  fs.writeFileSync(other,"Добавь кнопку");
  const request=attached(file).replace("Pasted text",'## "second": '+other+'\n\nPasted text')+"И ещё локализация, без субагентов";
  const result=send(api,make([user(request),...edit("extra")],"multi"));
  assert.ok(!result.call);
  assert.equal(result.ledger.state.missing,false);
  assert.equal(result.ledger.state.items[2].body,"Добавь кнопку");
  assert.match(result.ledger.state.original,/локализация/);
  assert.equal(attachmentText(request.replace("second.md","second.pdf"),root).missing,true);
});

test("test exit marker is independent of trailing git status and diff",()=>{
  const {completionProof}=load();
  const run=(id,exit,git="")=>pair(id,"exec_command",{cmd:'node --test; Write-Host "exit=$LASTEXITCODE"'+git},"Process exited with code 0\nexit="+exit+"\n"+(git?"?? file.js":""));
  const git="; git status --short; git diff --stat";
  assert.deepEqual(completionProof([...run("a",1),...run("b",0,git)]),["tests"]);
  assert.ok(completionProof(run("a",1,git)).includes("failed-tests"));
  assert.ok(!completionProof(run("b",0,"; node other.js")).includes("tests"));
});

test("installer authorization, stale reviewer results and failed post-review tests",()=>{
  const api=load();
  const request=user("Исправь экспорт.\n1. Добавь json\n2. Добавь csv\n3. Проверь импорт");
  const input=[request,...edit("initial")];
  const body=items=>({...make(items,"installed"),instructions:"Use at most one subagent for a bounded independent review when requested or when a second opinion materially helps."});
  const first=send(api,body(input));
  assert.equal(first.call?.name,"spawn_agent");
  const review=first.ledger.pending().map(r=>r.id+" PASS verified by test and inspection").join("\n");
  const spawn=(call,id)=>[call,{type:"function_call_output",call_id:call.call_id,output:JSON.stringify({agent_id:id})}];
  const close=id=>pair("close-"+id,"close_agent",{target:id},{previous_status:{completed:review}});
  const revised=[...input,...spawn(first.call,"alpha"),...edit("during"),...close("alpha")];
  const next=send(api,body(revised));
  assert.equal(next.call?.name,"spawn_agent");
  assert.ok(next.ledger.pending().length>0);
  const failed=send(api,body([...revised,...spawn(next.call,"beta"),...close("beta"),...pair("oops","exec_command",{cmd:"node --test"},"Process exited with code 1\nFAIL regression")]));
  assert.equal(failed.tr.continuationReason,"delivery-review");
  assert.match(failed.tr.deliveryGaps.join(" "),/tests failed/);
});

test("keep clauses, numbers and arguments intact while splitting independent instructions",()=>{
  const {extract}=require("../task_ledger");
  for (const text of ["В USAGE.md ещё укажи явно, что регистр SKU имеет значение.","Mention in USAGE.md, that SKU is case-sensitive.","Use sum(a, b), e.g. 3, 5","Укажи значения 1, 2, 3.","Сохрани «имя, добавь суффикс внутри кавычек»"]) {
    assert.deepEqual(extract(text),[text]);
  }
  assert.equal(extract("Исправь импорт, добавь экспорт, проверь сборку").length,3);
  assert.equal(extract("Fix import, add export, test output").length,3);
});
test("review includes ordered tool evidence after restart without leaking commands or trusting a plan",()=>{
  const spec={identity:"chron",source:"Сделай total и list",home:root};
  const ledger=new TaskLedger(root,"evidence").open(spec);
  const a=edit("seq");
  a[0].arguments=JSON.stringify({input:"*** Begin Patch\n*** Update File: C:/personal/private/app.js\n@@\n+function total(rows){return 'PRIVATE'}\n+function list(rows){return 0}\n*** End Patch"});
  ledger.ingest([...plan,...pair("doing","update_plan",{plan:[{status:"in_progress",step:"Сделать total SECRET_WORD"}]},"Plan updated"),...a,...pair("bad","exec_command",{cmd:"node stolen.js"},"Exit code: 1"),
    ...pair("cmd","exec_command",{cmd:"node batch.js 1",max_output_tokens:10000},"Process exited with code 0\nPRIVATE"),
    ...pair("more","exec_command",{cmd:"echo secretPassword"},"Exit code: 0\nPRIVATE")],x=>x.output,x=>x.includes("code: 1"));
  const audit=new TaskLedger(root,"evidence").open(spec).audit();
  assert.match(audit,/intent only\): total/);
  assert.match(audit,/app\.js.*total.*list[\s\S]*node batch\.js 1.*10000/);
  assert.doesNotMatch(audit,/personal|PRIVATE|SECRET_WORD|secretPassword|stolen|Only one small piece/);
});
test("protected reviewer waits for its own result, survives timeout and cannot self-certify on early close",()=>{
  const api=load();
  const native=tools.map(t=>t.name!=="wait_agent"?t:{...t,parameters:{type:"object",properties:{targets:{type:"array"},timeout_ms:{type:"integer"}},required:["targets"]}});
  const body=input=>({...make(input,"protected"),tools:native});
  const input=[user("Реализуй изменения\n1. Добавь экспорт\n2. Добавь импорт\n3. Проверь ошибки"),...edit("start"),...pair("ok","exec_command",{cmd:"node --test"},"Exit code: 0")];
  const first=send(api,body(input));
  const pending=[...input,first.call,{type:"function_call_output",call_id:first.call.call_id,output:'{"agent_id":"critic"}'}];
  const check=(input,overrides={})=>{
    const b={...body(input),...overrides};
    api.trackRequirements(b);
    const prepared=api.prepareRequest(b);
    api.ledgerPolicy(b,prepared.body);
    return api.ledgerWait(b,prepared.maps);
  };
  const wait=check(pending);
  assert.equal(wait.name,"wait_agent");
  assert.deepEqual(JSON.parse(wait.arguments).targets,["critic"]);
  assert.ok(!check(pending,{tool_choice:"none"}));
  assert.ok(!check([...pending,user("Стоп")]));
  assert.ok(!check([...pending,user("Create a handoff summary for another LLM")]));
  for (const stream of [false,true]) {
    let output="";
    api.sendLedgerWait({writeHead:()=>{},end:x=>{output+=x}},stream,wait);
    if (!stream) assert.equal(JSON.parse(output).output[0].call_id,wait.call_id);
    else {
      const events=output.split("\n\n").filter(x=>x.startsWith("data: {")).map(x=>JSON.parse(x.slice(6)));
      assert.equal(events.at(-1).response.output[0].name,"wait_agent");
      assert.equal(events.filter(x=>x.type==="response.output_item.done").length,1);
    }
  }
  const timed=[...pending,...pair("timeout","wait_agent",{targets:["critic"]},{timed_out:true,status:{}})];
  assert.ok(check(timed));
  assert.ok(check([...timed,...pair("alien","wait_agent",{targets:["other"]},{status:{other:{completed:"R1 PASS unrelated"}}})]));
  const closed=send(api,body([...timed,...pair("early","close_agent",{target:"critic"},{previous_status:"running"})]),first.ledger.state.items.map(x=>x.id+" PASS locally checked").join("\n"));
  assert.ok(closed.ledger.pending().length);
  assert.ok(closed.call || closed.tr.deliveryGaps.length);
});

test("duplicated IDs never certify work and trigger only one fresh independent audit",()=>{
  const api=load();
  const body=input=>make(input,"format");
  const input=[user("Реализуй изменения\n1. Добавь экспорт\n2. Добавь импорт\n3. Проверь ошибки"),...edit("start")];
  const first=send(api,body(input));
  const result=(call,id)=>[call,{type:"function_call_output",call_id:call.call_id,output:JSON.stringify({agent_id:id})},
    ...pair(id,"close_agent",{target:id},{previous_status:{completed:"R1 PASS checked export\nR1 PASS checked import"}})];
  const next=[...input,...result(first.call,"alpha")];
  const retry=send(api,body(next));
  assert.equal(retry.ledger.pending().length,first.ledger.state.items.length);
  assert.match(JSON.parse(retry.call.arguments).message,/R1, R2, R3/);
  const end=send(api,body([...next,...result(retry.call,"beta")]));
  assert.ok(!end.call);
  assert.equal(end.tr.continuationReason,"delivery-review");
});

test("do not replay a proxy review as a model tool while verifying, preserve other tools and new tasks",()=>{
  const api=load();
  const body=input=>make(input,"replay");
  const input=[user("Реализуй изменения\n1. Добавь экспорт\n2. Добавь импорт\n3. Проверь ошибки"),...edit("start")];
  const {call,ledger}=send(api,body(input));
  const pending=[...input,call,{type:"function_call_output",call_id:call.call_id,output:'{"agent_id":"critic"}'}];
  const prepare=items=>{
    const b=body(items);
    api.trackRequirements(b);
    const prepared=api.prepareRequest(b);
    api.ledgerPolicy(b,prepared.body);
    return prepared.body;
  };
  const reviewing=prepare(pending);
  assert.ok(!reviewing.tools.some(t=>t.name==="spawn_agent"));
  assert.ok(reviewing.tools.some(t=>t.name==="exec_command"));
  assert.ok(reviewing.tools.some(t=>t.name==="close_agent"));
  assert.doesNotMatch(JSON.stringify(reviewing.input),/Independently compare actual files/);
  const completed=ledger.pending().map(r=>r.id+" PASS verified by tests").join("\n");
  const done=[...pending,...pair("done","close_agent",{target:"critic"},{previous_status:{completed}})];
  assert.ok(!prepare(done).tools.some(t=>t.name==="spawn_agent"));
  assert.ok(prepare([...done,user("Исправь другую программу")]).tools.some(t=>t.name==="spawn_agent"));
});

const rootBrief=label=>user("Реализуй "+label+"\n1. Добавь экспорт\n2. Добавь импорт\n3. Проверь ошибки");
const restore=(api,input,thread,dir="project")=>{
  const b={...make(input,thread),instructions:"Use one available subagent before finalizing.\n<cwd>"+dir+"</cwd>"};
  const question=api.trackRequirements(b);
  const prepared=api.prepareRequest(b);
  api.ledgerPolicy(b,prepared.body);
  return {b,question,prepared,ledger:api.ledgers.get(b)};
};
test("resume only an explicit main task in its own project and thread, keep updates through compaction",()=>{
  let api=load();
  const task=rootBrief("отчёты");
  const {ledger}=restore(api,[task,...edit("stored"),user("И ещё добавь CSV")],"alpha");
  const key=ledger.state.key;
  assert.ok(ledger.state.updates.includes("И ещё добавь CSV"));
  const aside=user("Исправь тему оформления.");
  assert.equal(restore(api,[task,aside],"alpha").ledger,undefined);
  assert.equal(restore(api,[task,aside,user("Продолжай")],"alpha").ledger,undefined);
  const resume=user("Закончи моё большое задание до конца!");
  api=load();
  const {b,prepared,ledger:back}=restore(api,[aside,...edit("side"),resume],"alpha");
  assert.equal(back.state.key,key);
  assert.equal(back.state.edits,1);
  assert.match(JSON.stringify(prepared.body.input.at(-1)),/добавь CSV/);
  assert.doesNotMatch(back.audit(),/оформления|Закончи моё/);
  assert.match(api.buildCompactionContinuity(b).task,/отчёты/);
  const cont=api.buildCompactionContinuity(b);
  cont.register={key,outline:back.outline()};
  const summary=api.buildCompactionRecoverySummary(b,cont);
  let handoff=summary;
  for (let i=0;i<3;i++) {
    api=load();
    const next=restore(api,[user(handoff),user("Продолжай")],"alpha");
    assert.equal(next.ledger.state.key,key);
    assert.deepEqual(next.ledger.state.updates,["И ещё добавь CSV"]);
    assert.equal(next.ledger.state.edits,1);
    const cycle=api.buildCompactionContinuity(next.b);
    cycle.register={key,outline:next.ledger.outline()};
    handoff=api.buildCompactionRecoverySummary(next.b,cycle);
    assert.match(handoff,/добавь CSV/);
  }
  for (const [thread,dir] of [["different","project"],["alpha","other"]]) {
    const v=restore(api,[resume],thread,dir);
    assert.ok(!v.ledger);
    assert.doesNotMatch(v.question,/отчёты/);
  }
  for (const text of ["Стоп","Почему не закончил основное задание?","Не продолжай основное задание","Закончи другое дело","Продолжай основное задание по другой игре"]) {
    const v=restore(api,[text].map(user),"alpha");
    assert.ok(!v.ledger && !v.question,text);
  }
  process.env.CODEX_MAIN_TASK_RESTORE="0";
  try { assert.equal(restore(api,[resume],"alpha").ledger,undefined); }
  finally { delete process.env.CODEX_MAIN_TASK_RESTORE; }
});
test("multiple open tasks require a choice, closed tasks stay closed, forged or stale IDs never select another task",()=>{
  const api=load(),thread="choices";
  const a=restore(api,[rootBrief("Библиотеку")],thread).ledger;
  const b=restore(api,[rootBrief("Календарь")],thread).ledger;
  const cmd=user("Finish my original task");
  const request=restore(api,[cmd],thread);
  assert.equal(request.ledger,undefined);
  assert.match(request.question,/Календарь/);
  assert.match(request.question,/Библиотеку/);
  const select=user("Продолжи задачу #"+a.state.key.slice(0,8));
  const resumed=restore(api,[cmd,select],thread).ledger;
  assert.equal(resumed.state.key,a.state.key);
  resumed.finish();
  assert.ok(!resumed.state.finished);
  resumed.assess(resumed.pending().map(r=>r.id+" PASS checked by tests").join("\n"),true);
  assert.equal(resumed.pending().length,resumed.state.items.length);
  resumed.assess(resumed.pending().map((r,i)=>r.id+" PASS check_"+i+".js returns expected values").join("\n"),true);
  resumed.finish();
  assert.ok(!restore(api,[select],thread).ledger);
  assert.ok(!restore(api,[user("Resume task #12345678")],thread).ledger);
  assert.equal(restore(api,[cmd],thread).ledger.state.key,b.state.key);
});
test("old attached task from authoritative checkpoint survives a short Russian resume without treating it as another requirement",()=>{
  const api=load();
  const legacyFile=path.join(path.dirname(file),"legacy.txt");
  fs.writeFileSync(legacyFile,"# Аудит\n## Импорт\nСделай импорт.\n## Экспорт\nПроверь экспорт.");
  const old=make([user(attached(legacyFile))],"old");
  old.instructions+="\n<cwd>project</cwd>";
  const summary=api.buildCompactionRecoverySummary(old,api.buildCompactionContinuity(old));
  const cmd=user("закончи мое большое задание до конца");
  assert.ok(restore(api,[user(summary),cmd],"old").question);
  api.updateCheckpointSummary(api.saveCheckpoint("compaction",{request:old}),summary);
  assert.ok(restore(api,[user(summary),cmd],"other").question);
  assert.ok(restore(api,[user(summary),cmd],"old","other").question);
  const v=restore(api,[user(summary),cmd],"old");
  assert.equal(v.ledger.pending().length,2);
  assert.match(v.ledger.audit(),/Сделай импорт/);
  fs.unlinkSync(legacyFile);
  const again=restore(load(),[user("Продолжай основное задание")],"old");
  assert.equal(again.ledger.state.key,v.ledger.state.key);
  assert.match(again.ledger.audit(),/Проверь экспорт/);
});

test("restored amendments survive a restart and suppress delegation, retries stay bounded per request",()=>{
  const api=load(),thread="amend";
  const task=rootBrief("Логи");
  const a=restore(api,[task,user("И ещё без субагентов")],thread).ledger;
  a.state.attempts=2;
  a.dirty=true;
  a.save();
  const cmd=user("Продолжи основное задание, и ещё добавь JSON");
  const original=structuredClone(cmd);
  const x=restore(api,[cmd],thread);
  assert.deepEqual(cmd,original);
  assert.equal(x.ledger.state.attempts,0);
  assert.ok(!x.ledger.spawn);
  assert.match(x.ledger.audit(),/и ещё добавь JSON/);
  assert.match(api.buildCompactionContinuity(x.b).task,/без субагентов/);
  x.ledger.state.attempts=1;
  x.ledger.dirty=true;
  x.ledger.save();
  const y=restore(api,[cmd,...pair("read","exec_command",{cmd:"ls"},"Exit code: 0")],thread);
  assert.equal(y.ledger.state.attempts,1);
  assert.equal(y.ledger.state.updates.length,2);
  assert.equal(restore(api,[cmd,...edit("change")],thread).ledger.state.attempts,0);
  assert.equal(y.ledger.resume.outline,x.ledger.resume.outline);
  const z=restore(load(),[user("Resume the main task")],thread);
  assert.ok(!z.ledger.spawn);
  assert.deepEqual(z.ledger.state.updates,y.ledger.state.updates);
  assert.equal(restore(api,[cmd,user("Стоп")],thread).ledger,undefined);
  assert.equal(restore(api,[cmd,user("Реализуй отдельный виджет")],thread).ledger,undefined);
});
test("no implicit global fallback or revival on missing or corrupt task records",()=>{
  const api=load(),thread="broken";
  const task=rootBrief("Закрытые данные"),cmd=user("Вернись к основной задаче");
  const a=restore(api,[task],thread).ledger;
  assert.ok(api.trackRequirements(make([cmd],thread)));
  fs.writeFileSync(a.file,"{");
  const v=restore(api,[cmd],thread);
  assert.ok(v.question && !v.ledger);
  assert.doesNotMatch(v.question,/Закрытые данные/);
  assert.equal(fs.readFileSync(a.file,"utf8"),"{");
});

test("plain requests preserve shared verbs, constraints, arguments and independent outcomes",()=>{
  const {extract}=require("../task_ledger");
  const parts=extract("Найди подходящий инструмент, при этом замысел оставляем прежним, но визуал и звуки надо полностью переделать, причём тестировать надо подробно, обязательно используй доступные инструменты");
  assert.equal(parts.length,6);
  assert.match(parts[2],/визуал надо полностью переделать/);
  assert.match(parts[3],/звуки надо полностью переделать/);
  assert.deepEqual(extract("Completely replace storage and rendering, verify all routes"),["Completely replace storage","Completely replace rendering","verify all routes"]);
  assert.deepEqual(extract("Исправь sum(a, b), добавь экспорт, проверь «метод, добавь поле»"),["Исправь sum(a, b)","добавь экспорт","проверь «метод, добавь поле»"]);
  for (const str of ["Сохрани логин и пароль","Do not replace storage and rendering","Не меняй дизайн и музыку","Keep files and tests"]) assert.deepEqual(extract(str),[str]);
});

test("reject blanket success, invalidated checks, superficial changes and unverified runtime sources",()=>{
  const spec={identity:"resources",source:"Completely replace storage and rendering, verify all routes",home:root};
  const reload=()=>new TaskLedger(root,"resources").open(spec);
  const review="R1 PASS old provider -> new driver, test lookup.js returns rows from source.db\nR2 PASS placeholders -> live charts and grids, compare.js matched two views\nR3 PASS routes.test.js checks both endpoints";
  const l=reload();
  assert.deepEqual(l.missingProbes(),["R1"]);
  assert.match(l.audit(),/Completely replace storage and rendering/);
  const ingest=(ledger,turn)=>ledger.ingest(turn,x=>x.output,x=>x.includes("code 1"));
  const receipt=(id,actual="primary",fallback=false,exit=0,cmd="node verify.js")=>pair(id,"exec_command",{cmd},"Process exited with code "+exit+"\n"+JSON.stringify({id:"R1",expected:"primary",actual,fallback}));
  ingest(l,[...edit("start"),...receipt("echo","primary",false,0,"echo proof"),...receipt("failed","primary",false,1),...receipt("wrong","other"),...receipt("inactive","primary",true)]);
  l.assess(review,true);
  assert.deepEqual(l.pending().map(x=>x.id),["R1"]);
  ingest(l,receipt("fixed"));
  const after=reload();
  assert.deepEqual(after.missingProbes(),[]);
  after.assess(review.replace("placeholders -> live charts and grids","changed two colors"),true);
  assert.deepEqual(after.pending().map(x=>x.id),["R2"]);
  after.assess(review,true);
  assert.equal(after.pending().length,0);
  ingest(after,receipt("regression","primary",true));
  assert.deepEqual(after.missingProbes(),["R1"]);
  ingest(after,[...receipt("again"),...edit("new")]);
  assert.deepEqual(reload().missingProbes(),["R1"]);
  assert.equal(after.pending().length,3);
  after.assess("R1 PASS all done\nR2 PASS only a cosmetic change\nR3 PASS verified by tests",true);
  assert.equal(after.pending().length,3);
});

test("missing runtime evidence goes to review, actual observations survive handoff",()=>{
  const api=load();
  const task=user("Полностью замени источник данных, добавь отчёт, проверь выгрузку");
  const input=[task,...edit("change"),...pair("build","exec_command",{cmd:"npm run build"},"Process exited with code 0\nbuilt")];
  const fail=send(api,make(input,"source-gate"),'R1 PASS old -> new data.json {"id":"R1","expected":"x","actual":"x","fallback":false}');
  assert.ok(fail.ledger);
  assert.equal(fail.call?.name,"spawn_agent");
  assert.match(JSON.parse(fail.call.arguments).message,/missing real consumer checks for R1/);
  assert.ok(fail.ledger.pending().length);
  const observed=pair("observe","run_js",{code:"return test()"},'{"id":"R1","expected":"live.csv","actual":"live.csv","fallback":false}');
  const ok=send(api,make([...input,...observed],"source-gate"));
  assert.equal(ok.call?.name,"spawn_agent");
  assert.match(JSON.parse(ok.call.arguments).message,/identity checks passed for: R1/);
  const cont=api.buildCompactionContinuity(make(input));
  cont.register={key:ok.ledger.state.key,outline:ok.ledger.outline()};
  const summary=api.buildCompactionRecoverySummary(make(input),cont);
  assert.doesNotMatch(summary,/^- REQUIREMENTS: R/m);
  const resumed=restore(load(),[user(summary),user("Продолжай")],"source-gate","global");
  assert.deepEqual(resumed.ledger.missingProbes(),[]);
  const solo=new TaskLedger(root,"skip").open({identity:"skip",source:"Замени провайдер, без запуска",home:root});
  assert.deepEqual(solo.missingProbes(),[]);
});

test("full replacements need a direct check, separate primary and intentional fallback, no fabricated output",()=>{
  const ledger=new TaskLedger(root,"scope").open({identity:"scope",source:"Полностью замени музыку, сохрани резерв при отсутствии файла, проверь все варианты",home:root});
  const run=(turn)=>ledger.ingest(turn,x=>x.output,x=>x.includes("code 1"));
  const value={id:"R1",expected:"all-four",actual:"all-four",fallback:false};
  const receipt=JSON.stringify(value);
  run([...edit("patch"),...pair("build","exec_command",{cmd:"npm run build"},"Process exited with code 0\nbuilt"),
    ...pair("fake","exec_command",{cmd:"node -e 'console.log("+receipt+")'"},"Process exited with code 0\n"+receipt)]);
  assert.ok(ledger.needsObservation());
  assert.deepEqual(ledger.missingProbes(),["R1"]);
  run(pair("no","run_js",{code:"return check()"},receipt+"\n"+JSON.stringify({...value,fallback:true})));
  assert.deepEqual(ledger.missingProbes(),["R1"]);
  run(pair("ok","run_js",{code:"return check()"},JSON.stringify(value,null,2)+"\n"+JSON.stringify({...value,id:"R2",fallback:true})));
  assert.deepEqual(ledger.missingProbes(),[]);
  assert.equal(ledger.state.items[1].probe,undefined);
  ledger.assess('R1 PASS до патча резерв, после патча верные данные в check.js {"id":"R1","expected":"a","actual":"b","fallback":false}',true);
  assert.match(ledger.state.items[0].evidence,/conflicting/);
  ledger.assess("R1 PASS до патча резерв, после патча все четыре записи в check.js загружаются напрямую",true);
  assert.equal(ledger.state.items[0].status,"verified");
  assert.match(ledger.audit(),/runtime R1 source matched/);
  assert.doesNotMatch(ledger.audit(),/all-four/);
  assert.ok(!ledger.needsObservation());
  run(edit("patch2"));
  assert.ok(ledger.needsObservation());
  const script='$f="check.js"\nnode $f\nWrite-Output "exit=$LASTEXITCODE"';
  run(pair("failedScript","exec_command",{cmd:script},"Process exited with code 0\n"+receipt+"\nexit=1"));
  assert.deepEqual(ledger.missingProbes(),["R1"]);
  run(pair("script","exec_command",{cmd:script},"Process exited with code 0\n"+receipt+"\nexit=0"));
  assert.deepEqual(ledger.missingProbes(),[]);
});

test("do not accept duplicate or generic evidence for unrelated work, include review findings on retry",()=>{
  const ledger=new TaskLedger(root,"distinct").open({identity:"distinct",source:"Fix exporter, add import, test roundtrip",home:root});
  ledger.assess("R1 PASS export.js returns 7 rows\nR2 PASS export.js returns 7 rows\nR3 PASS verified by tests",true);
  assert.equal(ledger.pending().length,3);
  assert.match(ledger.audit(),/Identical evidence/);
  ledger.assess("R1 PASS export.js returns 7 rows\nR2 PASS importer.js accepts 7 rows\nR3 PASS roundtrip.test.js compares all fields",true);
  assert.equal(ledger.pending().length,0);
});

test("a successful build and unrelated tests cannot certify a full visual replacement",()=>{
  const api=load();
  const input=[user("Полностью переделай визуал, добавь настройки, проверь результат"),...edit("style"),
    ...pair("tests","exec_command",{cmd:"node --test"},"Process exited with code 0\n1 passed")];
  const rejected=send(api,make(input,"visual-check"));
  assert.equal(rejected.call?.name,"spawn_agent");
  assert.match(JSON.parse(rejected.call.arguments).message,/comparison for visual/);
  assert.ok(rejected.ledger.pending().length);
  const proof=pair("view","take_screenshot",{},"saved image");
  assert.equal(send(api,make([...input,...proof],"visual-check")).call?.name,"spawn_agent");
});

test("marked test scripts preserve individual exit codes and unrelated failures",()=>{
  const {completionProof}=load();
  const batch=(key,first,second)=>pair(key,"exec_command",{cmd:'node test.js; echo "test_exit=$LASTEXITCODE"; node smoke.js; echo "smoke_exit=$LASTEXITCODE"; git status --short'},
    "Process exited with code 0\ntest_exit="+first+"\nsmoke_exit="+second+"\n?? smoke.js");
  for (const fail of [batch("a",1,0),batch("b",0,1)]) {
    assert.ok(completionProof(fail).includes("failed-tests"));
    assert.deepEqual(completionProof([...fail,...batch("c",0,0)]),["tests"]);
  }
  const other=pair("d","exec_command",{cmd:"node --test different.test.js"},"Process exited with code 1");
  assert.ok(completionProof([...other,...batch("e",0,0)]).includes("failed-tests"));
});

test("numbered briefs preserve all subitems without turning process constraints into runtime probes",()=>{
  const intro="Сохрани формат и все ограничения.";
  const parts=[intro,"1. Данные\n\nПолностью замени провайдер.\n- Сохрани формат.\n- Проверь экспорт.",
    "2. Проверки\n\nЗапусти тесты.\n- Проверь ошибки.\n- Проверь пустой ввод.",
    "3. Завершение\n\nНе завершай работу после подключения моделей.\nНе ограничивайся отчётом."];
  const source=parts.join("\n\n");
  const l=new TaskLedger(root,"numbered").open({identity:"numbered",source,home:root});
  assert.deepEqual(l.state.items.map(i=>i.body),parts);
  assert.deepEqual(l.missingProbes(),["R2"]);
  assert.ok(parts.every(part=>l.audit().includes(part)));
});

test("descriptive observations need independent evidence, explicit runtime failures override optimistic reviews",()=>{
  const l=new TaskLedger(root,"descriptive").open({identity:"data",source:"Полностью замени источник данных",home:root});
  const run=(id,actual,fallback)=>l.ingest(pair(id,"run_js",{code:"return test()"}, {id:"R1",expected:"primary",actual,fallback}),x=>x.output,()=>false);
  const proof="R1 PASS consumer.test.js returns all 4 records from primary.csv with fallback disabled";
  run("desc","primary loaded 4 records",false);
  assert.equal(l.state.items[0].probe,undefined);
  assert.equal(l.pending().length,1);
  l.assess(proof,true);
  assert.equal(l.pending().length,0);
  run("failure","default",true);
  l.assess(proof,true);
  assert.equal(l.pending().length,1);
  assert.match(l.pending()[0].evidence,/failed/);
  run("repair","primary",false);
  l.assess(proof,true);
  assert.equal(l.pending().length,0);
  const patch=(id,file)=>l.ingest(pair(id,"apply_patch",{input:"*** Update File: "+file},"Success. Updated the following files:"),x=>x.output,()=>false);
  patch("docs","docs/usage.md");
  assert.equal(l.pending().length,0);
  assert.equal(l.state.items[0].probe,true);
  patch("code","src/consumer.js");
  assert.equal(l.pending().length,1);
  assert.equal(l.state.items[0].probe,undefined);
});

test("retries renew on verified progress, not repeated patches or recycled review findings",()=>{
  const api=load(),b=make([],"adaptive");
  const source=Array.from({length:10},(_,i)=>(i+1)+". Module "+i+"\n- Test behavior "+i).join("\n\n");
  const l=new TaskLedger(root,"adaptive").open({identity:"adaptive",source,home:root});
  api.ledgers.set(b,l);
  const gap="ledger open: R1,R2,R3";
  const retry=()=>api.allowLedgerRetry(b,{gap});
  for(let i=0;i<3;i++) {
    assert.ok(retry());
    l.change(["docs/note.md"]);
  }
  assert.ok(!retry());
  l.assess("R1 PASS first.js returns 9 rows\nR2 OPEN missing error handling in parse.js",true);
  assert.ok(retry());
  assert.equal(l.state.idleReviews,0);
  assert.equal(l.state.formatIssue,false);
  assert.doesNotMatch(l.audit(),/Required output IDs in order, exactly once each: R1,/);
  l.assess("R2 OPEN missing error handling in parse.js",true);
  assert.equal(l.state.idleReviews,1);
  assert.equal(l.state.nudges,1);
  const report=api.deliveryReport("Готово",b,[gap]);
  assert.match(report,/R2.*Module 1/);
  assert.match(report,/parse\.js/);
  assert.doesNotMatch(report,/Готово|R3|R4/);
  l.assess("R2 PASS parser.test.js rejects invalid inputs",true);
  assert.equal(l.state.nudges,0);
  assert.equal(l.state.idleReviews,0);
  l.state.missing=true;
  assert.ok(!retry());
});

test("an explicit resume renews retries once, replaying the same request does not",()=>{
  const api=load();
  const task=user("Исправь экспорт, добавь импорт, проверь результат");
  const input=[task,...edit("resume-ed")];
  const thread="retry-resume";
  function track(input) {
    const b=make(input,thread);
    api.trackRequirements(b);
    return api.ledgers.get(b);
  }
  const block=l=>{
    l.state.nudges=l.state.idleReviews=4;
    l.dirty=true;
    l.save();
  };
  const initial=track(input);
  block(initial);
  const resumed=[...input,user("Продолжай")];
  const next=track(resumed);
  assert.equal(next.state.key,initial.state.key);
  assert.equal(next.state.idleReviews,0);
  assert.equal(next.state.nudges,0);
  block(next);
  assert.equal(track([...resumed,...edit("new-ed")]).state.nudges,4);
});

test("after stalled reviews an actual repair with a fresh check earns one more review",()=>{
  const api=load();
  const task=user("Исправь экспорт, добавь импорт, проверь результат");
  const input=[task,...edit("revision-a")];
  const b=make(input,"last-check");
  api.trackRequirements(b);
  const l=api.ledgers.get(b);
  l.state.idleReviews=2;
  l.state.reviewRevision=l.state.revision;
  l.state.hadObservation=true;
  l.dirty=true;
  l.save();
  const changed=[...input,...edit("revision-b")];
  assert.ok(!send(api,make(changed,"last-check")).call);
  const final=[...changed,...pair("after-fix","run_js",{code:"return test()"},"3 successful round trips")];
  assert.equal(send(api,make(final,"last-check")).call?.name,"spawn_agent");
  const retry=make(final,"last-check");
  api.trackRequirements(retry);
  const after=api.ledgers.get(retry);
  after.assess("R1 OPEN export.js still drops leading zeroes",true);
  after.save();
  assert.ok(!send(api,make(final,"last-check")).call);
});

const lifecycle=(name,key="target",type="string",brief=rootBrief("отчёты"))=>{
  const api=load();
  const native={type:"namespace",name:"multi_agent_v1",tools:[
    tools[1],{type:"function",name:"wait_agent",parameters:{type:"object",properties:{targets:{type:"array"}},required:["targets"]}},
    {type:"function",name:"close_agent",parameters:{type:"object",properties:{[key]:{type}},required:[key]}}
  ]};
  const body=input=>({...make(input,name),tools:[tools[0],native]});
  const input=[brief,...edit("start"),...pair("test","exec_command",{cmd:"node --test"},"Exit code: 0")];
  const first=send(api,body(input));
  const pending=[...input,first.call,{type:"function_call_output",call_id:first.call.call_id,output:'{"agent_id":"critic"}'}];
  const verdict=first.ledger.state.items.map((r,i)=>r.id+(i===1?" OPEN missing parse.js validation":" PASS test"+i+".js returns 42 rows")).join("\n");
  const returned=pair("result","wait_agent",{targets:["critic"]},{status:{critic:{completed:verdict}}});
  function step(input,extra={}) {
    const b={...body(input),...extra};
    api.trackRequirements(b);
    const prepared=api.prepareRequest(b);
    api.ledgerPolicy(b,prepared.body);
    return {action:api.ledgerWait(b,prepared.maps),ledger:api.ledgers.get(b),prepared,b};
  }
  return {api,body,pending,returned,step,verdict};
};

test("review waits scale with remaining work and only fresh activity from the right child extends them",t=>{
  let now=Date.now();
  t.mock.method(Date,"now",()=>now);
  for (const n of [3,19,64]) {
    const brief=user(Array.from({length:n},(_,i)=>(i+1)+". Реализуй проверку модуля "+i).join("\n"));
    const {api,pending,returned,step}=lifecycle("size-"+n,"target","string",brief);
    const start=step(pending);
    assert.equal(start.ledger.pending().length,n);
    assert.equal(start.action.name,"wait_agent");
    const progress=(thread,id,cmd=id)=>api.trackRequirements({client_metadata:{thread_id:thread,turn_id:"child",root_turn_id:"parent"},tools,input:pair(id,"exec_command",{cmd:"node --test "+cmd},"Exit code: 0")});
    const input=[...pending];
    for(let i=1;i<=6;i++) {
      now+=60000;
      input.push(...pair("wait-"+i,"wait_agent",{targets:["critic"]},{timed_out:true,status:{}}));
    }
    assert.equal(step(input).action.name,"wait_agent");
    now+=120000;
    progress("other","first");
    assert.equal(step(input).action?.name,n===3?undefined:"wait_agent");
    progress("critic","read");
    assert.equal(step(input).action.name,"wait_agent");
    now+=21*60000;
    progress("critic","read");
    assert.ok(!step(input).action);
    progress("critic","new-id","read");
    assert.ok(!step(input).action);
    progress("critic","check");
    assert.equal(step(input).action.name,"wait_agent");
    assert.equal(step([...input,...returned]).action.name,"close_agent");
  }
});

test("manual cancellation and background requests take priority over review recovery",()=>{
  const {pending,step}=lifecycle("cancel-review");
  assert.equal(step(pending).action.name,"wait_agent");
  for (const text of ["Стоп","Отмени проверку","Закрой субагента","Не жди","Leave the reviewer in the background","Cancel the review"]) {
    assert.ok(!step([...pending,user(text)]).action);
  }
});

test("an interrupted managed review gets one replacement, survives reload and uses only its new verdict",()=>{
  const {pending,body,step,verdict}=lifecycle("interrupted");
  const closed=[...pending,...pair("early","close_agent",{target:"critic"},{previous_status:"running"})];
  const {ledger}=step(closed);
  assert.ok(ledger.state.incompleteReview);
  delete ledger.state.reviewInterruptions;
  ledger.state.reviewFailed=ledger.dirty=true;
  ledger.save();
  const api=load();
  const retry=send(api,body(closed));
  assert.equal(retry.call?.name,"spawn_agent");
  const started=[...closed,retry.call,{type:"function_call_output",call_id:retry.call.call_id,output:'{"agent_id":"new"}'}];
  assert.ok(!api.completionProof(started).includes("review-failed"));
  const active=step([...started,...pair("late","wait_agent",{targets:["critic"]},{status:{critic:{completed:verdict}}})]);
  assert.deepEqual(JSON.parse(active.action.arguments).targets,["new"]);
  assert.equal(active.ledger.pending().length,ledger.state.items.length);
  const done=step([...started,...pair("accepted","wait_agent",{targets:["new"]},{status:{new:{completed:verdict}}})]);
  assert.equal(done.action.name,"close_agent");
  assert.equal(done.ledger.state.incompleteReview,false);
  assert.deepEqual(done.ledger.pending().map(r=>r.id),["R2"]);
});

test("repeated interruptions require fresh local checks without unlimited respawning",()=>{
  const {api,body,pending,step,verdict}=lifecycle("twice");
  const failed=[...pending,...pair("error","wait_agent",{targets:["critic"]},{status:{critic:{errored:"failed"}}})];
  const release=step(failed);
  assert.equal(release.action.name,"close_agent");
  const closed=[...failed,release.action,{type:"function_call_output",call_id:release.action.call_id,output:'{"previous_status":"shutdown"}'}];
  const retry=send(api,body(closed));
  assert.equal(retry.call?.name,"spawn_agent");
  const twice=[...closed,retry.call,{type:"function_call_output",call_id:retry.call.call_id,output:'{"agent_id":"second"}'},
    ...pair("abort","close_agent",{target:"second"},{previous_status:"running"})];
  const local=send(api,body(twice),verdict);
  assert.ok(!local.call);
  assert.equal(local.ledger.pending().length,release.ledger.state.items.length);
  assert.ok(local.tr.deliveryGaps.length);
  const checked=send(api,body([...twice,...pair("fresh","exec_command",{cmd:"node --test"},"Exit code: 0")]),verdict);
  assert.ok(!checked.call);
  assert.deepEqual(checked.ledger.pending().map(r=>r.id),["R2"]);
  assert.equal(checked.ledger.state.items[0].by,"local");
});

test("a completed reviewer is released through the native tool and only unresolved findings get rechecked",()=>{
  const {api,body,pending,returned,step,verdict}=lifecycle("auto-close");
  const input=[...pending,...returned];
  const {action,ledger}=step(input);
  assert.equal(action.name,"close_agent");
  assert.equal(action.namespace,"multi_agent_v1");
  assert.deepEqual(JSON.parse(action.arguments),{target:"critic"});
  assert.equal(ledger.state.reviewer,"critic");
  assert.deepEqual(ledger.pending().map(x=>x.id),["R2"]);
  for(const stream of [false,true]) {
    let output="";
    api.sendLedgerWait({writeHead:()=>{},end:x=>{output+=x}},stream,action);
    const result=stream?JSON.parse(output.split("\n").find(x=>x.startsWith('data: {"type":"response.completed"')).slice(6)).response:JSON.parse(output);
    assert.deepEqual(result.output,[action]);
  }
  const done=[...input,action,{type:"function_call_output",call_id:action.call_id,output:JSON.stringify({previous_status:{completed:verdict}})}];
  const after=step(done);
  assert.equal(after.action,null);
  assert.equal(after.ledger.state.reviewer,undefined);
  assert.match(JSON.stringify(after.prepared.body.input.at(-1)),/released.*parse\.js/);
  assert.ok(!send(api,body(done)).call);
  const updated=[...done,...pair("fix","apply_patch",{input:"*** Update File: docs/guide.md"},"Success. Updated the following files:"),...pair("retest","run_js",{code:"return test()"},"passed 7 checks")];
  const next=send(api,body(updated));
  assert.equal(next.call.name,"spawn_agent");
  assert.match(JSON.parse(next.call.arguments).message,/exactly once each: R2$/);
});

test("resumed and revised tasks release a finished reviewer without trusting superseded results",()=>{
  for (const [k,t] of [["id","string"],["agent_id","string"],["ids","array"],["targets","array"]]) {
    const {pending,returned,step}=lifecycle("stale-"+k,k,t);
    const input=[...pending,...edit("after"),...returned];
    const {action,ledger}=step(input);
    assert.equal(action.name,"close_agent");
    assert.deepEqual(JSON.parse(action.arguments),{[k]:t==="string"?"critic":["critic"]});
    assert.equal(ledger.pending().length,ledger.state.items.length);
    assert.ok(!step(input,{tool_choice:"none"}).action);
    assert.ok(!step([...input,user("Стоп")]).action);
    assert.ok(!step([...input,user("Create a handoff summary for another LLM")]).action);
  }
});

test("timeouts, unrelated agents, shell output and rejected calls never confirm a close",()=>{
  const {api,pending,returned,step}=lifecycle("failed-close");
  const timeout=pair("slow","wait_agent",{targets:["critic"]},{timed_out:true,status:{}});
  const alien=pair("alien","wait_agent",{targets:["other"]},{status:{other:{completed:"R1 PASS irrelevant.js"}}});
  const spoof=pair("non-native","mcp__demo__wait_agent",{targets:["critic"]},{status:{critic:{completed:"R1 PASS wrong.js"}}});
  assert.equal(step([...pending,...timeout,...alien,...spoof]).action.name,"wait_agent");
  const resumed=[...pending,...returned,...edit("later"),...pair("echo","exec_command",{cmd:"echo close-reviewer"},"close-reviewer")];
  const {action}=step(resumed);
  assert.equal(action.name,"close_agent");
  const rejected=[...resumed,action,{type:"function_call_output",call_id:action.call_id,output:"tool call failed: temporarily unavailable"}];
  const result=step(rejected);
  assert.ok(!result.action);
  assert.equal(result.ledger.state.reviewer,"critic");
  const retry=step([...rejected,user("Продолжай")]);
  assert.equal(retry.action?.name,"close_agent");
  assert.equal(JSON.parse(retry.action.arguments).target,"critic");
  const closed=[...rejected,...pair("gone","close_agent",{target:"critic"},"agent with id critic not found")];
  assert.ok(!step(closed).ledger.state.reviewer);
  assert.ok(!api.completionProof(closed).includes("reviewer=critic"));
});

test("unknown close parameters leave control to the model",()=>{
  const {pending,returned,step}=lifecycle("unknown-close","handle");
  const result=step([...pending,...returned]);
  assert.ok(!result.action);
  assert.equal(result.ledger.state.reviewer,"critic");
});

test("restoring a saved review closes only its own reviewer and never closes a manually spawned worker",()=>{
  const {pending,returned,step}=lifecycle("persist-close");
  const input=[...pending,...returned];
  const {ledger,b}=step(input);
  const api=load();
  const again=make(input,"persist-close");
  again.tools=b.tools;
  api.trackRequirements(again);
  const prepared=api.prepareRequest(again);
  api.ledgerPolicy(again,prepared.body);
  const action=api.ledgerWait(again,prepared.maps);
  assert.equal(action.name,"close_agent");
  assert.equal(JSON.parse(action.arguments).target,ledger.state.reviewer);
  const manual=make([...input.slice(0,-4),...pair("manual","spawn_agent",{message:"check"},{agent_id:"critic"}),...returned],"manual-worker");
  manual.tools=b.tools;
  api.trackRequirements(manual);
  const other=api.prepareRequest(manual);
  api.ledgerPolicy(manual,other.body);
  assert.ok(!api.ledgerWait(manual,other.maps));
});

test("Markdown commands restore the correct task while preserving the original input",()=>{
  const api=load(),thread="md-restore";
  const first=restore(api,[rootBrief("синхронизацию"),...edit("resume-before")],thread).ledger;
  const aside=user("Исправь оформление.");
  for(const text of ["**Продолжи основное задание**  \n","### __Продолжи основное задание__ ###",
    "*Продолжи* **основное задание**!", "- **Resume the main task**", "***Resume the main task***",
    "1. _Finish my original task_", "**Продолжи задачу #"+first.state.key.slice(0,8)+"**"]) {
    const input=[aside,user(text)],before=structuredClone(input);
    const {ledger,prepared}=restore(api,input,thread);
    assert.equal(ledger?.state.key,first.state.key,text);
    assert.deepEqual(input,before);
    assert.deepEqual(ledger.state.updates,[]);
    assert.match(JSON.stringify(prepared.body.input.at(-1)),/REQUIREMENT REGISTER/);
  }
  for(const text of ["> **Продолжи основное задание**","\x60Продолжи основное задание\x60",
    "~~~md\nПродолжи основное задание\n~~~","~~Продолжи основное задание~~",
    "[Продолжи основное задание](example.md)","**Продолжи основное задание?**",
    "Пример: **Продолжи основное задание**","**Продолжи основное задание**\nСтоп"]) {
    assert.ok(!restore(api,[aside,user(text)],thread).ledger?.resume,text);
  }
});

test("Markdown follow-ups, limits and cancellations are scoped to user commands",()=>{
  const api=load(),thread="md-amend";
  const task=rootBrief("отчёты");
  const first=restore(api,[task,...edit("stored")],thread).ledger;
  const update="**И ещё** добавь \x60format_csv\x60 и **JSON**";
  const cmd=user("**Продолжи основное задание**, "+update);
  const a=restore(api,[cmd],thread);
  assert.equal(first.state.key,a.ledger.state.key);
  assert.deepEqual(a.ledger.state.updates,[update]);
  const b=restore(load(),[cmd,user("**Продолжай**"),user("- **Отмени пункт R2**")],thread);
  assert.equal(b.ledger.state.key,first.state.key);
  assert.equal(b.ledger.state.items[1].status,"cancelled");
  assert.equal(b.ledger.state.updates.length,2);
  assert.equal(restore(api,[task,user("## **Стоп**")],thread).ledger,undefined);
  assert.ok(!restore(api,[task,user("**И ещё** без **субагентов**")],thread).ledger.spawn);
  const limits=restore(api,[rootBrief("лимиты"),user("**Не коммить**")],"md-limits");
  assert.ok(limits.ledger.state.updates.includes("**Не коммить**"));
  assert.equal(restore(api,[user("**Только проверь** приложение\n- Добавь отчёт\n- Исправь график")],"md-audit").ledger,undefined);
});

test("Markdown briefs keep fenced examples and inline code intact across extraction and restart",()=>{
  const ticks="\x60\x60\x60";
  const example=[ticks+"\x60md","## Example","- **Resume the main task**",ticks,"## Another heading","1. Fake",ticks+"\x60"].join("\n");
  const sections=["**1. Загрузка**\n- Загрузи файл \x60a; B.js\x60\n"+example,"__2. Проверка__\n- Проверь результат\n~~~text\n- Cancel R1\n~~~"];
  const file=path.join(root,"attachments","md-id","spec.md");
  fs.mkdirSync(path.dirname(file),{recursive:true});
  fs.writeFileSync(file,sections.join("\n\n"));
  const spec={identity:"md-file",source:attached(file),home:root};
  const open=()=>new TaskLedger(root,"md-file").open(spec);
  const l=open();
  assert.deepEqual(l.state.items.map(r=>r.body),sections);
  assert.ok(l.state.items.every(r=>r.status==="open"));
  fs.unlinkSync(file);
  assert.equal(open().state.original,sections.join("\n\n"));
  assert.ok(open().audit().includes(example));
  const {extract}=require("../task_ledger");
  assert.equal(extract("## First\n"+example+"\n## Second\nTest").length,2);
  assert.equal(extract("**1.** Build\n**2.** Run\n**3.** Test").length,3);
  assert.deepEqual(extract("Исправь \x60a; B.js\x60, добавь тесты"),["Исправь \x60a; B.js\x60","добавь тесты"]);
});

test("long Markdown amendments retain code and stay with the selected task across compaction",()=>{
  const api=load(),thread="md-long";
  const first=restore(api,[rootBrief("синхронизацию")],thread).ledger;
  const update="## Дополнительно\n\n"+Array.from({length:15},(_,i)=>"- **Проверь** \x60column_"+i+"\x60").join("\n");
  const input=[user("**Продолжи основное задание**\n\n"+update)];
  const {ledger,b}=restore(api,input,thread);
  assert.equal(ledger.state.key,first.state.key);
  assert.deepEqual(ledger.state.updates,[update]);
  const cont=api.buildCompactionContinuity(b);
  cont.register={key:first.state.key,outline:ledger.outline()};
  const summary=api.buildCompactionRecoverySummary(b,cont);
  const resumed=restore(load(),[user(summary),user("**Продолжай**")],thread);
  assert.equal(resumed.ledger.state.key,first.state.key);
  assert.ok(resumed.ledger.audit().includes("\x60column_14\x60"));
  assert.deepEqual(resumed.ledger.state.updates,[update]);
});
