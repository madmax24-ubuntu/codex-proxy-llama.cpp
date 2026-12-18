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
    "module.exports={completionProof,ledgers,trackRequirements,ledgerPolicy,ledgerDecision,prepareRequest,SseTranslator,buildCompactionContinuity,buildCompactionRecoverySummary}",filename);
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
