// simulate: load in edit mode, tick a task, Save, reload the saved page, tick another, Save
const fs=require("fs"),{execFileSync}=require("child_process"),S=process.argv[3];
const edge=["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe","C:/Program Files/Microsoft/Edge/Application/msedge.exe"].find(fs.existsSync);
const st=h=>JSON.parse(h.match(/id="tracker-state">([\s\S]*?)<\/script>/)[1]);
const T=h=>st(h).phases.flatMap(p=>p.tasks);
function round(h,id,n){
 const pre=`<script>window.claude={use:n=>Promise.resolve({publish:x=>{const p=document.createElement("pre");p.id="cap";p.textContent=btoa(unescape(encodeURIComponent(x)));document.body.append(p);return Promise.resolve()}})};
 window.onerror=m=>{document.title="ERR "+m}</script>`;
 const post=`<script>setTimeout(()=>{const c=document.querySelector('[data-task="${id}"]');if(c.disabled)document.title="ERR disabled";c.click();setTimeout(()=>document.querySelector('[data-act="save"]').click(),100)},300)</script>`;
 const f=S+"/st"+n+".html";fs.writeFileSync(f,h.replace('<head>',()=>'<head>'+pre).replace(/<\/body>\s*<\/html>\s*$/,()=>post+"</body></html>"));
 const d=execFileSync(edge,["--headless=new","--disable-gpu","--user-data-dir="+S+"/edgeprof","--virtual-time-budget=4000","--dump-dom","file:///"+f],{encoding:"utf8",maxBuffer:5e7,stdio:["ignore","pipe","ignore"]});
 const t=d.match(/<title>(.*?)<\/title>/)[1];const m=d.match(/<pre id="cap">(.*?)<\/pre>/);
 if(!m)throw Error("no save captured; title="+t);console.log("round",n,"title:",t);return Buffer.from(m[1],"base64").toString("utf8")}
const h0=fs.readFileSync(process.argv[2],"utf8"),open=T(h0).filter(t=>!t.done).map(t=>t.id);
const h1=round(h0,open[0],1),h2=round(h1,open[1],2);
for(const[h,l]of[[h0,"start"],[h1,"save1"],[h2,"save2"]])console.log(l,"rev",st(h).rev,"done",T(h).filter(t=>t.done).length,"log",st(h).log.length,"bytes",h.length);
const app=h=>h.match(/<script id="tracker-app">([\s\S]*?)<\/script>/)[1],css=h=>h.match(/<style id="tracker-style">([\s\S]*?)<\/style>/)[1];
console.log("ticked",open[0],T(h2).find(t=>t.id==open[0]).done,open[1],T(h2).find(t=>t.id==open[1]).done,"| code same",app(h0)===app(h2),"css same",css(h0)===css(h2));
