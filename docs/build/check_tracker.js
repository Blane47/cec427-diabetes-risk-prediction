const fs=require("fs"),h=fs.readFileSync(process.argv[2],"utf8");
const s=JSON.parse(h.match(/id="tracker-state">([\s\S]*?)<\/script>/)[1]);const t=s.phases.flatMap(p=>p.tasks);
console.log("rev",s.rev,t.length,"tasks,",t.filter(x=>x.done).length,"done,",s.log.length,"log");
new Function(h.match(/<script id="tracker-app">([\s\S]*?)<\/script>/)[1]);console.log("script parses");
fs.writeFileSync(process.argv[3],"<!doctype html><html><head><meta charset=utf-8></head><body style='margin:0'>"+h+"<style>section.block:not(#outcomes),header,nav,.hero,footer{display:none!important}</style></body></html>");
