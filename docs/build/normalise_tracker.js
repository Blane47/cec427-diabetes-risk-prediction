// Rewrites project-tracker.html in exactly the format the live page uses when it saves itself.
// Run before every publish: node normalise_tracker.js <tracker.html>
const fs=require("fs"),f=process.argv[2],h=fs.readFileSync(f,"utf8").replace(/\r\n/g,"\n");
const get=r=>h.match(r)[1];
const css=get(/<style id="tracker-style">([\s\S]*?)<\/style>/),app=get(/<script id="tracker-app">([\s\S]*?)<\/script>/);
const st=JSON.parse(get(/id="tracker-state">([\s\S]*?)<\/script>/));
const HEAD_BITS=eval(app.match(/var HEAD_BITS = ([\s\S]*?);\n  var STASH_KEY/)[1]);
const json=JSON.stringify(st,null,1).replace(/</g,"\\u003c");
fs.writeFileSync(f,'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'+HEAD_BITS+'<style id="tracker-style">'+css+'</style></head><body><div id="app"></div><script type="application/json" id="tracker-state">'+json+'</script><script id="tracker-app">'+app+'</script></body></html>');
