// node render.cjs scenes width height samples quality outdir shot:seconds ... or shot:first-last/step (24 frames/s)
// node render.cjs chip,lens 1920 1080 10 .95 results/film/frames design:0-228/1 pulse:0-228/1 lens:0-228/1 end:0-84/1
const {chromium}=require('@playwright/test'),http=require('http'),fs=require('fs'),path=require('path');
const [which,W,H,N,q,dir,...jobs]=process.argv.slice(2);const here=__dirname,repo=path.resolve(here,'../../..');
const locate=u=>u.startsWith('/data/')?path.join(repo,'results/film',u):u.startsWith('/node_modules/')?path.join(repo,u):path.join(here,u);
const mime={'.js':'text/javascript','.html':'text/html','.css':'text/css','.json':'application/json','.woff2':'font/woff2'};
const srv=http.createServer((r,s)=>{const f=locate(path.posix.normalize(decodeURIComponent(r.url.split('?')[0])));fs.readFile(f,(e,d)=>{if(e){s.writeHead(404);s.end();return}s.writeHead(200,{'content-type':mime[path.extname(f)]||'application/octet-stream'});s.end(d)})});
srv.listen(0,async()=>{const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});const p=await b.newPage();
 p.on('console',m=>{const t=m.text();if(!/GPU stall|favicon/.test(t))console.log('page:',t.slice(0,600))});p.on('pageerror',e=>console.log('ERR',e.message));
 await p.goto(`http://127.0.0.1:${srv.address().port}/index.html`);await p.waitForFunction('window.ready');await p.evaluate(w=>window.load(w),which);
 fs.mkdirSync(dir,{recursive:true});const list=[];
 for(const j of jobs){const [s,r]=j.split(':');const m=r.match(/^(\d+)-(\d+)\/(\d+)$/);if(m)for(let i=+m[1];i<+m[2];i+=+m[3])list.push([s,i/24,`${s}_${String(i).padStart(4,'0')}.jpg`]);else list.push([s,+r,`${s}_${r}.jpg`])}
 for(const [s,t,f] of list){const o=path.join(dir,f);if(fs.existsSync(o)&&process.env.SKIP)continue;const t0=Date.now();const u=await p.evaluate(a=>window.renderFrame(...a),[s,t,+N,+W,+H,+q]);fs.writeFileSync(o+'.tmp',Buffer.from(u.split(',')[1],'base64'));fs.renameSync(o+'.tmp',o);console.log(f,Date.now()-t0,'ms')}
 await b.close();srv.close()});
