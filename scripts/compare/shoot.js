const {chromium}=require('playwright'),fs=require('fs'),http=require('http'),path=require('path');
(async()=>{const srv=http.createServer((q,r)=>{const f=path.join(__dirname,decodeURIComponent(q.url.split('?')[0]));
 fs.readFile(f,(e,d)=>{r.writeHead(e?404:200,{'content-type':f.endsWith('.js')?'text/javascript':'text/html'});r.end(d)})}).listen(8765);
 const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
 const p=await b.newPage();p.on('console',m=>console.log(m.text()));p.on('pageerror',e=>console.log(e.message));
 await p.goto('http://localhost:8765/scene.html');await p.waitForFunction('window.ready',null,{timeout:60000});
 if(process.argv[2]==='--export'){fs.writeFileSync(process.argv[3],JSON.stringify(await p.evaluate(()=>window.exportRoom())));
  await b.close();srv.close();return;}
 const jobs=JSON.parse(fs.readFileSync(process.argv[2]));
 for(const j of jobs){const u=await p.evaluate(j=>window.shot(j.pos,j.mat),j);fs.writeFileSync(j.out,Buffer.from(u.split(',')[1],'base64'));}
 console.log('shot',jobs.length);await b.close();srv.close();})();
