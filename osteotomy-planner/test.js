// node test.js : geometry checks + a real click-through in Chromium
const {chromium}=require('playwright'),assert=require('assert'),out=process.argv[2];
(async()=>{const b=await chromium.launch(),errs=[];
const pg=await b.newPage({viewport:{width:1280,height:860}});pg.on('pageerror',e=>errs.push(e.message));
await pg.goto('file://'+__dirname+'/index.html');await pg.waitForTimeout(400);
const r=await pg.evaluate(()=>{const C=Core,out={n:0,maxWbl:0,maxId:0,maxDeg:0,gap:0,bad:[]};let sd=7;const rnd=(a,b)=>{sd=(sd*16807)%2147483647;return a+(b-a)*sd/2147483647};
for(let i=0;i<4000;i++){const m=i%2?1:-1,X=(x,y)=>({x:500+m*x,y}),j=()=>rnd(-6,6),kx=rnd(-70,70);
 // +x = lateral
 const p={H:X(0,200),A:X(rnd(-20,20),2050),FM:X(kx-50,1150+j()),FL:X(kx+50,1150+j()),TM:X(kx-90,1170+j()),TL:X(kx+90,1170+j())};
 const w=C.measure(p),t=rnd(35,70),v=t>w.wbl?1:-1,open=rnd(0,1)>.5,k=v>0?(open?'mo':'lc'):(open?'lo':'mc'),s=C.T[k].side==='l'?1:-1;
 p.TO=X(kx+s*65,1265);p.TP=X(kx-s*60,1220);p.FO=X(kx+s*62,1020);p.FP=X(kx-s*60,1060);
 out.maxId=Math.max(out.maxId,Math.abs(w.varus-(w.ldfa-w.mpta+w.jlca)));
 for(const op of['HTO','DFO','DLO']){const q=C.plan(p,{op,tt:k,ft:k,target:t,mm:.42,fmode:'deg',fval:1,jadj:false});if(q.err){if(op!=='DLO')out.bad.push(op+q.err);continue}out.n++;
  out.maxWbl=Math.max(out.maxWbl,Math.abs(q.post.wbl-t));
  // correction angle must equal the change of the bone angle at its own joint within hinge-offset effect, and total close to HKA change
  out.maxDeg=Math.max(out.maxDeg,Math.abs((w.varus-q.post.varus)-q.bones.reduce((a,b)=>a+b.deg,0)));
  for(const b of q.bones){const O=C.rot(b.O,b.P,b.phi);out.gap=Math.max(out.gap,Math.abs(C.len(C.sub(O,b.O))*.42-b.mm))}}}
 return out});
console.log(r);assert(r.n>8000&&!r.bad.length&&r.maxWbl<1e-6&&r.maxId<1e-6&&r.gap<1e-9&&r.maxDeg<2);
// JLCA: final angle = raw - (JLCA-2)/2 for HTO only
const j=await pg.evaluate(()=>{const p={H:{x:330,y:200},A:{x:330,y:2050},FM:{x:320,y:1146},FL:{x:220,y:1140},TM:{x:360,y:1164},TL:{x:180,y:1176},TO:{x:333,y:1261},TP:{x:210,y:1219},FO:{x:208,y:1020},FP:{x:330,y:1060}},o={op:'HTO',tt:'mo',ft:'lc',target:62,mm:.42,fmode:'deg',fval:2},a=Core.plan(p,{...o,jadj:false}),b=Core.plan(p,{...o,jadj:true}),d=Core.plan(p,{...o,op:'DLO',jadj:true});return{J:a.pre.jlca,off:a.bones[0].deg,on:b.bones[0].deg,mm:[a.bones[0].mm,b.bones[0].mm],raw:b.raw.deg,dlo:d.raw}});
console.log(j);assert(j.J>2&&Math.abs(j.off-j.on-(j.J-2)/2)<1e-9&&j.raw===j.off&&j.mm[1]<j.mm[0]&&j.dlo===null);
const strip=()=>pg.innerText('#strip'),shot=n=>out&&pg.screenshot({path:`${out}/${n}.png`});
console.log('sample HTO |',(await strip()).replace(/\s+/g,' '));await shot('1');
await pg.click('#knee');await pg.click('#sim');await shot('2');await pg.click('#sim');
for(const [op,sel] of [['DFO','#ft'],['DLO','#tt']])for(const t of ['mo','mc','lo','lc']){await pg.click(`#ops [data-v=${op}]`);if(op==='DLO')await pg.click('#ft [data-v=lc]');await pg.click(`${sel} [data-v=${t}]`);console.log(op,t,'|',(await strip()).replace(/\s+/g,' '),'| target',await pg.inputValue('#target'))}
await pg.click('#tt [data-v=mo]');await pg.click('#knee');await pg.click('#sim');await shot('3');await pg.click('#sim');
// Upload + click every landmark; compare with the sample's own result
await pg.click('#ops [data-v=HTO]');const want=(await strip()).replace(/\s+/g,' ');
const png=await pg.evaluate(()=>{const c=document.createElement('canvas');c.width=1200;c.height=2300;const x=c.getContext('2d');x.fillStyle='#333';x.fillRect(0,0,1200,2300);return c.toDataURL('image/png').split(',')[1]});
await pg.setInputFiles('#file',{name:'a.png',mimeType:'image/png',buffer:Buffer.from(png,'base64')});await pg.waitForTimeout(300);
console.log('after upload |',await strip(),'|',(await pg.innerText('#guide')).replace(/\n/g,' '));
const box=await pg.locator('#over').boundingBox(),fs=Math.min(box.width/1200,box.height/2300)*.98,V={s:fs,x:(box.width-1200*fs)/2,y:(box.height-2300*fs)/2};
const tap=async(x,y,v=V)=>{await pg.mouse.click(box.x+x*v.s+v.x,box.y+y*v.s+v.y)};
await tap(330,220);await tap(330,2060);
const span=1840*.36,ks=Math.min(box.width,box.height)/span,K={s:ks,x:box.width/2-330*ks,y:box.height/2-1140*ks};
for(const [x,y] of [[322,1146],[218,1154],[360,1168],[180,1172],[333,1261],[210,1219]])await tap(x,y,K);
await pg.selectOption('#calmode','ruler');await pg.fill('#target','62.5');console.log('no scale |',(await strip()).replace(/\s+/g,' '));
await pg.fill('#calmm','100');await pg.click('#calbtn');await pg.click('#fit');await tap(600,1000);await tap(600,1238);
console.log('clicked |',(await strip()).replace(/\s+/g,' '),'| sample was',want);await shot('4');
assert(/mm 블록/.test(await strip()));
await pg.click('#tt [data-v=lo]');console.log('site cleared |',await strip());
const m=await b.newPage({viewport:{width:390,height:844},hasTouch:true,isMobile:true});m.on('pageerror',e=>errs.push(e.message));await m.goto('file://'+__dirname+'/index.html');await m.waitForTimeout(400);
assert(await m.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));if(out)await m.screenshot({path:out+'/5.png'});
assert.deepEqual(errs,[]);console.log('PASS');await b.close()})().catch(e=>{console.error(e);process.exit(1)});
