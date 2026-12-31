// Phone flow: upload, tap every landmark in the guided order, expect degrees and mm
const {chromium}=require('playwright'),assert=require('assert'),out=process.argv[2];
(async()=>{const b=await chromium.launch(),pg=await b.newPage({viewport:{width:390,height:844},hasTouch:true,isMobile:true}),errs=[];pg.on('pageerror',e=>errs.push(e.message));
await pg.goto('file://'+__dirname+'/index.html');await pg.waitForTimeout(400);
const png=await pg.evaluate(()=>{const c=document.createElement('canvas');c.width=1200;c.height=2300;const x=c.getContext('2d');x.fillStyle='#333';x.fillRect(0,0,1200,2300);return c.toDataURL().split(',')[1]});
await pg.setInputFiles('#file',{name:'a.png',mimeType:'image/png',buffer:Buffer.from(png,'base64')});await pg.waitForTimeout(300);
const bx=await pg.locator('#over').boundingBox(),fs=Math.min(bx.width/1200,(bx.height-72)/2300)*.98,F={s:fs,x:(bx.width-1200*fs)/2,y:72+(bx.height-72-2300*fs)/2};
const ks=Math.min(bx.width,bx.height)/(1840*.36),K={s:ks,x:bx.width/2-330*ks,y:bx.height/2-1140*ks};
const say=async l=>console.log(l,'|',(await pg.innerText('#guide')).split('\n')[0],'|',(await pg.innerText('#strip')).replace(/\s+/g,' '));
const tap=async(n,x,y,v)=>{await pg.touchscreen.tap(bx.x+x*v.s+v.x,bx.y+y*v.s+v.y);await pg.waitForTimeout(40);await say(n)};
await tap('H',330,220,F);await tap('A',330,2060,F);
for(const [n,x,y] of [['FM',322,1146],['FL',218,1154],['TM',360,1168],['TL',180,1172],['TO',333,1261],['TP',210,1219]])await tap(n,x,y,K);
if(process.argv[3]!=='old'){await tap('C1',600,1000,F);await tap('C2',600,1238,F);await pg.fill('#calmm','100');await say('mm')}
if(out)await pg.screenshot({path:out+'/6.png'});
assert.deepEqual(errs,[]);assert(/°.*mm 블록/s.test(await pg.innerText('#strip')),'no result');console.log('PASS');await b.close()})().catch(e=>{console.error(e.message);process.exit(1)});
