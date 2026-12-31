// Phone flow: upload, tap every landmark in the guided order, expect degrees and mm
const {chromium}=require('playwright'),assert=require('assert'),out=process.argv[2];
(async()=>{const b=await chromium.launch(),pg=await b.newPage({viewport:{width:390,height:844},hasTouch:true,isMobile:true}),errs=[];pg.on('pageerror',e=>errs.push(e.message));
await pg.goto('file://'+__dirname+'/index.html');await pg.waitForTimeout(400);
assert(/35 mm 아래/.test(await pg.innerText('#remind'))&&/35 mm 아래/.test(await pg.innerText('#guide')));if(out){await pg.screenshot({path:out+'/8.png'});await pg.locator('#remind').scrollIntoViewIfNeeded();await pg.screenshot({path:out+'/9.png'})}
const png=await pg.evaluate(()=>{const c=document.createElement('canvas');c.width=1200;c.height=2300;const x=c.getContext('2d');x.fillStyle='#333';x.fillRect(0,0,1200,2300);return c.toDataURL().split(',')[1]});
await pg.setInputFiles('#file',{name:'a.png',mimeType:'image/png',buffer:Buffer.from(png,'base64')});await pg.waitForTimeout(300);
const bx=await pg.locator('#over').boundingBox(),fs=Math.min(bx.width/1200,(bx.height-92)/2300)*.98,F={s:fs,x:(bx.width-1200*fs)/2,y:92+(bx.height-92-2300*fs)/2};
const ks=Math.min(bx.width,bx.height)/(1840*.36),K={s:ks,x:bx.width/2-330*ks,y:bx.height/2-1140*ks};
const say=async l=>console.log(l,'|',(await pg.innerText('#guide')).split('\n')[0],'|',(await pg.innerText('#strip')).replace(/\s+/g,' '));
const tap=async(n,x,y,v)=>{await pg.touchscreen.tap(bx.x+x*v.s+v.x,bx.y+y*v.s+v.y);await pg.waitForTimeout(40);await say(n)};
await tap('H',330,220,F);await tap('A',330,2060,F);
for(const [n,x,y] of [['FM',322,1146],['FL',218,1154],['TM',360,1168],['TL',180,1172],['TO',333,1261],['TP',210,1219]])await tap(n,x,y,K);
const px=Math.hypot(360-333,1168-1261),want=(2*Math.hypot(333-210,1261-1219)*35/px/1.1*Math.sin(+(await pg.innerText('#strip')).match(/([\d.]+)\s*°/)[1]*Math.PI/360));
const got=+(await pg.innerText('#strip')).match(/([\d.]+)\s*mm/)[1];console.log({px,got,want});assert(Math.abs(got-want)<.12);
const im=+(await pg.innerText('#strip')).match(/이미지상 ([\d.]+)/)[1];console.log('image',im,'real',got);assert(Math.abs(im/1.1-got)<.1);
await pg.fill('#mag','100');const g100=+(await pg.innerText('#strip')).match(/([\d.]+)\s*mm/)[1];assert(Math.abs(g100-im)<.01);await pg.fill('#mag','110');

// DFO alone: the 35 mm level is asked for as its own point
await pg.click('#ops [data-v=DFO]');await pg.click('#ft [data-v=lc]');await pg.click('#knee');
{const k2=Math.min(bx.width,bx.height)/(180.05*3.2),D={s:k2,x:bx.width/2-270*k2,y:bx.height/2-1170*k2};const b2=await pg.locator('#over').boundingBox();
for(const [n,x,y] of [['FO',208,1020],['FP',330,1060],['RS',333,1261]]){await pg.touchscreen.tap(b2.x+x*D.s+D.x,b2.y+y*D.s+D.y);await pg.waitForTimeout(40);await say(n)}}
assert(/mm 절제/.test(await pg.innerText('#strip')));await pg.click('#ops [data-v=HTO]');
// Lateral closing HTO: site is lateral, scale still comes from the medial 35 mm point already placed
await pg.click('#tt [data-v=lc]');{const b2=await pg.locator('#over').boundingBox(),k2=Math.min(b2.width,b2.height)/(180.05*3.2);await pg.click('#knee');for(const [n,x,y] of [['TO-lat',212,1255],['TP-med',330,1215]]){await pg.touchscreen.tap(b2.x+x*k2+b2.width/2-270*k2,b2.y+y*k2+b2.height/2-1170*k2);await pg.waitForTimeout(40);await say(n)}}
assert(/mm 절제/.test(await pg.innerText('#strip')));assert((await pg.innerText('#calmsg')).includes((35/px/1.1).toFixed(3)));
if(out)await pg.screenshot({path:out+'/6.png'});
assert.deepEqual(errs,[]);assert(/°.*mm (블록|절제)/s.test(await pg.innerText('#strip')),'no result');console.log('PASS');await b.close()})().catch(e=>{console.error(e.message);process.exit(1)});
