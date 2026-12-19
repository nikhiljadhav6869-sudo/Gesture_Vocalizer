// Run against a local build. Fixtures exercise asynchronous UI behavior deterministically.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const personalTest=process.argv.includes('--personal')
const recoveryTest=process.argv.includes('--recovery')
const modelTest=process.argv.includes('--models')
const root=personalTest?process.env.GV_PERSONAL_TEST_URL:process.env.GV_URL||'http://127.0.0.1:8765'
if(!root)throw Error('Run python -m tests.personal_browser to test in a temporary profile.')
;(async()=>{
 const browser=await chromium.launch({channel:process.env.GV_BROWSER||'msedge',headless:true,args:['--autoplay-policy=no-user-gesture-required']})
 try{
 const page=await browser.newPage({viewport:{width:1366,height:820}})
 const errors=[]
 page.on('pageerror',err=>errors.push(err.message))
 await page.addInitScript(()=>{
   window.fixture={calls:0,said:[],stopped:0,denied:false,canceled:0}
   Object.defineProperty(window,'speechSynthesis',{value:{getVoices:()=>[{voiceURI:'test-en',name:'Test English',lang:'en-US',localService:true}],addEventListener(){},removeEventListener(){},cancel(){window.fixture.canceled++},speak(u){window.fixture.said.push(u.text)}}})
   Object.defineProperty(window,'SpeechSynthesisUtterance',{value:class {constructor(text){this.text=text}}})
   Object.defineProperty(navigator.mediaDevices,'getUserMedia',{value:async()=>{
     window.fixture.calls++;if(window.fixture.denied)throw new DOMException('Denied','NotAllowedError')
     const c=document.createElement('canvas');c.width=320;c.height=240
     const ctx=c.getContext('2d');const draw=()=>{ctx.fillStyle='#999';ctx.fillRect(0,0,320,240)}
     draw();const s=c.captureStream(10);const timer=setInterval(draw,100)
     const track=s.getVideoTracks()[0],stop=track.stop.bind(track);track.stop=()=>{clearInterval(timer);window.fixture.stopped++;stop()}
     return s
   }})
 })
 let active=true,framed=true,unknown=false,late=false,blocked=false,unblock,idleFrames=0
 let overloaded=false,offset=0
 let stalledAction='',releaseStall
 let modelReady=true,modelVersion=1,predictionVersion=1,predictions=0
 const timingTest=process.argv.includes('--timing')
 const singleTest=process.argv.includes('--single')
 const windows=[]
 let busy=false
 const wait=new Promise(resolve=>{unblock=resolve})
 const ids={isl:'isl-fixture',asl:'asl-fixture'}
 await page.route('**/api/**',async route=>{
   const [,lang,action]=new URL(route.request().url()).pathname.split('/').slice(1)
   if(personalTest){
     if(action!=='frame')return route.continue()
     if(overloaded)return route.fulfill({status:429})
     const features=Array(95).fill(0);features[0]=2;features[1]=0.45+offset
     return route.fulfill({json:{features,signer:true,framed:true,hands:1,signing_hands:1,low_light:false}})
   }
   const id=ids[lang]
   let data
   if(action==='model')data={id:lang,name:lang,model_id:id+modelVersion,ready:modelReady,supported:modelReady?[id]:[],confirmations:2,reason:modelReady?null:'Missing models/'+lang+'/model.gv.'}
   if(action==='vocabulary')data=[{id,en:lang.toUpperCase()+' word',hi:'शब्द',practice:'Fixture'}]
   if(action==='gestures')data=[]
   if(action==='frame'){if(!active)idleFrames++;data={features:Array(95).fill(0),signer:framed,framed,hands:active?1:0,signing_hands:active?1:0,low_light:false}}
   if(timingTest&&action==='frame'&&busy)return route.fulfill({status:429})
   if(singleTest&&action==='frame')await new Promise(done=>setTimeout(done,550))
   if(action==='predict'){
     predictions++
     if(singleTest)windows.push(route.request().postDataJSON().frames.length)
     if(timingTest){
       windows.push(route.request().postDataJSON().frames.length)
       if(predictions===1||predictions===3)busy=true
     }
     if(!modelReady)return route.fulfill({status:503,json:{detail:'Missing models/'+lang+'/model.gv.'}})
     if(late&&lang==='isl'){blocked=true;await wait}
     data={label:unknown?null:id,model_id:id+predictionVersion}
   }
   if(stalledAction===action)await new Promise(resolve=>{releaseStall=resolve})
   await route.fulfill({json:data}).catch(()=>{})
 })
 await page.goto(root)
 await page.getByRole('heading',{name:'Which sign language will you use?'}).waitFor()
 assert.equal(await page.evaluate(()=>window.fixture.calls),0)
 if(process.env.GV_SCREENSHOT)await page.screenshot({path:process.env.GV_SCREENSHOT,fullPage:true})
 const select=lang=>page.getByRole('button',{name:(lang==='isl'?'Indian Sign Language (ISL)':'American Sign Language (ASL)'),exact:true}).click()
 if(singleTest){
   await select('asl')
   await page.getByText('Model ready · 1 isolated signs').waitFor()
   const click=name=>page.getByRole('button',{name,exact:true}).click()
   await click('Start camera')
   await page.getByText(/Tracking is slow/).waitFor()
   await click('Capture one sign')
   await page.getByText('Sign now.',{exact:true}).waitFor()
   await page.getByText(/Capture complete/).waitFor()
   await page.waitForFunction(()=>window.fixture.said.length===1)
   assert.deepEqual(windows,[3,4])
   await click('Capture one sign')
   await page.getByText(/Capture complete/).waitFor()
   await click('Stop camera')
   await page.waitForTimeout(1000)
   assert.equal(await page.evaluate(()=>window.fixture.said.length),1)
   assert.deepEqual(errors,[])
   console.log('PASS · two-second capture, slow inference, one caption and cancellation.')
   return
 }
 if(timingTest){
   await select('asl')
   await page.getByText('Model ready · 1 isolated signs').waitFor()
   await page.getByRole('button',{name:'Start camera',exact:true}).click()
   const slow=page.getByText(/Tracking is slow/)
   await slow.waitFor({timeout:6000})
   assert.deepEqual(windows,[3])
   assert.deepEqual(await page.evaluate(()=>window.fixture.said),[])
   busy=false
   await page.waitForFunction(()=>window.fixture.said.length===1)
   await slow.waitFor({timeout:6000})
   assert.deepEqual(windows,[3,3,4])
   busy=false
   await page.waitForTimeout(1200)
   assert.equal(await page.evaluate(()=>window.fixture.said.length),1)
   await page.getByRole('button',{name:'Stop camera',exact:true}).click()
   assert.deepEqual(errors,[])
   console.log('PASS · early evidence, busy tracker warning, reset on gaps and held-sign suppression.')
   return
 }
 if(modelTest){
   const button=name=>page.getByRole('button',{name,exact:true})
   for(const lang of ['isl','asl']){
     modelReady=false
     await select(lang)
     await page.getByText('Model unavailable',{exact:true}).waitFor()
     assert.ok((await page.getByRole('alert').innerText()).includes('models/'+lang+'/model.gv'))
     const before=predictions
     await button('Start camera').click()
     await page.getByText('Camera tracking is active. Choose an available recognition mode.').waitFor()
     assert.equal(predictions,before)
     await button('Stop camera').click()
     modelReady=true
     await button('Check again').click()
     await page.getByText('Model ready · 1 isolated signs').waitFor()
     unknown=true
     await button('Start camera').click()
     await page.getByText('Uncertain',{exact:true}).waitFor()
     modelReady=false
     await page.getByText('Model unavailable',{exact:true}).waitFor()
     await button('Start camera').waitFor()
     assert.equal(await page.locator('.transcript li').count(),0)
     modelReady=true
     await button('Check again').click()
     await page.getByText('Model ready · 1 isolated signs').waitFor()
     modelVersion++;predictionVersion=modelVersion
     unknown=false
     const said=await page.evaluate(()=>window.fixture.said.length)
     await button('Start camera').click()
     await page.getByRole('alert').filter({hasText:'recognition model changed'}).waitFor()
     assert.equal(await page.evaluate(()=>window.fixture.said.length),said)
     assert.equal(await page.locator('.transcript li').count(),0)
     await button('Start camera').click()
     await page.waitForFunction(n=>window.fixture.said.length===n+1,said)
     await button('Switch signing language').click()
   }
   assert.deepEqual(errors,[])
   console.log('PASS · both languages handle missing models at launch and during recognition, restore readiness, reject replaced-model results and recognize after restarting.')
   return
 }
 if(recoveryTest){
   await select('isl')
   const start=page.getByRole('button',{name:'Start camera',exact:true})
   const stop=page.getByRole('button',{name:'Stop camera',exact:true})
   for(const action of ['frame','predict']){
     stalledAction=action
     const previous=await page.evaluate(()=>({...window.fixture}))
     await start.click()
     await page.getByRole('alert').filter({hasText:'Camera processing timed out'}).waitFor({timeout:20000})
     assert.equal(await page.evaluate(()=>window.fixture.stopped),previous.stopped+1)
     assert.equal(await page.evaluate(()=>document.querySelector('video').srcObject),null)
     assert.equal(await page.evaluate(()=>window.fixture.said.length),previous.said.length)
     stalledAction=''
     unknown=true
     await start.click()
     releaseStall()
     await page.getByText('Uncertain',{exact:true}).waitFor()
     assert.equal(await page.evaluate(()=>window.fixture.said.length),previous.said.length)
     assert.equal(await page.locator('.transcript li').count(),previous.said.length)
     unknown=false
     await page.waitForFunction(n=>window.fixture.said.length===n+1,previous.said.length)
     await stop.click()
   }
   // Stopping by hand must cancel the watchdog for that session too.
   stalledAction='frame'
   await start.click()
   await page.waitForTimeout(300)
   await stop.click()
   stalledAction=''
   releaseStall()
   await page.waitForTimeout(15100)
   assert.equal(await page.getByRole('alert').count(),0)
   assert.deepEqual(errors,[])
   console.log('PASS · stalled frame and prediction release camera, retry works, old results stay silent and manual stop suppresses stale timeout.')
   return
 }
 if(personalTest){
   const button=name=>page.getByRole('button',{name,exact:true})
   const teacher=async()=>{await button('Personal gestures').click();await button('Start camera').click()}
   async function teach(name){
     await page.getByLabel('Spoken phrase').fill(name)
     for(let i=0;i<3;i++){
       offset+=0.008
       await page.getByRole('button',{name:/Record example/}).click()
       await page.getByText((i+1)+' of 3 examples').waitFor()
     }
     offset+=0.008
     await page.getByRole('button',{name:/Record fresh test/}).click()
   }
   await select('isl')
   await teacher()
   await page.getByLabel('Spoken phrase').fill('Bring water')
   overloaded=true
   await page.getByRole('button',{name:/Record example/}).click()
   await page.getByRole('status').filter({hasText:'Too few'}).waitFor({timeout:5000})
   overloaded=false
   await teach('Bring water')
   await button('Activate shortcut').click()
   await button('Edit Bring water').waitFor()
   await teach('Bring tea')
   await page.getByRole('status').filter({hasText:'too similar to your shortcut “Bring water”'}).waitFor()
   assert.equal(await button('Activate shortcut').count(),0)
   assert.equal(await page.locator('.shortcut-row').count(),1)
   await button('Edit Bring water').click()
   await page.locator('.shortcut-row').getByLabel('Phrase',{exact:true}).fill('Water please')
   await button('Save').click()
   await button('Edit Water please').waitFor()
   await button('Live recognition').click()
   assert.equal(await page.getByLabel('Recognition mode').inputValue(),'standard')
   await page.getByLabel('Recognition mode').selectOption('personal')
   await button('Start camera').click()
   await page.getByText('Water please',{exact:true}).first().waitFor()
   await page.waitForFunction(()=>window.fixture.said.includes('Water please'))
   await page.locator('.transcript li').getByText('Personal',{exact:true}).waitFor()
   await button('Switch signing language').click()
   await select('asl')
   await button('Personal gestures').click()
   await page.getByText('No personal shortcuts in this language yet.').waitFor()
   await button('Switch signing language').click()
   await select('isl')
   await button('Personal gestures').click()
   await button('Delete Water please').click()
   await page.getByText('No personal shortcuts in this language yet.').waitFor()
   assert.deepEqual(errors,[])
   console.log('PASS · capture timeout and retry, teach, reject overlapping shortcut, rename, personal caption and speech dispatch, language isolation and deletion with real local storage and synthetic tracking.')
   return
 }
 const initialChoice=page.getByRole('button',{name:'Indian Sign Language (ISL)',exact:true})
 await initialChoice.focus()
 await initialChoice.press('Enter')
 await page.getByText('Model ready · 1 isolated signs').waitFor()
 await page.evaluate(()=>window.fixture.denied=true)
 await page.getByRole('button',{name:'Start camera',exact:true}).click()
 await page.getByRole('alert').filter({hasText:'Camera access was denied'}).waitFor()
 await page.evaluate(()=>window.fixture.denied=false)
 unknown=true
 await page.getByRole('button',{name:'Start camera',exact:true}).click()
 await page.getByText('Uncertain',{exact:true}).waitFor()
 assert.equal(await page.locator('.transcript li').count(),0)
 unknown=false
 await page.waitForFunction(()=>window.fixture.said.length===1)
 await page.waitForTimeout(700)
 assert.equal(await page.locator('.transcript li').count(),1)
 async function releaseHands(){
   active=false;idleFrames=0
   for(let i=0;i<100&&idleFrames<7;i++)await page.waitForTimeout(100)
   assert.ok(idleFrames>=7,'camera processed rest interval')
   active=true
 }
 await releaseHands()
 await page.waitForFunction(()=>window.fixture.said.length===2)
 late=true;await releaseHands()
 for(let i=0;i<50&&!blocked;i++)await page.waitForTimeout(100)
 assert.ok(blocked,'ISL request in flight')
 const previousCancels=await page.evaluate(()=>window.fixture.canceled)
 await page.getByRole('button',{name:'Switch signing language'}).click()
 await select('asl')
 unblock();await page.waitForTimeout(300)
 assert.equal(await page.locator('.transcript li').count(),0)
 assert.equal(await page.evaluate(()=>window.fixture.said.length),2)
 assert.ok(await page.evaluate(()=>window.fixture.canceled)>previousCancels)
 assert.equal(await page.evaluate(()=>window.fixture.stopped),1)
 await page.getByRole('button',{name:'Start camera',exact:true}).click()
 await page.waitForFunction(()=>window.fixture.said.at(-1)==='ASL word')
 await page.getByRole('button',{name:'Mute speech'}).click()
 await page.getByLabel('Spoken language').selectOption('hi')
 assert.ok(await page.getByLabel('Device voice').isDisabled())
 await page.getByRole('button',{name:'Clear transcript'}).click()
 assert.equal(await page.locator('.transcript li').count(),0)
 await page.getByRole('button',{name:'Sign library',exact:true}).click()
 await page.getByRole('textbox',{name:'Search sign library'}).fill('missing')
 await page.getByText('No matching signs in this language.').waitFor()
 await page.getByRole('button',{name:'Switch signing language'}).click()
 await select('isl')
 assert.equal(await page.getByLabel('Spoken language').inputValue(),'hi')
 assert.equal(await page.getByRole('button',{name:'Unmute speech'}).getAttribute('aria-pressed'),'true')
 await page.getByRole('button',{name:'Webcam check',exact:true}).click()
 const begin=page.getByRole('button',{name:'Begin trial'})
 assert.ok(await begin.isDisabled())
 const results=page.locator('.trial-table tbody tr')
 active=false
 await page.getByRole('button',{name:'Start camera'}).click()
 await begin.click()
 await page.getByRole('button',{name:'Stop camera'}).click()
 assert.equal(await results.count(),0)
 assert.ok(await begin.isDisabled())
 await page.getByRole('button',{name:'Start camera'}).click()
 async function trial(index,expected){
   await begin.click()
   await results.nth(index).getByText(expected,{exact:true}).waitFor({timeout:10000})
 }
 framed=false
 await trial(0,'Insufficient tracking')
 framed=true
 await trial(1,'Correct rejection')
 active=true
 await trial(2,'Matched')
 unknown=true
 await trial(3,'Correct rejection')
 await page.getByRole('heading',{name:'Check complete'}).waitFor()
 const pendingDownload=page.waitForEvent('download')
 await page.getByRole('button',{name:'Download results'}).click()
 const report=JSON.parse(fs.readFileSync(await (await pendingDownload).path(),'utf8'))
 assert.equal(report.completed,true)
 assert.equal(report.language,'isl')
 assert.equal(report.scored_trials,3)
 assert.equal(report.trials.length,4)
 const [untracked,rest,sign,other]=report.trials
 assert.equal(untracked.scored,false)
 assert.equal(rest.predictions,0)
 assert.ok(other.predictions>0)
 assert.deepEqual(sign.prediction_model_ids,[sign.model_id])
 assert.equal(sign.confirmations.length,1)
 assert.equal(sign.confirmations[0].caption,'ISL word')
 assert.ok(sign.confirmations[0].prompt_to_confirmation_ms<=report.trial_window_ms)
 assert.ok(sign.confirmations[0].final_frame_to_confirmation_ms<=sign.confirmations[0].prompt_to_confirmation_ms)
 assert.ok(!/features|landmarks|data:image|deviceId/.test(JSON.stringify(report)))
 await page.setViewportSize({width:390,height:844})
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'webcam check fits mobile viewport')
 await page.getByRole('button',{name:'New check'}).click()
 assert.equal(await results.count(),0)
 unknown=false
 await trial(0,'False activation')
 await page.getByRole('button',{name:'Switch signing language'}).click()
 await select('asl')
 await page.getByRole('button',{name:'Webcam check',exact:true}).click()
 assert.equal(await results.count(),0)
 assert.ok(await begin.isDisabled())
 await page.reload()
 await page.getByRole('heading',{name:'Which sign language will you use?'}).waitFor()
 await page.setViewportSize({width:390,height:844})
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 assert.deepEqual(errors,[])
 console.log('PASS · guided check, interruption, empty frame retry, matched sign, rest and unfamiliar movement, false activation, language reset, mobile and JSON download.')
 console.log('PASS · launch, no early camera, denial, uncertain, held sign, repeat, in-flight switch, speech dispatch, mute, clear, library, release, mobile width and relaunch (mocked media/inference/voices).')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
