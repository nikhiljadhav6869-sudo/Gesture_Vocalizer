// Uses the real local frame, prediction, vocabulary and model APIs, with a replayed webcam.
const {chromium}=require('playwright')
const fs=require('node:fs')
const assert=require('node:assert/strict')
const args=process.argv.slice(2)
const appleControls=args.includes('--apple-controls')
const webcamCheck=args.includes('--webcam-check')
const glove=args.includes('--glove')
const capture=args.includes('--capture')
const langs=args.filter(arg=>!['--apple-controls','--webcam-check','--glove','--capture'].includes(arg))
if(glove&&!langs.length)throw Error('Specify a language for --glove, e.g. isl asl --glove')
;(async()=>{
 const browser=await chromium.launch({channel:process.env.GV_BROWSER||'msedge',headless:true,args:['--autoplay-policy=no-user-gesture-required']})
 try{
 const page=await browser.newPage()
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 if(glove)await page.addInitScript(()=>{
   // Only the serial device is simulated. Use the installed models and normal caption path.
   const device=window.replayBoard={messages:[],open:false}
   Object.defineProperty(navigator,'serial',{value:{async requestPort(){
     let timer,rx
     return {
       readable:new ReadableStream({start(c){rx=c},cancel(){clearInterval(timer)}}),
       writable:new WritableStream({write(bytes){
         const line=new TextDecoder().decode(bytes)
         const match=/^GV1\t([1-9]\d{0,8})\t(ASL|ISL)\t0\t([ -~]{1,100})\n$/.exec(line)
         if(!match)throw Error('Invalid board caption')
         device.messages.push({language:match[2],caption:match[3],ms:Math.round(performance.now()-window.videoStart)})
         rx.enqueue(new TextEncoder().encode(JSON.stringify({gv:1,ack:Number(match[1])})+'\n'))
       }}),
       async open({baudRate}){
         if(baudRate!==115200||device.open)throw Error('Unexpected serial session')
         device.open=true
         const data=new TextEncoder().encode('{"gv":1,"flex":[900,900,900,900,900],"imu":null,"oled":true}\n')
         timer=setInterval(()=>rx.enqueue(data),100)
       },
       async close(){clearInterval(timer);device.open=false}
     }
   }}})
 })
 let predictions=0,frames=0
 page.on('response',response=>{
   if(response.ok()&&response.url().endsWith('/predict'))predictions++
   if(response.ok()&&response.url().endsWith('/frame'))frames++
 })
 await page.addInitScript(()=>{
   window.audioEvents=[]
   if(window.speechSynthesis){
     const speak=speechSynthesis.speak.bind(speechSynthesis)
     speechSynthesis.speak=u=>{window.audioEvents.push('dispatch '+u.text);u.addEventListener('start',()=>window.audioEvents.push('start'));u.addEventListener('end',()=>window.audioEvents.push('end'));u.addEventListener('error',e=>window.audioEvents.push(e.error));speak(u)}
   }
   Object.defineProperty(navigator.mediaDevices,'getUserMedia',{value:async()=>{
     const src=document.createElement('video');src.muted=true;src.loop=true;src.playsInline=true;src.src='/test-replay.webm'
     await src.play();window.videoStart=performance.now()
     const media=src.captureStream()
     media.getVideoTracks()[0].addEventListener('ended',()=>src.pause())
     window.srcVideo=src
     return media
   }})
 })
 let file
 await page.route('**/test-replay.webm',route=>route.fulfill({path:file,contentType:'video/webm'}))
 await page.goto(process.env.GV_URL||'http://127.0.0.1:8765')
 const results=[]
 for(const lang of langs){
   const items=JSON.parse(fs.readFileSync('.local/replays/'+lang+'.json','utf8'))
   if(lang==='asl'&&appleControls)items.push(...JSON.parse(fs.readFileSync('.local/replays/apple-controls.json','utf8')))
   const name=(lang==='asl'?'American':'Indian')+' Sign Language ('+lang.toUpperCase()+')'
   await page.getByRole('button',{name,exact:true}).click()
   await page.getByText(/Model ready ·/).waitFor()
   if(glove){
     if(lang==='asl'&&appleControls)assert.equal(items.filter(c=>c.label===null).length,5)
     await page.getByRole('button',{name:'Connect hardware',exact:true}).click()
     await page.getByText('Connected',{exact:true}).waitFor()
   }
   for(const clip of items){
     file=clip.path
     predictions=frames=0
     await page.evaluate(()=>{window.audioEvents=[];if(window.replayBoard)window.replayBoard.messages=[]})
     await page.getByRole('button',{name:'Start camera',exact:true}).click()
     let metric
     if(capture){
       const button=page.getByRole('button',{name:'Capture one sign',exact:true})
       await button.waitFor()
       await button.evaluate(el=>{
         window.srcVideo.currentTime=0
         window.videoStart=performance.now()
         el.click()
       })
       await page.getByText('Sign now.',{exact:true}).waitFor()
       await button.waitFor({timeout:90000})
       metric=await page.evaluate(()=>({
         caption:document.querySelector('.caption-text:not(.empty)')?.textContent??null,
         voices:speechSynthesis.getVoices().filter(x=>x.localService&&x.lang.startsWith('en')).length,
         hint:document.querySelector('.camera-hint')?.textContent
       }))
       if(metric.caption&&metric.voices)await page.waitForFunction(()=>window.audioEvents.includes('start'),null,{timeout:5000}).catch(()=>{})
       metric.audio=await page.evaluate(()=>window.audioEvents)
       if(clip.label===null&&(metric.caption||metric.audio.length||!predictions))process.exitCode=1
     }else if(clip.label===null){
       await page.getByRole('button',{name:'Stop camera',exact:true}).waitFor()
       const duration=await page.evaluate(()=>window.srcVideo.duration)
       if(!Number.isFinite(duration)||duration<=0)throw Error('Control duration unavailable')
       await page.waitForTimeout(Math.ceil(2*duration*1000)+500)
       metric=await page.evaluate(()=>({caption:document.querySelector('.caption-text:not(.empty)')?.textContent??null,audio:window.audioEvents}))
       metric.predictions=predictions
       if(metric.caption||metric.audio.length||predictions===0)process.exitCode=1
     }else try{await page.waitForFunction(()=>document.querySelector('.caption-text:not(.empty)'),null,{timeout:18000})
       metric=await page.evaluate(()=>({caption:document.querySelector('.caption-text').textContent,ms:Math.round(performance.now()-window.videoStart),voices:speechSynthesis.getVoices().filter(x=>x.localService&&x.lang.startsWith('en')).length}))
       if(metric.voices){
         await page.waitForFunction(()=>window.audioEvents.includes('start'),null,{timeout:5000}).catch(()=>{})
       }
       metric.audio=await page.evaluate(()=>window.audioEvents)
     }catch(e){metric={caption:null,state:await page.locator('.camera-controls').innerText(),error:await page.locator('.alert').allTextContents()}}
     if(await page.getByRole('button',{name:'Stop camera',exact:true}).count())await page.getByRole('button',{name:'Stop camera',exact:true}).click()
     await page.evaluate(()=>window.srcVideo?.pause())
     if(glove){
       if(metric.caption)await page.getByText('Board acknowledged the message.',{exact:true}).waitFor({timeout:2500}).catch(()=>{})
       metric.simulatedBoard=await page.evaluate(()=>window.replayBoard.messages)
       const expected=clip.label?.replaceAll('-',' ')??null
       metric.frames=frames
       metric.predictions=predictions
       metric.elapsedMs=await page.evaluate(()=>Math.round(performance.now()-window.videoStart))
       metric.recognitionCheck=predictions>0 && (metric.caption?.toLowerCase()??null)===expected
       const connected=await page.getByText('Connected',{exact:true}).isVisible()
       const sent=metric.simulatedBoard
       if(!connected)metric.boardStatus='disconnected'
       else if(!metric.caption)metric.boardStatus=sent.length?'unexpected output':'silent'
       else if(sent.length===1 && sent[0].language===lang.toUpperCase() &&
         sent[0].caption===metric.caption && await page.getByText('Board acknowledged the message.',{exact:true}).isVisible()){
         metric.boardStatus='acknowledged'
       }else metric.boardStatus='delivery failed'
       if(!metric.recognitionCheck || !['acknowledged','silent'].includes(metric.boardStatus)){
         console.error('Replay mismatch',lang,clip.label,{caption:metric.caption,board:metric.boardStatus,frames,predictions})
         process.exitCode=1
       }
     }
     results.push({language:lang,expected:clip.label,source:clip.source,...metric})
     const clear=page.getByRole('button',{name:'Clear transcript'})
     if(await clear.isEnabled())await clear.click()
   }
   await page.getByRole('button',{name:'Switch signing language'}).click()
   if(glove)await page.waitForFunction(()=>!window.replayBoard.open)
 }
 for(const lang of langs){
   const response=await page.request.get((process.env.GV_URL||'http://127.0.0.1:8765')+'/api/'+lang+'/model')
   const model=await response.json()
   if(glove){
     assert.ok(model.ready && model.model_id && model.supported.length)
     for(const item of results.filter(r=>r.language===lang))item.modelId=model.model_id
   }
   for(const id of model.supported){
     const result=results.find(r=>r.language===lang&&r.expected===id)
     if(result?.caption?.toLowerCase()!==id.replaceAll('-',' ')||(result.voices&&!result.audio?.includes('start'))){
       console.error('Replay check failed for '+lang+' '+id)
       process.exitCode=1
     }
   }
 }
 if(langs.length){
   console.log(JSON.stringify(results,null,2))
   const stem='.local/replays/browser-'+langs.join('-')+(glove?'-glove':'')+(capture?'-capture':'')
   const report=JSON.stringify(results,null,2)
   if(glove)fs.writeFileSync(stem+'-'+Date.now()+'.json',report,{flag:'wx'})
   fs.writeFileSync(stem+'.json',report)
 }
 if(webcamCheck){
   file=JSON.parse(fs.readFileSync('.local/replays/asl.json','utf8')).find(item=>item.label==='book').path
   await page.getByRole('button',{name:'American Sign Language (ASL)',exact:true}).click()
   await page.getByRole('button',{name:'Webcam check',exact:true}).click()
   await page.getByRole('button',{name:'Start camera'}).click()
   for(let i=0;i<5;i++)await page.waitForResponse(r=>r.ok()&&r.url().endsWith('/frame'))
   for(const [row,prompt,outcome] of [[0,'Rest your hands','False activation'],[1,'Book','Matched']]){
     await page.getByRole('heading',{name:prompt,exact:true}).waitFor()
     await page.getByRole('button',{name:'Begin trial'}).click()
     try{
       await page.locator('.trial-table tbody tr').nth(row).getByText(outcome,{exact:true}).waitFor({timeout:9000})
     }catch(error){
       console.error(JSON.stringify({prompt,results:await page.locator('.trial-table').allTextContents(),
         alerts:await page.getByRole('alert').allTextContents(),camera:await page.locator('.camera-controls').innerText(),predictions}))
       throw error
     }
   }
   const download=page.waitForEvent('download')
   await page.getByRole('button',{name:'Download results'}).click()
   const report=JSON.parse(fs.readFileSync(await (await download).path(),'utf8'))
   assert.equal(report.completed,false)
   assert.equal(report.scored_trials,2)
   for(const trial of report.trials){
     assert.deepEqual(trial.prediction_model_ids,[trial.model_id])
     assert.equal(trial.confirmations[0].id,'book')
   }
   fs.writeFileSync('.local/replays/webcam-check-asl-book.json',JSON.stringify(report,null,2))
   await page.getByRole('button',{name:'Stop camera'}).click()
   console.log('PASS · prerecorded ASL Book produced a false activation on the rest prompt and a match on the Book prompt through the local recognizer.')
 }
 assert.deepEqual(errors,[])
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
