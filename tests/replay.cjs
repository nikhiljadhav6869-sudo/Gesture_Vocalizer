// Uses the real local frame, prediction, vocabulary and model APIs, with a replayed webcam.
const {chromium}=require('playwright')
const fs=require('node:fs')
const assert=require('node:assert/strict')
const args=process.argv.slice(2)
const appleControls=args.includes('--apple-controls')
const webcamCheck=args.includes('--webcam-check')
const langs=args.filter(arg=>arg!=='--apple-controls'&&arg!=='--webcam-check')
;(async()=>{
 const browser=await chromium.launch({channel:process.env.GV_BROWSER||'msedge',headless:true,args:['--autoplay-policy=no-user-gesture-required']})
 try{
 const page=await browser.newPage()
 let predictions=0
 page.on('response',response=>{if(response.ok()&&response.url().endsWith('/predict'))predictions++})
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
   for(const clip of items){
     file=clip.path
     predictions=0
     await page.evaluate(()=>{window.audioEvents=[]})
     await page.getByRole('button',{name:'Start camera',exact:true}).click()
     let metric
     if(clip.label===null){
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
     results.push({language:lang,expected:clip.label,source:clip.source,...metric})
     if(await page.getByRole('button',{name:'Stop camera',exact:true}).count())await page.getByRole('button',{name:'Stop camera',exact:true}).click()
     await page.evaluate(()=>window.srcVideo?.pause())
     const clear=page.getByRole('button',{name:'Clear transcript'})
     if(await clear.isEnabled())await clear.click()
   }
   await page.getByRole('button',{name:'Switch signing language'}).click()
 }
 if(langs.length){
   console.log(JSON.stringify(results,null,2))
   fs.writeFileSync('.local/replays/browser-'+langs.join('-')+'.json',JSON.stringify(results,null,2))
 }
 for(const lang of langs){
   const response=await page.request.get((process.env.GV_URL||'http://127.0.0.1:8765')+'/api/'+lang+'/model')
   const model=await response.json()
   for(const id of model.supported){
     const result=results.find(r=>r.language===lang&&r.expected===id)
     if(result?.caption?.toLowerCase()!==id.replaceAll('-',' ')||(result.voices&&!result.audio?.includes('start'))){
       console.error('Replay check failed for '+lang+' '+id)
       process.exitCode=1
     }
   }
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
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
