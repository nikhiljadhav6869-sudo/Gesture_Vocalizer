// Optional physical device smoke test. No recording is saved.
const {chromium}=require('playwright')
;(async()=>{
 const browser=await chromium.launch({channel:process.env.GV_BROWSER||'msedge',headless:true})
 try{
   const context=await browser.newContext({permissions:['camera']})
   const page=await context.newPage()
   await page.goto(process.env.GV_URL||'http://127.0.0.1:8765')
   await page.getByRole('button',{name:'Indian Sign Language (ISL)',exact:true}).click()
   await page.getByText(/Model ready ·/).waitFor()
   await page.getByRole('button',{name:'Start camera',exact:true}).click()
   try{await page.waitForFunction(()=>document.querySelector('.camera-panel video')?.readyState>=2||document.querySelector('.camera-panel .alert'),null,{timeout:12000})}catch{}
   const state=await page.evaluate(()=>{
     const video=document.querySelector('.camera-panel video')
     const track=video?.srcObject?.getVideoTracks()?.[0]
     return {live:!!track,dimensions:[video.videoWidth,video.videoHeight],trackState:track?.readyState,
       message:document.querySelector('.camera-panel .alert')?.textContent||null}
   })
   if(state.live){
      await page.getByRole('button',{name:'Stop camera',exact:true}).click()
      state.released=await page.evaluate(()=>document.querySelector('.camera-panel video').srcObject===null)
   }
   console.log(JSON.stringify(state))
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
