// Hardware-free integration checks. These streams do not measure recognition accuracy.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const url=process.env.GV_URL||'http://127.0.0.1:8765'
;(async()=>{
  const browser=await chromium.launch({channel:process.env.GV_BROWSER||'msedge',headless:true})
  try{
    const page=await browser.newPage({viewport:{width:1300,height:900}})
    page.setDefaultTimeout(9000)
    const errors=[]
    page.on('pageerror',e=>errors.push(e.message))
    await page.addInitScript(()=>{
      const f=window.fixture={opens:0,closes:0,said:[],writes:[],camera:0,cancel:true}
      Object.defineProperty(window,'speechSynthesis',{value:{
        getVoices:()=>[{voiceURI:'test',name:'English',lang:'en-US',localService:true}],
        addEventListener(){},removeEventListener(){},cancel(){},speak(u){f.said.push(u.text)}
      }})
      Object.defineProperty(window,'SpeechSynthesisUtterance',{value:class{constructor(text){this.text=text}}})
      Object.defineProperty(navigator.mediaDevices,'getUserMedia',{value:async options=>{
        if(options.audio!==false||options.video.facingMode!=='user')throw Error('Unexpected camera configuration')
        f.camera++
        const canvas=document.createElement('canvas')
        canvas.width=320;canvas.height=240
        const ctx=canvas.getContext('2d')
        const timer=setInterval(()=>ctx.fillRect(0,0,320,240),60)
        const stream=canvas.captureStream(15)
        const track=stream.getVideoTracks()[0],stop=track.stop.bind(track)
        track.stop=()=>{clearInterval(timer);stop()}
        return stream
      }})
      Object.defineProperty(navigator,'serial',{configurable:true,value:{requestPort:async()=>{
        if(f.cancel){f.cancel=false;throw new DOMException('Cancelled','NotFoundError')}
        let controller
        f.push=s=>controller.enqueue(new TextEncoder().encode(s))
        f.data=(raw=1200)=>f.push(JSON.stringify({gv:1,flex:[raw,raw,raw,raw,raw],imu:[1,2,3,4,5,6],oled:true})+'\r\n')
        f.unplug=()=>controller.error(new Error('unplugged'))
        return {
          readable:new ReadableStream({start(c){controller=c}}),
          writable:new WritableStream({write(data){
            const line=new TextDecoder().decode(data)
            f.writes.push(line)
            if(f.ignoreAck)return
            f.push(JSON.stringify({gv:1,ack:Number(line.split('\t')[1])})+'\n')
          }}),
          async open(o){if(o.baudRate!==115200)throw Error('Wrong speed');f.opens++},
          async close(){if(this.readable.locked||this.writable.locked)throw Error('Still locked');f.closes++}
        }
      }}})
    })
    await page.route('**/api/**',async route=>{
      const action=new URL(route.request().url()).pathname.split('/').pop()
      const data={
        model:{ready:true,model_id:'fixture',supported:['book'],confirmations:2},
        gestures:[{id:'p1',phrase:'Private\tmessage\nline',hindi:''}],
        vocabulary:[{id:'book',en:'Book',hi:'',practice:'Test'}],
        frame:{features:Array(95).fill(0),signer:true,framed:true,hands:1,signing_hands:1,low_light:false},
        predict:{label:action==='predict'&&route.request().postDataJSON().mode==='personal'?'p1':'book',model_id:'fixture'}
      }
      await route.fulfill({json:data[action]}).catch(()=>{})
    })
    const button=name=>page.getByRole('button',{name,exact:true})
    const enter=()=>button('American Sign Language (ASL)').click()
    await page.goto(url)
    await enter()
    await button('Connect hardware').click()
    await page.getByText('Device selection cancelled.').waitFor()
    const connect=async()=>{
      await button('Connect hardware').click()
      await page.getByText('Waiting for board',{exact:true}).waitFor()
      await page.evaluate(()=>{
        const f=window.fixture
        f.push('bad\n'+ 'x'.repeat(600)+'\n{"gv":1,"flex":[1],"imu":null,"oled":true}\n')
      })
      assert.equal(await button('Test board').count(),0)
      await page.evaluate(()=>{
        window.fixture.push('{"gv":1,"flex":[1200,1200,')
        window.fixture.push('1200,1200,1200],"imu":[1,2,3,4,5,6],"oled":true}\r\n')
      })
      await page.getByText('Connected',{exact:true}).waitFor()
    }
    await connect()
    assert.deepEqual(await page.evaluate(()=>[fixture.camera,fixture.said.length,fixture.writes.length]),[0,0,0])
    await button('Set open hand').click()
    await page.evaluate(()=>fixture.data(700))
    await page.getByText('700',{exact:true}).first().waitFor()
    await button('Set closed hand').click()
    await page.evaluate(()=>fixture.data(950))
    await page.getByText('50%',{exact:true}).first().waitFor()
    await page.getByLabel('Vibrate on receipt').check()
    await button('Test board').click()
    await page.getByText('Board acknowledged the message.').waitFor()
    assert.equal(await page.evaluate(()=>fixture.writes[0]),'GV1\t1\tASL\t1\tDisplay test\n')
    await button('Test speaker').click()
    assert.deepEqual(await page.evaluate(()=>fixture.said),['Speaker test'])
    await page.setViewportSize({width:390,height:844})
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'hardware fits narrow screen')
    await page.setViewportSize({width:1300,height:900})
    await page.evaluate(()=>{fixture.timer=setInterval(()=>fixture.data(),500)})
    await button('Start camera').click()
    await page.waitForFunction(()=>fixture.writes.length===2)
    assert.equal(await page.evaluate(()=>fixture.writes[1]),'GV1\t2\tASL\t1\tBook\n')
    await page.getByLabel('Recognition mode').selectOption('personal')
    await button('Start camera').click()
    await page.waitForFunction(()=>fixture.said.length===3)
    assert.equal(await page.evaluate(()=>fixture.writes.length),2)
    await button('Stop camera').click()
    await page.getByLabel('Include personal shortcuts').check()
    await button('Start camera').click()
    await page.waitForFunction(()=>fixture.writes.length===3)
    assert.equal(await page.evaluate(()=>fixture.writes[2]),'GV1\t3\tASL\t1\tPrivate?message?line\n')
    await page.evaluate(()=>{clearInterval(fixture.timer);fixture.unplug()})
    await page.getByText(/Connection lost/).waitFor()
    await page.waitForFunction(()=>fixture.closes===1)
    await button('Stop camera').click()
    await connect()
    assert.equal(await page.getByLabel('Include personal shortcuts').isChecked(),false)
    await button('Switch signing language').click()
    await page.waitForFunction(()=>fixture.closes===2)
    await enter()
    await connect()
    await page.getByText(/Sensor data stopped/).waitFor()
    await page.waitForFunction(()=>fixture.closes===3)
    await connect()
    await page.evaluate(()=>fixture.push('{"gv":1,"flex":[1200,1200,1200,1200,1200],"imu":null,"oled":false}\n'))
    await page.getByText('No reading',{exact:true}).waitFor()
    await page.getByText('Not detected',{exact:true}).waitFor()
    await button('Set open hand').click()
    await button('Set closed hand').click()
    await page.getByText(/Too little change/).waitFor()
    await page.evaluate(()=>{fixture.ignoreAck=true;fixture.timer=setInterval(()=>fixture.data(),500)})
    await button('Test board').click()
    await page.getByText(/No confirmation from the board/).waitFor()
    await page.evaluate(()=>clearInterval(fixture.timer))
    await button('Disconnect hardware').click()
    await page.waitForFunction(()=>fixture.closes===4)
    // The serial object is captured when the module loads. Test unsupported browsers in a new page.
    const unsupported=await browser.newPage()
    await unsupported.addInitScript(()=>Object.defineProperty(navigator,'serial',{value:undefined}))
    await unsupported.goto(url)
    await unsupported.getByRole('button',{name:'Indian Sign Language (ISL)'}).click()
    assert.ok(await unsupported.getByRole('button',{name:'Connect hardware'}).isDisabled())
    assert.ok(await unsupported.getByRole('button',{name:'Start camera'}).isEnabled())
    assert.deepEqual(errors,[])
    console.log('PASS simulated board: cancellation, fragmented readings, calibration, caption delivery, audio, shortcut opt-in, disconnect, timeout, language reset, unsupported browser and mobile width.')
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
