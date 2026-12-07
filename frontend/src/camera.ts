import {useLayoutEffect,useRef,useState} from 'react'
import {Language,api,ApiError,errorText,json} from './api'

type Tracking={features:number[];signer:boolean;framed:boolean;hands:number;signing_hands:number;low_light:boolean}
type Config={
  lang:Language; mode:'personal'|'standard';available:boolean; confirmations:number;
  onPhrase:(label:string, capturedAt:number)=>void
  onFrame?:(capturedAt:number, wellFramed:boolean, active:boolean)=>void
  onPrediction?:(capturedAt:number, modelId:string|undefined)=>void
  onStop?:()=>void
  modelId?:string|null
  onModelChange?:()=>void
}
export type Capture = ReturnType<typeof useCamera>

export function useCamera(config:Config){
  const cfg=useRef(config);cfg.current=config
  const video=useRef<HTMLVideoElement>(null)
  const generation=useRef(0), stream=useRef<MediaStream|null>(null), pending=useRef<AbortController|null>(null)
  const timer=useRef<ReturnType<typeof setTimeout>|undefined>(undefined), history=useRef<{at:number;v:number[]}[]>([])
  const [running,setRunning]=useState(false),[starting,setStarting]=useState(false)
  const [status,setStatus]=useState('Camera off'),[hint,setHint]=useState(''),[error,setError]=useState('')
  const [recording,setRecording]=useState(false)
  const capture=useRef<{end:number; samples:number[][];timer:number;reject:(e:Error)=>void}|null>(null)
  const gate=useRef({candidate:'',count:0,held:false})
  const neutralSince=useRef(0)
  const windowId=useRef(0)
  function reset(){
    history.current=[];gate.current={candidate:'',count:0,held:false};neutralSince.current=0
  }
  function resetRecognition(){
    windowId.current++
    reset()
  }
  function stop(){
    cfg.current.onStop?.()
    ++generation.current; clearTimeout(timer.current);pending.current?.abort();pending.current=null
    stream.current?.getTracks().forEach(track=>{track.onended=null;track.stop()});stream.current=null
    if(video.current) video.current.srcObject=null
    if(capture.current){
      clearTimeout(capture.current.timer)
      capture.current.reject(new Error('Recording stopped.'))
      capture.current=null
    }
    setRecording(false);reset();setRunning(false);setStarting(false);setStatus('Camera off');setHint('');setError('')
    window.speechSynthesis?.cancel()
  }
  useLayoutEffect(()=>{const leave=()=>stop();window.addEventListener('pagehide',leave);return ()=>{window.removeEventListener('pagehide',leave);stop()}},[])
  async function start(){
    stop();const gen=generation.current;setStarting(true)
    const valid=()=>generation.current===gen
    try{
      if(!navigator.mediaDevices?.getUserMedia) throw new Error('Open the app on localhost in a browser with camera support.')
      const media=await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:640},height:{ideal:480},facingMode:'user'}})
      if(!valid()){media.getTracks().forEach(track=>track.stop());return}
      stream.current=media;const el=video.current
      if(!el)throw new Error('The camera preview is unavailable.')
      el.srcObject=media;await el.play()
      if(!valid())return
      media.getVideoTracks()[0].onended=()=>{stop();setError('Camera disconnected. Reconnect it and start again.')}
      setRunning(true);setStarting(false);setStatus('Ready');setHint('Position your face, shoulders and hands inside the frame.')
      const canvas=document.createElement('canvas');const ctx=canvas.getContext('2d')
      if(!ctx)throw new Error('This browser could not read the camera preview.')
      const controller=new AbortController();pending.current=controller
      const signal=controller.signal,base='/api/'+cfg.current.lang
      async function tick(){
        if(!valid()||!el||!ctx)return
        const at=performance.now()
        const sampleWindow=windowId.current
        // Allow the first tracker initialization, while bounding a stalled request.
        const deadline=window.setTimeout(()=>{
          if(!valid())return
          stop()
          setError('Camera processing timed out. Close other camera apps, then select Start camera to retry.')
        },15000)
        try{
          canvas.width=Math.min(640,el.videoWidth||640);canvas.height=Math.round(canvas.width*(el.videoHeight||480)/(el.videoWidth||640))
          ctx.drawImage(el,0,0,canvas.width,canvas.height)
          const blob=await new Promise<Blob|null>(done=>canvas.toBlob(done,'image/jpeg',.80))
          if(!blob||!valid())return
          const response=await fetch(base+'/frame',{method:'POST',body:blob,signal})
          if(!valid()||response.status===429)return
          if(!response.ok){let detail='Camera processing failed.';try{detail=(await response.json()).detail||detail}catch{}throw new Error(detail)}
          const frame:Tracking=await response.json()
          if(!valid()||windowId.current!==sampleWindow)return
          const now=performance.now()
          if(now-at>2500){
            history.current=[];gate.current.candidate='';gate.current.count=0
            setStatus('Uncertain');setHint('Processing is behind. Close other camera applications.');return
          }
          const hands=cfg.current.mode==='standard'&&!capture.current?frame.signing_hands:frame.hands
          const active=frame.signer&&frame.framed&&!frame.low_light&&hands>0
          cfg.current.onFrame?.(at,frame.signer&&frame.framed&&!frame.low_light,active)
          if(capture.current&&at<capture.current.end)capture.current.samples.push(frame.features)
          if(!active){
            gate.current.candidate='';gate.current.count=0
            if(!neutralSince.current)neutralSince.current=now
            if(now-neutralSince.current>=450){history.current=[];gate.current.held=false}
            setStatus(!frame.signer?'No signer':frame.low_light||!frame.framed?'Uncertain':'Ready')
            setHint(frame.low_light?'Low light. Face a lamp or move into brighter light.':!frame.signer||!frame.framed?'Step back until your face and both shoulders are visible.':'Raise your hands to begin a sign.')
            return
          }
          neutralSince.current=0
          history.current=[...history.current.filter(item=>at-item.at<=2200),{at,v:frame.features}].slice(-18)
          if(capture.current||!cfg.current.available){setStatus('Ready');setHint(capture.current?'Recording your example…':'Camera tracking is active. Choose an available recognition mode.');return}
          if(gate.current.held){setStatus('Confirmed');setHint('Lower your hands out of view briefly before the next sign.');return}
          if(history.current.length<4){setStatus('Recognizing');setHint('Complete one sign at a natural pace.');return}
          const result=await api<{label:string|null;model_id?:string}>(base+'/predict',{...json({mode:cfg.current.mode,frames:history.current.map(item=>item.v)}),signal})
          if(!valid()||windowId.current!==sampleWindow)return
          if(performance.now()-at>2500){reset();setStatus('Uncertain');setHint('Skipped a delayed prediction. Please repeat the sign.');return}
          if(cfg.current.mode==='standard'&&cfg.current.modelId&&result.model_id!==cfg.current.modelId){
            cfg.current.onModelChange?.()
            stop()
            setError('The recognition model changed. Wait for the language profile to refresh, then start the camera again.')
            return
          }
          cfg.current.onPrediction?.(at,result.model_id)
          const g=gate.current,label=result.label||''
          g.count=(g.candidate===label?g.count:0)+1;g.candidate=label
          if(label&&g.count>=cfg.current.confirmations){
            g.held=true;setStatus('Confirmed');setHint('Lower your hands out of view briefly before the next sign.');cfg.current.onPhrase(label,at)
          }else{setStatus(label?'Recognizing':'Uncertain');setHint(label?'Hold the final position briefly.':'No confident match. Start again from a resting position.')}
        }catch(e){if(valid()){
          if(e instanceof ApiError&&e.status===503&&cfg.current.mode==='standard')cfg.current.onModelChange?.()
          stop();setError(errorText(e))
        }}
        finally{
          clearTimeout(deadline)
          if(valid())timer.current=setTimeout(tick, Math.max(0,125-(performance.now()-at)))
        }
      }
      void tick()
    }catch(e){if(valid()){
      stop();const name=e instanceof DOMException?e.name:''
      setError(name==='NotAllowedError'?'Camera access was denied. Allow camera access in your browser’s site settings, then try again.':
        name==='NotReadableError'?'The camera is busy. Close the app using it and try again.':
        name==='NotFoundError'?'No webcam was found. Connect or enable a camera and try again.':errorText(e))
    }}
  }
  function record():Promise<number[][]>{
    if(!running||capture.current)return Promise.reject(new Error('Start the camera before recording an example.'))
    setRecording(true);resetRecognition()
    return new Promise((resolve,reject)=>{
      const samples:number[][]=[]
      const end=performance.now()+2000
      const timer=window.setTimeout(()=>{
        capture.current=null
        setRecording(false)
        resolve(samples)
      },2000)
      capture.current={end,samples,timer,reject}
    })
  }
  return {video,running,starting,status,hint,error,start,stop,record,recording,resetRecognition}
}
