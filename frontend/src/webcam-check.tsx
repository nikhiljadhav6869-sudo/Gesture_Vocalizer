import {useEffect,useRef,useState} from 'react'
import {ClipboardCheck,Download,Play} from 'lucide-react'
import type {Entry,Language,Model} from './api'
import {CameraPane} from './camera-pane'
import {useCamera} from './camera'

const duration=5000
type Prompt={kind:'sign'|'rest'|'unfamiliar'; sign:string|null; title:string; instruction:string}
type Confirmation={id:string; caption:string; prompt_to_confirmation_ms:number; final_frame_to_confirmation_ms:number}
type Trial={
  prompt:Prompt; start:number; modelId:string; framed:number; frames:number; first:number|null; last:number|null
  activeFrames:number; predictions:number; versions:Set<string|null>; captions:Confirmation[]
}
function summarize(t:Trial){
  const first=t.captions[0], span=Math.round((t.last??0)-(t.first??0))
  const handsAtRest=t.prompt.kind==='rest'&&t.activeFrames===0
  const observed=t.framed>=4&&span>=duration/2&&(handsAtRest||t.predictions>0)
  const versionChanged=[...t.versions].some(id=>id!==t.modelId)
  let outcome:string
  if(versionChanged)outcome='Model changed'
  else if(first)outcome=t.prompt.kind==='sign'?(first.id===t.prompt.sign?'Matched':'Wrong sign'):'False activation'
  else if(!observed)outcome='Insufficient tracking'
  else outcome=t.prompt.kind==='sign'?'Missed':'Correct rejection'
  return {prompt:t.prompt.title,kind:t.prompt.kind,expected_sign:t.prompt.sign,outcome,
    scored:!versionChanged&&Boolean(first||observed),model_id:t.modelId,prediction_model_ids:[...t.versions],
    frames:t.frames,active_frames:t.activeFrames,well_framed_frames:t.framed,well_framed_span_ms:span,predictions:t.predictions,confirmations:t.captions}
}
type Result=ReturnType<typeof summarize>
type Props={lang:Language;model:Model|null;entries:Entry[];onCamera:(v:boolean)=>void;speak:(en:string,hi:string)=>void;refreshModel:()=>void}

export function WebcamCheck({lang,model,entries,onCamera,speak,refreshModel}:Props){
  const prompts:Prompt[]=[
    {kind:'rest',sign:null,title:'Rest your hands',instruction:'Look toward the camera with your hands lowered for the whole trial.'},
    ...entries.map(e=>({kind:'sign' as const,sign:e.id,title:e.en,instruction:e.practice})),
    {kind:'unfamiliar',sign:null,title:'Try an unfamiliar movement',instruction:'Keep your hands in view and make a movement outside this sign library.'}
  ]
  const trial=useRef<Trial|null>(null)
  const [results,setResults]=useState<Result[]>([])
  const [seconds,setSeconds]=useState<number|null>(null),[caption,setCaption]=useState(''),[notice,setNotice]=useState('')
  const step=results.filter(r=>r.scored).length,prompt=prompts[step]
  function cancel(){
    if(!trial.current)return
    trial.current=null
    setSeconds(null);setCaption('');setNotice('Trial interrupted. Begin the same trial again when ready.')
  }
  function observing(capturedAt:number){
    const t=trial.current
    return t&&capturedAt>=t.start&&performance.now()<=t.start+duration?t:null
  }
  const cam=useCamera({lang,mode:'standard',modelId:model?.model_id,onModelChange:refreshModel,available:!!model?.ready&&seconds!==null,confirmations:model?.confirmations||3,
    onStop:cancel,
    onFrame:(at,framed,active)=>{
      const t=observing(at)
      if(!t)return
      t.frames++
      if(active)t.activeFrames++
      if(framed){t.framed++;t.first??=at;t.last=at}
    },
    onPrediction:(at,id)=>{
      const t=observing(at)
      if(t){t.predictions++;t.versions.add(id??null)}
    },
    onPhrase:(id,at)=>{
      const t=observing(at)
      if(!t)return
      const now=performance.now(),entry=entries.find(e=>e.id===id)
      t.captions.push({id,caption:entry?.en??id,prompt_to_confirmation_ms:Math.round(now-t.start),final_frame_to_confirmation_ms:Math.round(now-at)})
      setCaption(entry?.en??id)
      if(entry&&t.versions.size===1&&t.versions.has(t.modelId))speak(entry.en,entry.hi)
    }
  })
  useEffect(()=>{onCamera(cam.running);return ()=>onCamera(false)},[cam.running,onCamera])
  useEffect(()=>{
    const hidden=()=>{if(document.hidden)cancel()}
    document.addEventListener('visibilitychange',hidden)
    return ()=>document.removeEventListener('visibilitychange',hidden)
  },[])
  const running=seconds!==null
  useEffect(()=>{
    if(!running)return
    const timer=window.setInterval(()=>{
      const t=trial.current
      if(!t)return
      const remaining=t.start+duration-performance.now()
      if(remaining>0){setSeconds(Math.ceil(remaining/1000));return}
      trial.current=null
      const result=summarize(t)
      setResults(old=>[...old,result]);setSeconds(null)
      setNotice(result.scored?'Last trial: '+result.outcome+'.':result.outcome==='Model changed'?'Model changed during the trial. Reopen the workspace to load the current model.':'Too little usable tracking. Check the camera guidance and repeat this trial.')
    },100)
    return ()=>window.clearInterval(timer)
  },[running])
  function begin(){
    if(trial.current||!cam.running||!model?.ready||!model.model_id||!prompt||!entries.length)return
    cam.resetRecognition()
    trial.current={prompt,start:performance.now(),modelId:model.model_id,frames:0,activeFrames:0,framed:0,first:null,last:null,predictions:0,versions:new Set(),captions:[]}
    setCaption('');setNotice('');setSeconds(duration/1000)
  }
  function download(){
    const report={format_version:1,language:lang,source:'browser-camera-stream',mode:'standard',trial_window_ms:duration,
      completed:step===prompts.length,scored_trials:step,planned_trials:prompts.length,trials:results}
    const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}))
    const link=document.createElement('a');link.href=url;link.download='gesture-vocalizer-'+lang+'-webcam-check.json';link.click()
    window.setTimeout(()=>URL.revokeObjectURL(url),1000)
  }
  return <>
    <div className="recognition-grid"><CameraPane cam={cam}/><section className="panel check-prompt">
      <div className="panel-head"><h2><ClipboardCheck size={19}/>Guided trials</h2></div>
      <div className="check-content">{prompt?<>
        <span className="small">Trial {step+1} of {prompts.length} · 5 seconds</span>
        <h3>{prompt.title}</h3><p>{prompt.instruction}</p>
        {running?<><strong role="timer">{seconds} seconds remaining</strong><button className="secondary" onClick={cancel}>Cancel trial</button></>:
        <button className="primary" disabled={!cam.running||!model?.ready||!model.model_id||!entries.length} onClick={begin}><Play size={16}/>Begin trial</button>}
        <div className="check-caption" aria-live="polite">Caption · {caption||'—'}</div>
      </>:<><h3>Check complete</h3><p>{step} trials scored in {lang.toUpperCase()}.</p>
        <button className="secondary" onClick={()=>{setResults([]);setCaption('');setNotice('')}}>New check</button></>}
      <p className="small" role="status">{notice}</p></div>
    </section></div>
    <section className="panel"><div className="panel-head"><h2>Trial results</h2><button className="text-btn" disabled={!results.length} onClick={download}><Download size={15}/>Download results</button></div>
      {!results.length?<p className="panel-empty">Each trial records confirmed captions and timing on this device. Video is never saved.</p>:
      <div className="trial-scroll"><table className="trial-table"><thead><tr><th>Prompt</th><th>Outcome</th><th>First caption</th><th>Time from start</th></tr></thead>
      <tbody>{results.map((r,i)=><tr key={i}><td>{r.prompt}</td><td>{r.outcome}</td><td>{r.confirmations[0]?.caption??'—'}</td><td>{r.confirmations[0]?(r.confirmations[0].prompt_to_confirmation_ms/1000).toFixed(2)+' s':'—'}</td></tr>)}</tbody></table></div>}
    </section>
  </>
}
