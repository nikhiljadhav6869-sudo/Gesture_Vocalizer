import {useEffect,useLayoutEffect,useRef,useState} from 'react'
import {AudioLines,BookOpen,Camera,CameraOff,Check,ChevronRight,CircleAlert,Download,ExternalLink,Fingerprint,FlipHorizontal,Languages,List,MicOff,Play,RefreshCw,RotateCcw,ScanLine,Search,Square,Trash2,Volume2,VolumeX,X} from 'lucide-react'
import {api,Entry,errorText,Language,Model,names,Shortcut} from './api'
import {useCamera} from './camera'
import {CameraPane} from './camera-pane'
import {WebcamCheck} from './webcam-check'
import {useSpeech} from './speech'
import {Teacher} from './teacher'
import {useHardware} from './hardware'
import {HardwarePane} from './hardware-pane'
import type {View} from './main'

export function Workspace({lang,view,speech,switchLanguage,onCamera,setView}:{lang:Language;view:View;speech:ReturnType<typeof useSpeech>;switchLanguage:()=>void;onCamera:(v:boolean)=>void;setView:(v:View)=>void}){
  const [model,setModel]=useState<Model|null>(null),[entries,setEntries]=useState<Entry[]>([]),[shortcuts,setShortcuts]=useState<Shortcut[]>([])
  const [error,setError]=useState(''),[reload,setReload]=useState(0),[mode,setMode]=useState<'standard'|'personal'>('standard')
  const [practice,setPractice]=useState(''),[outcome,setOutcome]=useState(''),[search,setSearch]=useState('')
  const [transcript,setTranscript]=useState<{en:string;hi:string;time:string;personal:boolean}[]>([])
  const latest=transcript.at(-1)
  const board=useHardware(lang,view==='Live recognition')
  const refresh=()=>setReload(n=>n+1)
  const cam=useCamera({lang,mode,modelId:model?.model_id,onModelChange:refresh,available:view==='Live recognition'&&(mode==='standard'?!!model?.ready:shortcuts.length>0),confirmations:mode==='standard'?model?.confirmations||3:3,onPhrase:label=>{
    const e=entries.find(item=>item.id===label),p=shortcuts.find(item=>item.id===label)
    const en=mode==='standard'?e?.en:p?.phrase,hi=(mode==='standard'?e?.hi:p?.hindi)||''
    if(!en)return
    setTranscript(t=>[...t,{en,hi,personal:mode==='personal',time:new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'})}].slice(-150))
    speech.speak(en,hi)
    board.send(en,mode)
    if(practice)setOutcome(label===practice?'Matched your practice sign.':'Detected '+en+'. Try your practice sign again.')
  }})
  useLayoutEffect(()=>{cam.stop()},[view,mode])
  useEffect(()=>{onCamera(cam.running)},[cam.running,onCamera])
  useEffect(()=>{let active=true;setError('')
    Promise.all([api<Model>('/api/'+lang+'/model'),api<Entry[]>('/api/'+lang+'/vocabulary'),api<Shortcut[]>('/api/'+lang+'/gestures')]).then(([m,e,p])=>{if(active){setModel(m);setEntries(e);setShortcuts(p)}}).catch(e=>{if(active)setError(errorText(e))})
    return ()=>{active=false}
  },[lang,reload])
  const supported=entries.filter(e=>model?.supported.includes(e.id)),selected=entries.find(x=>x.id===practice)
  function practiceEntry(entry:Entry){setPractice(entry.id);setOutcome('');setMode('standard');setView('Live recognition')}
  return <div className="working">
    <div className="workspace-title"><div><div className="eyebrow"><span className="shortline"/>{lang.toUpperCase()} WORKSPACE</div><h1>{view}</h1></div><button className="secondary" onClick={()=>{cam.stop();switchLanguage()}}><Languages size={17}/>Switch signing language</button></div>
    <div className="language-strip"><span><Languages size={17}/><b>{names[lang]}</b></span><span>{model?model.ready?'Model ready · '+supported.length+' isolated signs':'Model unavailable':'Loading language profile…'}</span></div>
    {error&&<div className="alert" role="alert">{error} <button className="text-btn" onClick={refresh}>Retry</button></div>}
    {model&&!model.ready&&<div className="alert" role="alert"><CircleAlert size={19}/><div><p>{model.reason}</p><p>Restore the {lang.toUpperCase()} model from your project copy or follow the model installation steps in README.md, then check again.</p><button className="text-btn" onClick={refresh}>Check again</button></div></div>}
    {view==='Live recognition'&&<>
      <div className="recognition-grid"><CameraPane cam={cam} allowSingle={mode==='standard'&&!!model?.ready}/><section className="panel settings"><div className="panel-head"><h2><Volume2 size={19}/>Speech & recognition</h2></div>
        <label>Recognition mode<select value={mode} onChange={e=>{cam.stop();setMode(e.target.value as typeof mode);setPractice('');setOutcome('')}}><option value="standard">Standard {lang.toUpperCase()} signs</option><option value="personal">Personal shortcuts</option></select></label>
        <label>Spoken language<select value={speech.locale} onChange={e=>speech.changeLocale(e.target.value)}><option value="en">English</option><option value="hi">Hindi · हिन्दी</option></select></label>
        <label>Device voice<select value={speech.voice?.voiceURI||''} disabled={!speech.voice} onChange={e=>speech.changeVoice(e.target.value)}>{!speech.voice&&<option value="">No local voice available</option>}{speech.available.map(v=><option key={v.voiceURI} value={v.voiceURI}>{v.name} ({v.lang})</option>)}</select></label>
        {!speech.voice&&<p className="small">Captions remain available. Install a matching voice in your device’s speech settings to enable audio.</p>}
        {speech.notice&&<p role="status" className="small">{speech.notice}</p>}
        <button className="secondary" aria-pressed={speech.muted} onClick={speech.toggle}>{speech.muted?<VolumeX size={16}/>:<Volume2 size={16}/>} {speech.muted?'Unmute speech':'Mute speech'}</button>
      </section></div>
      <section className="caption"><div className="caption-head"><span><AudioLines size={17}/>LIVE CAPTION</span><button className="plain" disabled={!latest||!speech.voice||speech.muted} onClick={()=>latest&&speech.speak(latest.en,latest.hi)} aria-label="Replay last phrase" title="Replay last phrase"><RotateCcw size={18}/></button></div><div aria-live="polite" className={'caption-text '+(!latest?'empty':'')}>{latest?.en||'Waiting for a sign…'}</div>{latest?.personal&&<small>Personal shortcut</small>}</section>
      {selected&&<div className="practice-bar"><div><b>Practicing {selected.en}</b><p>{outcome||selected.practice}</p></div><button className="plain" aria-label="End practice" onClick={()=>{setPractice('');setOutcome('')}}><X size={18}/></button></div>}
      <HardwarePane board={board} canSpeak={!!speech.voice&&!speech.muted} testSpeaker={()=>speech.speak('Speaker test','स्पीकर परीक्षण')}/>
      <section className="panel"><div className="panel-head"><h2><BookOpen size={18}/>{mode==='standard'?'Supported signs':'Personal shortcuts'}</h2><button className="text-btn" onClick={()=>setView(mode==='standard'?'Sign library':'Personal gestures')}>{mode==='standard'?'Open library':'Manage shortcuts'}<ChevronRight size={15}/></button></div>
      <div className="chips">{mode==='standard'?supported.length?supported.map(e=><button key={e.id} className="chip" onClick={()=>practiceEntry(e)}>{e.en}</button>):<span className="small">No standard signs available yet.</span>:shortcuts.length?shortcuts.map(p=><span className="chip" key={p.id}>{p.phrase}</span>):<span className="small">Teach a gesture to use this mode.</span>}</div></section>
      <section className="panel"><div className="panel-head"><h2><List size={19}/>Session transcript</h2><button className="text-btn" disabled={!transcript.length} onClick={()=>{setTranscript([]);window.speechSynthesis?.cancel()}}><Trash2 size={14}/>Clear transcript</button></div>
      {!transcript.length?<p className="panel-empty">Confirmed signs will appear here.</p>:<ol className="transcript">{transcript.map((item,i)=><li key={i}><time>{item.time}</time><b>{item.en}</b>{item.personal&&<small>Personal</small>}</li>)}</ol>}</section>
    </>}
    {view==='Sign library'&&<><div className="search"><Search size={19}/><input aria-label="Search sign library" placeholder={'Search the '+lang.toUpperCase()+' sign library'} value={search} onChange={e=>setSearch(e.target.value)}/></div>
      <div className="library-grid">{entries.filter(e=>(e.en+' '+e.hi).toLowerCase().includes(search.toLowerCase())).map(e=><article className="panel library-card" key={e.id}><div className="row"><BookOpen size={22}/><span className="code">{lang.toUpperCase()}</span></div><h2>{e.en}</h2><p>{e.practice}</p>{e.reference&&(e.reference.startsWith('/')||/\.mp4($|\?)/.test(e.reference)?<video controls preload="none" src={e.reference} aria-label={e.en+' reference clip'}/>:<a href={e.reference} target="_blank" rel="noreferrer">View reference examples <ExternalLink size={14}/></a>)}<button className="secondary" disabled={!model?.supported.includes(e.id)} onClick={()=>practiceEntry(e)}>{model?.supported.includes(e.id)?'Practice this sign':'Model required'}</button></article>)}</div>
      {!entries.some(e=>(e.en+' '+e.hi).toLowerCase().includes(search.toLowerCase()))&&<p className="panel-empty">No matching signs in this language.</p>}
      {model&&<details className="panel provenance"><summary>Model evaluation and data sources</summary><p>{model.source}</p><p>{model.terms}</p>{model.evaluation?<><p>{model.evaluation.clips} held-out clips. Metrics are specific to this model and sample.</p><table><thead><tr><th>Sign</th><th>Precision</th><th>Recall</th></tr></thead><tbody>{Object.entries(model.evaluation.per_sign).map(([k,m])=><tr key={k}><td>{k}</td><td>{m.precision==null?'—':Math.round(m.precision*100)+'%'}</td><td>{m.recall==null?'—':Math.round(m.recall*100)+'%'}</td></tr>)}</tbody></table></>:<p>No installed evaluation.</p>}</details>}
    </>}
    {view==='Webcam check'&&<WebcamCheck lang={lang} model={model} entries={supported} onCamera={onCamera} speak={speech.speak} refreshModel={refresh}/>}
    {view==='Personal gestures'&&<Teacher lang={lang} cam={cam} shortcuts={shortcuts} refresh={refresh}/>}
  </div>
}
