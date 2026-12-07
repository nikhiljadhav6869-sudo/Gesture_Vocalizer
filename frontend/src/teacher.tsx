import {useState} from 'react'
import {Check,Fingerprint,Pencil,Plus,Trash2} from 'lucide-react'
import {api,errorText,json,Language,Shortcut} from './api'
import type {Capture} from './camera'
import {CameraPane} from './camera-pane'

export function Teacher({lang,cam,shortcuts,refresh}:{lang:Language;cam:Capture;shortcuts:Shortcut[];refresh:()=>void}){
  const [phrase,setPhrase]=useState(''),[hindi,setHindi]=useState(''),[examples,setExamples]=useState<number[][][]>([])
  const [test,setTest]=useState<number[][]|null>(null),[verified,setVerified]=useState(false),[busy,setBusy]=useState(false)
  const [notice,setNotice]=useState(''),[edit,setEdit]=useState<Shortcut|null>(null)
  const base='/api/'+lang+'/gestures'
  function reset(){setExamples([]);setTest(null);setVerified(false);setNotice('')}
  async function record(){
    setBusy(true);setNotice('')
    try{
      const sample=await cam.record()
      if(sample.filter(f=>f[0]||f[45]).length<3)throw new Error('Too few frames with visible hands. Reframe and record again.')
      if(examples.length<3){setExamples(v=>[...v,sample]);return}
      setTest(sample);await api(base,json({phrase,hindi,examples,test:sample,activate:false}));setVerified(true);setNotice('Fresh recording matched. Your shortcut is ready to activate.')
    }catch(e){setNotice(errorText(e))}finally{setBusy(false)}
  }
  async function save(){
    setBusy(true)
    try{await api(base,json({phrase,hindi,examples,test,activate:true}));setPhrase('');setHindi('');reset();refresh();setNotice('Shortcut activated in your '+lang.toUpperCase()+' profile.')}
    catch(e){setNotice(errorText(e))}finally{setBusy(false)}
  }
  return <><div className="recognition-grid"><CameraPane cam={cam}/><section className="panel settings"><div className="panel-head"><h2><Fingerprint size={19}/>Teach a gesture</h2></div>
    <p className="small">Record three examples and a fresh test. Only the landmark sequences are saved in your language profile.</p>
    <label>Spoken phrase<input maxLength={100} placeholder="e.g. A glass of water" value={phrase} onChange={e=>setPhrase(e.target.value)}/></label>
    <label>Hindi phrase (optional)<input maxLength={100} value={hindi} onChange={e=>setHindi(e.target.value)} /></label>
    <div className="sample-count">{[0,1,2].map(i=><span key={i} className={i<examples.length?'done':''}>{i<examples.length?<Check size={13}/>:i+1}</span>)}<small>{examples.length} of 3 examples</small></div>
    {verified?<button className="primary" disabled={busy||!phrase.trim()} onClick={save}>Activate shortcut</button>:<button className="primary" disabled={!cam.running||busy||!phrase.trim()} onClick={record}>{busy?'Recording…':examples.length===3?'Record fresh test':'Record example'} · 2 seconds</button>}
    {examples.length>0&&<button className="text-btn" disabled={busy} onClick={reset}>Start over</button>}</section></div>
    {notice&&<div className="practice-bar" role="status">{notice}</div>}
    <section className="panel"><div className="panel-head"><h2>Saved personal shortcuts</h2><span className="code">{lang.toUpperCase()}</span></div>
    {!shortcuts.length?<p className="panel-empty">No personal shortcuts in this language yet.</p>:shortcuts.map(item=><div className="shortcut-row" key={item.id}>
    {edit?.id===item.id?<form onSubmit={async e=>{e.preventDefault();try{await api(base+'/'+item.id,json({phrase:edit.phrase,hindi:edit.hindi},'PUT'));setEdit(null);refresh()}catch(err){setNotice(errorText(err))}}}><label>Phrase<input required maxLength={100} value={edit.phrase} onChange={e=>setEdit({...edit,phrase:e.target.value})}/></label><label>Hindi<input maxLength={100} value={edit.hindi} onChange={e=>setEdit({...edit,hindi:e.target.value})}/></label><button className="secondary">Save</button><button type="button" className="text-btn" onClick={()=>setEdit(null)}>Cancel</button></form>:<><b>{item.phrase}</b><small>Personal shortcut</small><button className="plain" aria-label={'Edit '+item.phrase} onClick={()=>setEdit({...item})}><Pencil size={17}/></button><button className="plain" aria-label={'Delete '+item.phrase} onClick={async()=>{try{await api(base+'/'+item.id,{method:'DELETE'});refresh()}catch(e){setNotice(errorText(e))}}}><Trash2 size={17}/></button></>}</div>)}</section>
    <p className="small">Use these phrases in Live recognition by selecting Personal shortcuts under Recognition mode.</p></>
}
