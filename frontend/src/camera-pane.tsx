import {useState} from 'react'
import {Camera,CameraOff,FlipHorizontal,Square} from 'lucide-react'
import type {Capture} from './camera'

export function CameraPane({cam}:{cam:Capture}){
  const [mirror,setMirror]=useState(true)
  return <section className="panel camera-panel"><div className="panel-head"><h2><Camera size={19}/>Camera preview</h2><button className="plain" aria-pressed={mirror} aria-label="Mirror preview" title="Mirror preview" onClick={()=>setMirror(!mirror)}><FlipHorizontal size={18}/></button></div>
    <div className="video-stage"><video ref={cam.video} playsInline muted style={{transform:mirror?'scaleX(-1)':'none'}}/>
      {!cam.running&&<div className="video-placeholder"><CameraOff size={32}/><strong>{cam.starting?'Opening camera…':'Camera is off'}</strong></div>}
      <div className="frame-corners"><i/><i/><i/><i/></div></div>
    <div className="camera-controls"><span className={'badge '+(cam.running?'positive':'')}>{cam.status}</span>
    <button className="primary" onClick={cam.running||cam.starting?cam.stop:cam.start}>{cam.running||cam.starting?<Square size={15}/>:<Camera size={16}/>} {cam.running?'Stop camera':cam.starting?'Cancel':'Start camera'}</button></div>
    {cam.error&&<p className="alert" role="alert">{cam.error}</p>}{cam.hint&&<p className="camera-hint">{cam.hint}</p>}</section>
}
