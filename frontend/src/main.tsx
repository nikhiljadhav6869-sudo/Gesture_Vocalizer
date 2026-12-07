import React,{useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {AudioLines,BookOpen,Camera,CameraOff,ChevronRight,CircleHelp,Fingerprint,Focus,Globe2,Hand,LayoutGrid,LockKeyhole,Monitor,PanelLeftClose,PanelLeftOpen,ScanLine,Volume2,X} from 'lucide-react'
import {Language,names} from './api'
import {Workspace} from './workspace'
import {useSpeech} from './speech'
import './styles.css'

export type View='Live recognition'|'Sign library'|'Personal gestures'|'Webcam check'
const workspaceViews=[{name:'Live recognition' as View,icon:ScanLine},{name:'Sign library' as View,icon:BookOpen},{name:'Personal gestures' as View,icon:Fingerprint},{name:'Webcam check' as View,icon:Focus}]

function Flag({lang}:{lang:Language}){
  return <svg className="flag" viewBox="0 0 72 49" aria-hidden="true">
    <defs><clipPath id={'clip'+lang}><rect width="72" height="49" rx="5"/></clipPath></defs>
    <g clipPath={'url(#clip'+lang+')'}>
    {lang==='isl'?<><path fill="#fff" d="M0 0h72v49H0z"/><path fill="#ffa253" d="M0 0h72v16.3H0z"/><path fill="#249857" d="M0 32.65h72V49H0z"/><circle cx="36" cy="24.5" r="6.4" fill="none" stroke="#244696" strokeWidth="1.2"/>{Array.from({length:24},(_,i)=><path key={i} d="M36 24.5v-6.3" transform={'rotate('+i*15+' 36 24.5)'} stroke="#244696" strokeWidth=".5"/>)}</>:<><rect width="72" height="49" fill="#fff"/>{Array.from({length:7},(_,i)=><rect key={i} width="72" height="3.77" y={i*7.54} fill="#c74855"/>)}<rect width="31" height="26.4" fill="#334b84"/>{Array.from({length:50},(_,i)=>{const row=Math.floor(i/11)*2+(i%11>5?1:0), col=(i%11)%6;return <circle key={i} cx={2.7+col*5.1+(row%2)*2.5} cy={2.25+row*2.75} r=".92" fill="white"/>})}</>}
    </g></svg>
}
function Setup({choose}:{choose:(l:Language)=>void}){
  return <div className="setup">
    <section className="hero">
      <div className="hero-copy"><div className="eyebrow"><span className="shortline"/>SESSION SETUP</div>
        <h1>Which sign language<br className="wide-br"/> will you use?</h1>
        <p>Choose a language to open its recognition workspace and sign library.</p>
      </div><div className="hero-art"><img src="/hand-study.png" alt=""/><i/><i/></div>
    </section>
    <div className="section-heading"><h2>Signing language</h2><span>Select one to begin</span></div>
    <div className="choices">{(['isl','asl'] as const).map(l=><button className="choice" key={l} onClick={()=>choose(l)} aria-label={names[l]+' ('+l.toUpperCase()+')'}>
      <div className="choice-top"><Flag lang={l}/><span className="code">{l.toUpperCase()}</span></div>
      <h3>{names[l]}</h3><p>{l==='isl'?'Indian':'American'} isolated-sign recognition</p>
      <div className="choice-action"><span>Use {l.toUpperCase()}</span><span className="round-icon"><ChevronRight size={16}/></span></div>
    </button>)}</div>
    <div className="privacy-note"><span className="soft-icon"><LockKeyhole size={20}/></span><div><strong>Your camera stays off during setup</strong><p>Camera access begins when you select Start camera. Video is processed on this device.</p></div></div>
  </div>
}
function App(){
  const speech=useSpeech()
  const [lang,setLang]=useState<Language|null>(null),[view,setView]=useState<View>('Live recognition')
  const [camera,setCamera]=useState(false),[guide,setGuide]=useState(false),[narrow,setNarrow]=useState(false)
  const dialog=useRef<HTMLDialogElement>(null), main=useRef<HTMLElement>(null)
  function changeLanguage(l:Language|null){window.speechSynthesis?.cancel();setCamera(false);setView('Live recognition');setLang(l);main.current?.focus()}
  useEffect(()=>{if(guide)dialog.current?.showModal();else dialog.current?.close()},[guide])
  return <div className={'shell '+(narrow?'collapsed':'')}><a className="skip" href="#content">Skip to content</a>
    <aside className="rail"><div className="brand"><div className="brand-icon"><AudioLines size={28} strokeWidth={2.4}/></div><b>Gesture<span>Vocalizer</span></b></div>
      <div className="rail-section">WORKSPACE</div>
      <nav aria-label="Workspace"><button className={'nav-btn '+(!lang?'active':'')} aria-current={!lang?'page':undefined} onClick={()=>changeLanguage(null)} title="Session setup"><LayoutGrid/> <span>Session setup</span></button>
      {workspaceViews.map(({name,icon:Icon})=><button key={name} disabled={!lang} title={lang?name:'Choose a signing language first'} aria-current={lang&&view===name?'page':undefined} className={'nav-btn '+(lang&&view===name?'active':'')} onClick={()=>setView(name)}><Icon/><span>{name}</span></button>)}</nav>
      <div className="rail-bottom"><button className="nav-btn guide" title="Quick guide" onClick={()=>setGuide(true)}><CircleHelp/><span>Quick guide</span></button>
        <div className="local"><div className="device"><Monitor size={19}/></div><div><b>Local workspace</b><small>On-device processing</small></div></div></div>
    </aside>
    <div className="stage"><header className="topbar"><div className="breadcrumb"><button className="plain collapse" aria-label="Toggle sidebar" onClick={()=>setNarrow(!narrow)}>{narrow?<PanelLeftOpen size={18}/>:<PanelLeftClose size={18}/>}</button><span className="crumb-parent">Workspace</span><ChevronRight size={14}/><strong>{lang?view:'Session setup'}</strong></div><span className={'camera-badge '+(camera?'on':'')}>{camera?<Camera size={14}/>:<CameraOff size={14}/>}Camera {camera?'on':'off'}</span></header>
    <main id="content" ref={main} tabIndex={-1}>{lang?<Workspace key={lang} lang={lang} view={view} speech={speech} switchLanguage={()=>changeLanguage(null)} setView={setView} onCamera={setCamera}/>:<Setup choose={changeLanguage}/>}</main>
    <footer><span><AudioLines size={15}/>Gesture Vocalizer</span><span>Local recognition studio</span></footer></div>
    <dialog ref={dialog} onCancel={()=>setGuide(false)} onClose={()=>setGuide(false)}><div className="row"><h2>Quick guide</h2><button className="plain" onClick={()=>setGuide(false)} aria-label="Close guide"><X/></button></div>
    {[{icon:Globe2,title:'Choose a signing language',text:'ISL and ASL have separate models and practice libraries.'},{icon:Focus,title:'Start your camera',text:'Face a light source and keep your face, shoulders and hands in view.'},{icon:Hand,title:'Sign one word at a time',text:'Choose an available sign in the library. After confirmation, lower your hands out of view briefly to repeat.'},{icon:Volume2,title:'Choose spoken output',text:'Select an installed English or Hindi voice. Captions stay available while muted.'}].map(({icon:Icon,title,text})=><div className="guide-line" key={title}><Icon/><div><b>{title}</b><p>{text}</p></div></div>)}</dialog>
  </div>
}
createRoot(document.getElementById('root')!).render(<App/>)
