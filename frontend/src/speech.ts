import {useEffect,useState} from 'react'
export function useSpeech(){
  const [voices,setVoices]=useState<SpeechSynthesisVoice[]>([]),[locale,setLocale]=useState('en')
  const [voiceId,setVoiceId]=useState(''),[muted,setMuted]=useState(false),[notice,setNotice]=useState('')
  useEffect(()=>{const engine=window.speechSynthesis;if(!engine)return
    function refresh(){setVoices(engine.getVoices().filter(v=>v.localService))}
    refresh();engine.addEventListener('voiceschanged',refresh)
    return ()=>{engine.removeEventListener('voiceschanged',refresh);engine.cancel()}
  },[])
  const available=voices.filter(v=>v.lang.toLowerCase().split(/[-_]/)[0]===locale)
  const voice=available.find(v=>v.voiceURI===voiceId)||available[0]
  function speak(en:string,hi:string){
    setNotice('')
    if(muted||!voice)return
    const text=locale==='hi'?hi:en
    if(!text){setNotice('Add a Hindi phrase to speak this shortcut in Hindi.');return}
    const u=new SpeechSynthesisUtterance(text);u.voice=voice;u.lang=voice.lang
    u.onerror=e=>{if(!['canceled','interrupted'].includes(e.error))setNotice('Speech playback failed. Captions are available.')}
    window.speechSynthesis.cancel();window.speechSynthesis.speak(u)
  }
  return {available,voice,locale,voiceId,muted,notice,speak,
    changeLocale:(s:string)=>{window.speechSynthesis?.cancel();setNotice('');setLocale(s);setVoiceId('')},
    changeVoice:(s:string)=>{window.speechSynthesis?.cancel();setVoiceId(s)},
    toggle:()=>{window.speechSynthesis?.cancel();setMuted(!muted)}}
}
