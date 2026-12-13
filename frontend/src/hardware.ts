import {useLayoutEffect, useRef, useState} from 'react'
import type {Language} from './api'

type BoardPort = {
  open(options:{baudRate:number}):Promise<void>
  close():Promise<void>
  readable:ReadableStream<Uint8Array> | null
  writable:WritableStream<Uint8Array> | null
}
type Serial = {requestPort():Promise<BoardPort>}
const serial = (navigator as Navigator & {serial?:Serial}).serial
type Reading = {flex:number[]; imu:number[] | null; oled:boolean}
type State = 'Disconnected'|'Choosing device'|'Waiting for board'|'Connected'
type Session = {
  port?:BoardPort
  reader?:ReadableStreamDefaultReader<Uint8Array>
  writer?:WritableStreamDefaultWriter<Uint8Array>
  deadline?:number
  ackTimer?:number
  pending?:number
  ready:boolean
  writing:boolean
}

function validArray(value:unknown, size:number, limit:number):value is number[] {
  return Array.isArray(value) && value.length===size &&
    value.every(n=>Number.isFinite(n) && Math.abs(n)<=limit)
}

export function useHardware(lang:Language, live:boolean) {
  const session=useRef<Session|null>(null)
  const sequence=useRef(0)
  const [state,setState]=useState<State>('Disconnected')
  const [reading,setReading]=useState<Reading|null>(null)
  const [message,setMessage]=useState('')
  const [delivery,setDelivery]=useState('')
  const [personal,setPersonal]=useState(false)
  const [feedback,setFeedback]=useState(false)
  const [mirror,setMirror]=useState(true)

  function disconnect(reason='') {
    const s=session.current
    session.current=null
    setState('Disconnected')
    setMessage(reason)
    setReading(null)
    setDelivery('')
    setPersonal(false)
    setFeedback(false)
    if(!s)return
    clearTimeout(s.deadline)
    clearTimeout(s.ackTimer)
    // Cancel pending stream operations before releasing the port, even on unplug.
    void (async()=>{
      await Promise.allSettled([s.reader?.cancel(),s.writer?.abort()])
      s.reader?.releaseLock()
      s.writer?.releaseLock()
      await s.port?.close()
    })().catch(()=>{}) // The OS may already have closed a removed device.
  }

  useLayoutEffect(()=>{
    if(!live)return
    const leave=()=>disconnect()
    window.addEventListener('pagehide',leave)
    return ()=>{window.removeEventListener('pagehide',leave);leave()}
  },[live,lang])

  function packet(s:Session,line:string){
    let value
    try{value=JSON.parse(line)}catch{return}
    if(value?.gv!==1)return
    if(Number.isSafeInteger(value.ack)){
      if(value.ack===s.pending){
        clearTimeout(s.ackTimer)
        s.pending=undefined
        setDelivery('Board acknowledged the message.')
      }
      return
    }
    if(typeof value.oled!=='boolean'||!validArray(value.flex,5,4095)||
      !value.flex.every((v:number)=>Number.isInteger(v)&&v>=0)||
      !(value.imu===null||validArray(value.imu,6,2000)))return
    clearTimeout(s.deadline)
    s.deadline=window.setTimeout(()=>{
      if(session.current===s)disconnect('Sensor data stopped. Check the cable or pairing and reconnect.')
    },3500)
    s.ready=true
    setState('Connected')
    setReading({flex:value.flex,imu:value.imu,oled:value.oled})
  }

  async function connect(){
    if(!serial||session.current||!live)return
    const s:Session={ready:false,writing:false}
    session.current=s
    setMessage('')
    setState('Choosing device')
    try{
      const port=await serial.requestPort()
      if(session.current!==s)return
      setState('Waiting for board')
      await port.open({baudRate:115200})
      if(session.current!==s){await port.close();return}
      s.port=port
      if(!port.readable||!port.writable)throw Error('No streams')
      s.reader=port.readable.getReader()
      s.writer=port.writable.getWriter()
      s.deadline=window.setTimeout(()=>{
        if(session.current===s)disconnect('No compatible readings. Check that the board has the Gesture Vocalizer firmware.')
      },8000)
      const decoder=new TextDecoder()
      let line='',overflow=false
      while(session.current===s){
        const {done,value}=await s.reader.read()
        if(session.current!==s)return
        if(done)break
        for(const ch of decoder.decode(value,{stream:true})){
          if(ch==='\n'){
            if(!overflow)packet(s,line)
            line='';overflow=false
          }else if(line.length<512)line+=ch
          else overflow=true
        }
      }
      if(session.current===s)disconnect('Board disconnected. Reconnect when ready.')
    }catch(e){
      if(session.current!==s)return
      const cancelled=e instanceof DOMException && e.name==='NotFoundError'
      disconnect(cancelled?'Device selection cancelled.':s.ready?
        'Connection lost. Check the board and reconnect.':
        'Could not open the board. Close other serial monitors, then try again.')
    }
  }

  function send(text:string,kind:'standard'|'personal'|'test'){
    const s=session.current
    if(!s?.ready||!s.writer||!live)return
    if(kind!=='test'&&(!mirror||(kind==='personal'&&!personal)))return
    if(s.writing){setDelivery('Board is busy. Latest message skipped.');return}
    const id=++sequence.current
    // The small OLED uses the built-in ASCII font. Never send protocol separators.
    const caption=text.replace(/[^\x20-\x7e]/gu,'?').slice(0,100)
    const line=['GV1',id,lang.toUpperCase(),feedback?1:0,caption].join('\t')+'\n'
    s.writing=true
    s.pending=id
    setDelivery('Waiting for board confirmation…')
    clearTimeout(s.ackTimer)
    s.ackTimer=window.setTimeout(()=>{
      if(session.current!==s||s.pending!==id)return
      if(s.writing){disconnect('The board stopped accepting messages. Reconnect to retry.');return}
      s.pending=undefined
      setDelivery('No confirmation from the board. Check the display and try again.')
    },2000)
    void s.writer.write(new TextEncoder().encode(line)).then(()=>{s.writing=false},()=>{
      if(session.current===s)disconnect('Could not send to the board. Check the connection and reconnect.')
    })
  }
  return {supported:!!serial,connect,disconnect,state,reading,message,delivery,
    send,personal,setPersonal,feedback,setFeedback,mirror,setMirror}
}
