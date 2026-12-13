import {useState} from 'react'
import {Cable, Unplug, Vibrate} from 'lucide-react'
import type {useHardware} from './hardware'
import './hardware.css'

type Board=ReturnType<typeof useHardware>
const fingers=['Thumb','Index','Middle','Ring','Little']

function SensorReadings({data}:{data:NonNullable<Board['reading']>}){
  const [open,setOpen]=useState<number[]>()
  const [closed,setClosed]=useState<number[]>()
  const span=closed?.map((n,i)=>n-(open?.[i]??0))
  const weak=span?.some(n=>Math.abs(n)<80)
  return <div className="sensor-data">
    <h3>Finger bend</h3>
    <div className="flex-values">{data.flex.map((raw,i)=>{
      const calibrated=open&&span&&!weak
      const value=calibrated?Math.round(Math.min(1,Math.max(0,(raw-open[i])/span[i]))*100):raw
      return <div key={i}><span>{fingers[i]}</span><strong>{value}{calibrated?'%':''}</strong>
        <meter aria-label={fingers[i]} min={0} max={calibrated?100:4095} value={value}/></div>
    })}</div>
    <div className="board-actions">
      <button className="secondary" onClick={()=>{setOpen(data.flex);setClosed(undefined)}}>Set open hand</button>
      <button className="secondary" disabled={!open} onClick={()=>setClosed(data.flex)}>Set closed hand</button>
      {open&&<button className="text-btn" onClick={()=>{setOpen(undefined);setClosed(undefined)}}>Reset calibration</button>}
    </div>
    <p className="small">{weak?'Too little change in one or more fingers. Check the sensors and set both positions again.':
      closed?'Bend percentages use this session’s open and closed readings.':
      open?'Make a fist, then select Set closed hand.':'Raw readings range from 0 to 4095. Straighten your fingers and select Set open hand to calibrate.'}</p>
    <div className="motion-values">
      <div><b>Motion sensor</b>{data.imu?<><p>Acceleration (m/s²) · {data.imu.slice(0,3).map(n=>n.toFixed(2)).join(' / ')}</p>
        <p>Rotation (rad/s) · {data.imu.slice(3).map(n=>n.toFixed(2)).join(' / ')}</p></>:<p>No reading</p>}</div>
      <div><b>OLED display</b><p>{data.oled?'Detected':'Not detected'}</p></div>
    </div>
  </div>
}

export function HardwarePane({board,testSpeaker,canSpeak}:{board:Board;testSpeaker:()=>void;canSpeak:boolean}){
  const idle=board.state==='Disconnected'
  return <section className="panel hardware" aria-label="Hardware">
    <div className="panel-head"><h2><Cable size={19}/>Glove & display</h2>
      <span role="status" className={'badge '+(board.reading?'positive':'')}>{board.state}</span></div>
    <div className="board-body">
      <p className="small">The laptop camera recognizes signs. Connect a glove to check finger and wrist movement and show confirmed captions on its display.</p>
      <div className="board-actions">
        {idle?<button className="secondary" disabled={!board.supported} onClick={board.connect}><Cable size={16}/>Connect hardware</button>:
          <button className="secondary" onClick={()=>board.disconnect()}><Unplug size={16}/>{board.reading?'Disconnect hardware':'Cancel connection'}</button>}
        {board.reading&&<button className="secondary" onClick={()=>board.send('Display test','test')}><Vibrate size={16}/>Test board</button>}
        <button className="text-btn" disabled={!canSpeak} onClick={testSpeaker}>Test speaker</button>
      </div>
      {!board.supported&&<p className="small">Use desktop Chrome or Edge on localhost to connect a serial device. Camera recognition is still available.</p>}
      {board.message&&<p className="alert" role="status">{board.message}</p>}
      {idle&&board.supported&&<details><summary>Connection help</summary><p className="small">Use the supplied ESP32 firmware. Plug in the USB data cable or pair the Bluetooth serial board first. Close any serial monitor, then choose the board’s port. Audio uses your computer’s selected speaker.</p></details>}
      {board.reading&&<>
        <div className="board-options">
          <label><input type="checkbox" checked={board.mirror} onChange={e=>board.setMirror(e.target.checked)}/>Send confirmed captions</label>
          <label><input type="checkbox" disabled={!board.mirror} checked={board.mirror&&board.personal} onChange={e=>board.setPersonal(e.target.checked)}/>Include personal shortcuts</label>
          <label><input type="checkbox" checked={board.feedback} onChange={e=>board.setFeedback(e.target.checked)}/>Vibrate on receipt</label>
        </div>
        {board.delivery&&<p role="status" className="small">{board.delivery}</p>}
        <SensorReadings data={board.reading}/>
        <p className="small">Readings stay in this session. They do not trigger speech. Leaving live recognition disconnects the board.</p>
      </>}
    </div>
  </section>
}
