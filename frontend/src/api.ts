export type Language = 'isl' | 'asl'
export const names = {isl: 'Indian Sign Language', asl: 'American Sign Language'}
export type Entry = {id:string; en:string; hi:string; practice:string; reference:string|null}
export type Model = {id:Language; name:string; ready:boolean; model_id:string|null; reason:string|null; supported:string[]; confirmations:number; source:string; terms:string; evaluation: {clips:number; per_sign:Record<string,{precision:number|null;recall:number|null}>}|null}
export type Shortcut = {id:string;phrase:string;hindi:string}
export class ApiError extends Error {
  constructor(message:string,public status:number){super(message)}
}
export async function api<T>(url:string, init?:RequestInit):Promise<T> {
  const res=await fetch(url,init)
  if(!res.ok) {
    let message='Request failed ('+res.status+').'
    try {const body=await res.json(); if(typeof body.detail==='string') message=body.detail} catch { /* Non-JSON error */ }
    throw new ApiError(message,res.status)
  }
  return res.json()
}
export const json=(value:unknown, method='POST'):RequestInit=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(value)})
export const errorText=(e:unknown)=>e instanceof Error ? e.message : String(e)
