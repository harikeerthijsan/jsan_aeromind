import {useEffect,useState} from 'react';
import {Cpu} from 'lucide-react';
import {request} from './api';

/** Sidebar status card: where the GPU work runs and whether it is ready (/health). */
export function WorkerCard({collapsed}:{collapsed:boolean}){
 type H={ai_inference:string;model:string|null;gpu_worker:string;worker?:{online:boolean;gpu:string|null;seen_at:string}|null;storage:string};
 const [h,setH]=useState<H|null>(null);
 useEffect(()=>{let live=true;const load=()=>request<H>('/health').then(x=>live&&setH(x)).catch(()=>live&&setH(null));load();const t=setInterval(load,30000);return()=>{live=false;clearInterval(t)}},[]);
 const remote=h?.gpu_worker==='remote',online=remote?!!h?.worker?.online:h?.ai_inference==='ready';
 if(collapsed)return <div className={'ov-worker mini '+(online?'on':'off')} title={online?'GPU ready':remote?'GPU worker offline':'AI not ready'}><Cpu size={16}/></div>;
 return <div className={'ov-worker '+(online?'on':'off')}><div className="ov-worker-icon"><Cpu size={18}/></div>
  <b>{online?'GPU ready':remote?'GPU worker offline':'AI not ready'}</b>
  <small>{!h?'Checking…':remote?(online?`${h.worker?.gpu||'GPU'} · YOLO ${h.ai_inference==='ready'?'ready':h.ai_inference}`:'Start backend\\run-worker.ps1 on the GPU PC to run detection, 3D and AI checks.'):(online?`Local GPU · ${h.model||'YOLO'}`:`YOLO ${h.ai_inference.replaceAll('_',' ')}`)}</small>
  <span><i/>{remote?'Railway + local GPU worker':'Local server'}</span></div>;
}
