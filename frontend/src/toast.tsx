import {useEffect,useState} from 'react';
import {AlertTriangle,CheckCircle2,Info,X,XCircle} from 'lucide-react';
import './toast.css';

/** Small notifications in the corner: toast.success('Saved'), toast.error(e), toast.warn(..), toast.info(..).
 * Any component can call them; <Toaster/> (mounted once in the app) shows them. */
export type ToastKind='success'|'error'|'warn'|'info';
type Item={id:number;kind:ToastKind;title:string;text?:string};
const EVENT='aeromind-toast';let seq=0;
const message=(e:unknown)=>{let m=e instanceof Error?e.message:String(e??'');try{const j=JSON.parse(m);if(j?.detail)m=String(j.detail)}catch{/* plain text */}return m.replace(/^Error:\s*/,'')};
function emit(kind:ToastKind,title:string,text?:unknown){window.dispatchEvent(new CustomEvent<Item>(EVENT,{detail:{id:++seq,kind,title,text:text==null||text===''?undefined:message(text)}}))}
export const toast={
 success:(title:string,text?:string)=>emit('success',title,text),
 /** error('Upload failed', e) or error(e): the error's message is shown */
 error:(title:unknown,e?:unknown)=>e===undefined?emit('error',message(title)):emit('error',String(title),e),
 warn:(title:string,text?:string)=>emit('warn',title,text),
 info:(title:string,text?:string)=>emit('info',title,text),
};
const ICON={success:CheckCircle2,error:XCircle,warn:AlertTriangle,info:Info};
const LIFE={success:4000,info:5000,warn:7000,error:9000};

export function Toaster(){
 const [items,setItems]=useState<Item[]>([]);
 const close=(id:number)=>setItems(l=>l.filter(t=>t.id!==id));
 useEffect(()=>{const on=(e:Event)=>{const t=(e as CustomEvent<Item>).detail;
   setItems(l=>[...l.filter(x=>!(x.title===t.title&&x.text===t.text)),t].slice(-5));setTimeout(()=>close(t.id),LIFE[t.kind])};
  window.addEventListener(EVENT,on);return()=>window.removeEventListener(EVENT,on)},[]);
 return <div className="toasts" role="status" aria-live="polite">{items.map(t=>{const I=ICON[t.kind];return <div key={t.id} className={'toast '+t.kind} role={t.kind==='error'?'alert':undefined}>
  <I size={18}/><div><b>{t.title}</b>{t.text&&<span>{t.text}</span>}</div><button onClick={()=>close(t.id)} aria-label="Dismiss"><X size={14}/></button><i style={{animationDuration:LIFE[t.kind]+'ms'}}/>
 </div>})}</div>}
