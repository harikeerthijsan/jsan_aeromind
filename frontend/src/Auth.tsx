import React,{useEffect,useState} from 'react';
import {RadioTower,Eye,EyeOff,ShieldCheck,ArrowRight,CheckCircle2} from 'lucide-react';
import {AuthRole,AuthUser,json,request} from './api';
import {toast} from './toast';

export const ROLE_LEVEL:Record<AuthRole,number>={viewer:0,inspector:1,manager:2,admin:3};
export const roleAtLeast=(role:AuthRole,required:AuthRole)=>ROLE_LEVEL[role]>=ROLE_LEVEL[required];
export const roleLabel=(role:AuthRole)=>role.charAt(0).toUpperCase()+role.slice(1);

type AuthConfig={demo:boolean;accounts:{email:string;name:string;role:AuthRole}[];demo_password:string|null};
type LoginResult={token:string;expires_at:string;user:AuthUser};

export function LoginPage({onLogin}:{onLogin:(user:AuthUser,token:string)=>void}){
 const [email,setEmail]=useState(''),[password,setPassword]=useState(''),[remember,setRemember]=useState(true),[show,setShow]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState('');
 const [config,setConfig]=useState<AuthConfig|null>(null);
 useEffect(()=>{request<AuthConfig>('/api/v1/auth/config').then(setConfig).catch(()=>setConfig({demo:false,accounts:[],demo_password:null}))},[]);
 async function submit(event:React.FormEvent){event.preventDefault();setBusy(true);setError('');try{const result=await request<LoginResult>('/api/v1/auth/login',json('POST',{email,password,remember}));onLogin(result.user,result.token)}catch(e){const m=e instanceof Error&&e.message!=='Failed to fetch'?e.message:'Cannot reach the server: is the backend running?';setError(m);toast.error('Sign-in failed',m)}finally{setBusy(false)}}
 function chooseDemo(account:AuthConfig['accounts'][number]){setEmail(account.email);setPassword(config?.demo_password||'');setError('')}
 return <main className="auth-shell">
  <section className="auth-visual">
   <div className="auth-grid"/><div className="auth-orbit orbit-one"/><div className="auth-orbit orbit-two"/>
   <div className="auth-brand"><span><RadioTower size={25}/></span><strong>AERO<em>MIND</em></strong></div>
   <div className="auth-story"><span className="auth-kicker">INFRASTRUCTURE INTELLIGENCE</span><h1>Every tower.<br/>One trusted view.</h1><p>Secure inspection operations, AI-assisted review and digital-twin intelligence—connected in one workspace.</p><div className="auth-benefits"><span><CheckCircle2/>Role-controlled access</span><span><CheckCircle2/>Traceable inspection decisions</span><span><CheckCircle2/>Protected tower data</span></div></div>
   <div className="auth-trust"><ShieldCheck size={18}/><span>Enterprise-ready access control</span></div>
  </section>
  <section className="auth-form-side"><div className="auth-form-wrap">
   <div className="auth-mobile-brand"><RadioTower/><strong>AERO<em>MIND</em></strong></div>
   <div className="auth-heading"><span>WELCOME BACK</span><h2>Sign in to your workspace</h2><p>Use your AeroMind account to continue.</p></div>
   <form className="auth-form" onSubmit={submit}>
    <label>Work email<input type="email" autoComplete="username" value={email} onChange={e=>setEmail(e.target.value)} placeholder="name@company.com" required autoFocus/></label>
    <label>Password<div className="password-field"><input type={show?'text':'password'} autoComplete="current-password" value={password} onChange={e=>setPassword(e.target.value)} placeholder="Enter your password" required/><button type="button" onClick={()=>setShow(!show)} aria-label={show?'Hide password':'Show password'}>{show?<EyeOff/>:<Eye/>}</button></div></label>
    <label className="remember-row"><input type="checkbox" checked={remember} onChange={e=>setRemember(e.target.checked)}/><span>Keep me signed in for 7 days</span></label>
    {error&&<div className="auth-error">{error}</div>}
    <button className="auth-submit" disabled={busy}>{busy?'Signing in…':<>Sign in <ArrowRight size={18}/></>}</button>
   </form>
   {config?.demo&&<div className="demo-access"><div><b>Demo role access</b><small>Select an account to test its permissions.</small></div><div className="demo-grid">{config.accounts.map(a=><button type="button" key={a.email} onClick={()=>chooseDemo(a)}><span>{roleLabel(a.role)}</span><small>{a.name}</small></button>)}</div><p>Demo password: <code>{config.demo_password}</code></p></div>}
   <p className="auth-footer">Protected by encrypted, revocable sessions. Contact an administrator if you need access.</p>
  </div></section>
 </main>
}
