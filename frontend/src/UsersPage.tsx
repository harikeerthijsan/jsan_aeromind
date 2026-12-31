import React,{useEffect,useState} from 'react';
import {Pencil,Trash2,UserPlus,Users,X} from 'lucide-react';
import {AuthRole,AuthUser,Permission,json,request} from './api';
import {roleLabel} from './Auth';
import {toast} from './toast';

/** Users & Roles (administrators): add, edit, deactivate and delete people. A role brings its usual permissions; others can be
 * chosen for one person. The server enforces every one of them (backend app/auth.py). */
const ROLES:AuthRole[]=['viewer','inspector','manager','admin'];
const ABOUT:Record<AuthRole,string>={viewer:'Read-only access to sites, twins, inventory and reports.',inspector:'Viewer access plus uploads, AI review, QC and defect decisions.',manager:'Inspector access plus site and inspection management.',admin:'Full access, configuration and user administration.'};
type Info={permissions:{key:Permission;label:string}[];roles:Record<AuthRole,Permission[]>};
const text=(e:unknown)=>e instanceof Error?e.message:String(e);
const same=(a:Permission[],b:Permission[])=>a.length===b.length&&a.every(p=>b.includes(p));

function UserDialog({user,self,info,onClose,onSaved}:{user:AuthUser|null;self:boolean;info:Info;onClose:()=>void;onSaved:(u:AuthUser)=>void}){
 const [f,setF]=useState({name:user?.name||'',email:user?.email||'',role:(user?.role||'viewer') as AuthRole,password:'',permissions:user?.permissions||info.roles.viewer});
 const [saving,setSaving]=useState(false),[error,setError]=useState('');
 useEffect(()=>{const k=(e:KeyboardEvent)=>{if(e.key==='Escape'&&!saving)onClose()};window.addEventListener('keydown',k);return()=>window.removeEventListener('keydown',k)},[onClose,saving]);
 const usual=same(f.permissions,info.roles[f.role]),toggle=(p:Permission)=>setF({...f,permissions:f.permissions.includes(p)?f.permissions.filter(x=>x!==p):[...f.permissions,p]});
 async function save(e:React.FormEvent){e.preventDefault();setSaving(true);setError('');
  const access=self?{}:{role:f.role,permissions:usual?null:f.permissions};
  try{const saved=user?await request<AuthUser>(`/api/v1/users/${user.id}`,json('PATCH',{name:f.name,email:f.email,...access,...(f.password?{password:f.password}:{})}))
    :await request<AuthUser>('/api/v1/users',json('POST',{name:f.name,email:f.email,password:f.password,...access}));
   toast.success(user?'User updated':'User created',saved.name);onSaved(saved)}
  catch(x){setError(text(x));setSaving(false)}}
 return <div className="modal-backdrop" onMouseDown={e=>{if(e.target===e.currentTarget&&!saving)onClose()}}><form className="user-modal um-modal" role="dialog" aria-label={user?'Edit user':'Add user'} onSubmit={save}>
  <div className="modal-title"><div><Users/><span><b>{user?`Edit ${user.name}`:'Add workspace user'}</b><small>{user?'Changes apply immediately.':'Give the least access they need.'}</small></span></div><button type="button" onClick={onClose} aria-label="Close"><X/></button></div>
  <label>Full name<input value={f.name} onChange={e=>setF({...f,name:e.target.value})} required minLength={2} maxLength={160} autoFocus/></label>
  <label>Work email<input type="email" value={f.email} onChange={e=>setF({...f,email:e.target.value})} required maxLength={255}/>{user&&<small>They sign in with this address.</small>}</label>
  <label>Role<select value={f.role} disabled={self} onChange={e=>{const role=e.target.value as AuthRole;setF({...f,role,permissions:info.roles[role]})}}>{ROLES.map(r=><option value={r} key={r}>{roleLabel(r)}</option>)}</select><small>{self?'You cannot change your own access.':ABOUT[f.role]}</small></label>
  <fieldset className="um-perms" disabled={self||f.role==='admin'}><legend>Permissions {f.role==='admin'?<em>administrators have all of them</em>:usual?<em>usual for this role</em>:<em className="custom">chosen for this person <button type="button" onClick={()=>setF({...f,permissions:info.roles[f.role]})}>Reset to role</button></em>}</legend>
   <label className="fixed"><input type="checkbox" checked disabled/>See sites, 3D twins, inventory and reports</label>
   {info.permissions.map(p=><label key={p.key}><input type="checkbox" checked={f.permissions.includes(p.key)} onChange={()=>toggle(p.key)}/>{p.label}</label>)}</fieldset>
  <label>{user?'New password':'Temporary password'}<input type="password" autoComplete="new-password" value={f.password} onChange={e=>setF({...f,password:e.target.value})} required={!user} minLength={10} maxLength={256} placeholder={user?'Leave empty to keep the current one':''}/><small>Minimum 10 characters.{user?` A new password signs ${self?'you':'them'} out everywhere.`:' Share it securely.'}</small></label>
  {error&&<div className="auth-error">{error}</div>}
  <div className="modal-actions"><button type="button" className="btn outline" onClick={onClose}>Cancel</button><button className="btn primary" disabled={saving}>{saving?'Saving…':user?'Save changes':'Create user'}</button></div>
 </form></div>}

function DeleteUser({user,onClose,onDeleted,onDeactivate}:{user:AuthUser;onClose:()=>void;onDeleted:()=>void;onDeactivate:()=>void}){
 const [busy,setBusy]=useState(false),[error,setError]=useState('');
 async function remove(){setBusy(true);setError('');try{await request(`/api/v1/users/${user.id}`,{method:'DELETE'});toast.success(`${user.name} deleted`);onDeleted()}catch(e){setError(text(e));setBusy(false)}}
 return <div className="modal-backdrop" onMouseDown={e=>{if(e.target===e.currentTarget&&!busy)onClose()}}><div className="user-modal um-modal" role="dialog" aria-label="Delete user">
  <div className="modal-title"><div><Trash2/><span><b>Delete {user.name}?</b><small>{user.email}</small></span></div><button type="button" onClick={onClose} aria-label="Close"><X/></button></div>
  <p className="um-text">The account is removed for good and they are signed out now. Their inspections, uploads and approvals stay, with their name on them.</p>
  {user.active&&<p className="um-text">If they may come back, deactivate the account instead: they cannot sign in, and you can turn it on again.</p>}
  {error&&<div className="auth-error">{error}</div>}
  <div className="modal-actions"><button className="btn outline" onClick={onClose} disabled={busy}>Cancel</button>{user.active&&<button className="btn outline" onClick={onDeactivate} disabled={busy}>Deactivate instead</button>}<button className="btn primary st-danger" onClick={remove} disabled={busy}>{busy?'Deleting…':'Delete user'}</button></div>
 </div></div>}

export default function UsersPage({current,onSelfChange}:{current:AuthUser;onSelfChange:(u:AuthUser)=>void}){
 const [users,setUsers]=useState<AuthUser[]|null>(null),[info,setInfo]=useState<Info|null>(null),[error,setError]=useState('');
 const [editing,setEditing]=useState<AuthUser|'new'|null>(null),[deleting,setDeleting]=useState<AuthUser|null>(null);
 const load=()=>Promise.all([request<AuthUser[]>('/api/v1/users'),request<Info>('/api/v1/users/permissions')]).then(([u,i])=>{setUsers(u);setInfo(i);setError('')}).catch(e=>setError(text(e)));
 useEffect(()=>{load()},[]);
 async function setActive(user:AuthUser,active:boolean){try{const u=await request<AuthUser>(`/api/v1/users/${user.id}`,json('PATCH',{active}));setUsers(l=>l&&l.map(x=>x.id===u.id?u:x));toast.success(`${u.name} ${active?'activated':'deactivated'}`)}catch(e){toast.error('Could not update the user',e)}}
 return <div className="users-page">
  <section className="role-summary">{ROLES.map(role=><div key={role} className={`role-card role-${role}`}><span>{roleLabel(role)}</span><b>{(users||[]).filter(u=>u.active&&u.role===role).length}</b><p>{ABOUT[role]}</p></div>)}</section>
  <section className="panel users-panel"><div className="panel-head"><div><h2>Workspace users</h2><p className="muted">Everyone signs in with their own account.</p></div><button className="btn primary" disabled={!info} onClick={()=>setEditing('new')}><UserPlus size={16}/> Add user</button></div>
   {error&&<div className="auth-error users-error">{error}</div>}
   {!users||!info?!error&&<div className="users-loading">Loading users…</div>:<div className="users-table-wrap"><table className="users-table"><thead><tr><th>User</th><th>Role and permissions</th><th>Status</th><th>Last sign in</th><th>Actions</th></tr></thead><tbody>{users.map(user=>{const self=user.id===current.id;return <tr key={user.id}>
    <td><div className="user-cell"><span>{user.name.split(/\s+/).map(v=>v[0]).join('').slice(0,2).toUpperCase()}</span><div><b>{user.name}{self&&<small className="you-label">You</small>}</b><small>{user.email}</small></div></div></td>
    <td><b className="um-role">{roleLabel(user.role)}</b>{user.custom_permissions&&<small className="um-custom" title={info.permissions.filter(p=>user.permissions.includes(p.key)).map(p=>p.label).join('\n')||'View only'}>Chosen permissions</small>}</td>
    <td><button className={`status-toggle ${user.active?'active':''}`} disabled={self} title={self?'You cannot deactivate your own account':user.active?'Deactivate':'Activate'} onClick={()=>setActive(user,!user.active)}><i/>{user.active?'Active':'Inactive'}</button></td>
    <td>{user.last_login?new Date(user.last_login).toLocaleString():'Never'}</td>
    <td><div className="um-actions"><button onClick={()=>setEditing(user)} aria-label={`Edit ${user.name}`}><Pencil size={13}/>Edit</button><button className="danger" disabled={self} onClick={()=>setDeleting(user)} aria-label={`Delete ${user.name}`}><Trash2 size={13}/>Delete</button></div></td></tr>})}</tbody></table></div>}
  </section>
  {editing&&info&&<UserDialog user={editing==='new'?null:editing} self={editing!=='new'&&editing.id===current.id} info={info} onClose={()=>setEditing(null)} onSaved={u=>{setEditing(null);if(u.id===current.id)onSelfChange(u);load()}}/>}
  {deleting&&<DeleteUser user={deleting} onClose={()=>setDeleting(null)} onDeleted={()=>{setDeleting(null);load()}} onDeactivate={()=>{setActive(deleting,false);setDeleting(null)}}/>}
 </div>
}
