import React from 'react';

/** Pages load when first opened, so signing in does not download the 3D engine, charts and maps.
 *
 * After a deployment, a tab that was already open asks for files that no longer exist. The page then reloads once and
 * gets the new version; if that does not help (e.g. offline), PageErrors offers a retry. */
const KEY='aeromind-chunk-reload';
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function lazyPage<T extends React.ComponentType<any>>(load:()=>Promise<{default:T}>){
 return React.lazy(()=>load().catch((e):Promise<{default:T}>=>{
  const last=Number(sessionStorage.getItem(KEY)||0);
  if(Date.now()-last<30000)throw e;
  sessionStorage.setItem(KEY,String(Date.now()));location.reload();
  return new Promise(()=>{})}))}

export class PageErrors extends React.Component<{children:React.ReactNode},{failed:boolean}>{
 state={failed:false};
 static getDerivedStateFromError(){return {failed:true}}
 render(){return this.state.failed?<section className="panel"><div className="empty"><p>This page could not be loaded. Check your connection and try again.</p><button className="btn outline" onClick={()=>location.reload()}>Reload</button></div></section>:this.props.children}
}
export const PageLoading=()=><section className="panel"><div className="empty"><p>Loading…</p></div></section>;
