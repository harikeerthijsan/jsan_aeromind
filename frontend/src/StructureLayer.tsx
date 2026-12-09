import {useEffect,useMemo} from 'react';
import * as THREE from 'three';
import type {ThreeEvent} from '@react-three/fiber';
import type {CadScene,StructureMember,StructureView} from './api';

// CAD view of the fitted structures (backend app/structure_fit.py): members are in the LiDAR model's local metres (z up),
// placed in the viewer by the model's transform, like its points. In compare mode the previous survey is a translucent
// orange ghost, changed members are amber, added ones green, and parts the previous survey had but this one lacks are red.
export const CAD_COLOURS={member:'#d7dde5',rru:'#9aa5b4',generic:'#eef1f5',genericEdge:'#8792a2',edge:'#1d2433',selected:'#5fa8e6',changed:'#f59e0b',added:'#22c55e',removed:'#ef4444',ghost:'#fb923c'};
const UP=new THREE.Vector3(0,1,0);

/** One member as geometry in the model's local frame; null for a degenerate one. */
export function memberGeometry(m:StructureMember):THREE.BufferGeometry|null{
 const along=(p0:number[],p1:number[],g:THREE.BufferGeometry)=>{  // a +Y-aligned geometry stood from p0 to p1
  const a=new THREE.Vector3(...p0),b=new THREE.Vector3(...p1),d=b.clone().sub(a),len=d.length();if(len<1e-6)return null;
  g.applyMatrix4(new THREE.Matrix4().compose(a.clone().add(b).multiplyScalar(.5),new THREE.Quaternion().setFromUnitVectors(UP,d.normalize()),new THREE.Vector3(1,1,1)));return g};
 if(m.type==='frustum'){const len=Math.hypot(m.p1[0]-m.p0[0],m.p1[1]-m.p0[1],m.p1[2]-m.p0[2]);return along(m.p0,m.p1,new THREE.CylinderGeometry(m.r1,m.r0,len,40))}
 if(m.type==='ring'){const ax=new THREE.Vector3(...m.axis).normalize().multiplyScalar(m.h/2),c=new THREE.Vector3(...m.c);
  return along(c.clone().sub(ax).toArray(),c.clone().add(ax).toArray(),new THREE.CylinderGeometry(m.r,m.r,m.h,48))}
 if(m.type==='box'){const [across,out,up]=m.size;if(!(across>0&&out>0&&up>0))return null;
  const g=new THREE.BoxGeometry(across,out,up);  // x across, y outward, z up; turned so outward faces the bearing (0 = north = +y, clockwise)
  g.applyMatrix4(new THREE.Matrix4().makeRotationZ(-THREE.MathUtils.degToRad(m.bearing)).setPosition(...(m.center as [number,number,number])));return g}
 if(m.type==='plate'){const [w,h,t]=m.size;if(!(w>0&&h>0))return null;  // across, up its face, thickness
  const n=new THREE.Vector3(...m.normal).normalize(),up=new THREE.Vector3(...m.up).normalize(),x=new THREE.Vector3().crossVectors(up,n).normalize();
  const g=new THREE.BoxGeometry(w,h,Math.max(t,.02));g.applyMatrix4(new THREE.Matrix4().makeBasis(x,up,n).setPosition(...(m.center as [number,number,number])));return g}
 if(m.points.length<2)return null;return new THREE.BufferGeometry().setFromPoints(m.points.map(p=>new THREE.Vector3(...p)));
}

type Look={fill:string;edge:string;opacity:number};
function Member({member,look,onPick}:{member:StructureMember;look:Look;onPick?:(e:ThreeEvent<MouseEvent>)=>void}){
 const geo=useMemo(()=>memberGeometry(member),[member]);
 const edges=useMemo(()=>geo&&member.type!=='polyline'?new THREE.EdgesGeometry(geo,25):null,[geo,member.type]);
 const line=useMemo(()=>{if(!geo||member.type!=='polyline')return null;  // an assumed line (not seen in the scan) is dashed
  const l=new THREE.Line(geo,member.assumed?new THREE.LineDashedMaterial({color:look.edge,dashSize:.15,gapSize:.1,transparent:true,opacity:look.opacity*.8}):new THREE.LineBasicMaterial({color:look.edge,transparent:look.opacity<1,opacity:look.opacity}));
  if(member.assumed)l.computeLineDistances();return l},[geo,member.type,member.assumed,look.edge,look.opacity]);
 useEffect(()=>()=>{geo?.dispose();edges?.dispose()},[geo,edges]);
 if(!geo)return null;
 if(line)return <primitive object={line}/>;
 const ghost=look.opacity<1;
 return <group>
  <mesh geometry={geo} onClick={onPick} renderOrder={ghost?20:10}><meshStandardMaterial color={look.fill} roughness={.85} metalness={.05} transparent={ghost} opacity={look.opacity} depthWrite={!ghost} side={THREE.DoubleSide}/></mesh>
  {edges&&<lineSegments geometry={edges} renderOrder={ghost?21:11} raycast={()=>{}}><lineBasicMaterial color={look.edge} transparent={ghost} opacity={ghost?Math.min(1,look.opacity*2.5):1}/></lineSegments>}
 </group>;
}

const toMatrix=(m:number[][])=>new THREE.Matrix4().set(...(m.flat() as Parameters<THREE.Matrix4['set']>));
/** A fit's metres -> viewer: its own frame (photo-built models), else the LiDAR model's transform. */
export const fitMatrix=(v:StructureView,transform:number[][])=>toMatrix(v.fit.frame?.to_viewer||transform);

/** Which parts the CAD view draws: the recognised structures, the generic shapes round them, the assumed (not seen) parts. */
export type CadLayers={recognised:boolean;generic:boolean;assumed:boolean};
const ALL:CadLayers={recognised:true,generic:true,assumed:true};

export default function StructureLayer({transform,structures,scene,layers=ALL,compare,selected,onPick}:{transform:number[][];structures:StructureView[];scene?:CadScene|null;layers?:CadLayers;compare:boolean;selected:number|null;onPick?:(id:number)=>void}){
 const shown=(m:StructureMember)=>m.assumed?layers.assumed:layers.recognised;
 return <group>
  {scene&&layers.generic&&<group matrixAutoUpdate={false} matrix={toMatrix(scene.frame?.to_viewer||transform)}>
   {scene.members.map(m=><Member key={m.id} member={m} look={{fill:CAD_COLOURS.generic,edge:CAD_COLOURS.genericEdge,opacity:.85}}/>)}</group>}
  {structures.map(v=>{
   const kindOf=new Map(v.changes.filter(c=>c.ref&&(c.kind==='changed'||c.kind==='added')).map(c=>[c.ref!,c.kind]));
   const removed=new Set(v.changes.filter(c=>c.kind==='removed'&&c.previous_ref).map(c=>c.previous_ref!));
   const pick=onPick&&((e:ThreeEvent<MouseEvent>)=>{e.stopPropagation();onPick(v.structure.id)});
   const edge=v.structure.id===selected?CAD_COLOURS.selected:CAD_COLOURS.edge;
   const plain=(ref:string)=>ref.startsWith('rrus[')?CAD_COLOURS.rru:CAD_COLOURS.member;  // radios darker than the steel they hang on
   const fill=(ref:string)=>!compare?plain(ref):kindOf.get(ref)==='changed'?CAD_COLOURS.changed:kindOf.get(ref)==='added'?CAD_COLOURS.added:plain(ref);
   return <group key={v.structure.id} matrixAutoUpdate={false} matrix={fitMatrix(v,transform)}>
    {v.fit.geometry.map((m,i)=>shown(m)&&<Member key={'c'+i} member={m} look={{fill:fill(m.ref),edge:m.type==='polyline'&&compare&&kindOf.has(m.ref)?fill(m.ref):edge,opacity:m.assumed?.4:1}} onPick={pick}/>)}
    {compare&&v.previous?.geometry?.map((m,i)=>removed.has(m.ref)
     ?<Member key={'r'+i} member={m} look={{fill:CAD_COLOURS.removed,edge:CAD_COLOURS.removed,opacity:.55}}/>
     :<Member key={'p'+i} member={m} look={{fill:CAD_COLOURS.ghost,edge:CAD_COLOURS.ghost,opacity:.18}}/>)}
   </group>})}
 </group>;
}

/** Centre and height of a structure in viewer coordinates, for focusing the camera on it. */
export function structureFocus(v:StructureView,transform:number[][]){
 type F=Extract<StructureMember,{type:'frustum'}>;const shaft=v.fit.geometry.find(m=>m.type==='frustum'&&m.ref==='shaft') as F|undefined;
 const legs=v.fit.geometry.filter(m=>m.type==='frustum'&&m.ref.startsWith('leg_lines[')) as F[],low=Math.min(...legs.map(m=>m.p0[2]));
 const foot=shaft?shaft.p0:legs.length?[0,1,2].map(i=>{const at=legs.filter(m=>m.p0[2]<=low+.01);return at.reduce((a,m)=>a+m.p0[i],0)/at.length}):null;  // a lattice: its legs' foot
 if(!foot)return null;
 const M=fitMatrix(v,transform),h=v.fit.params.height||0;
 const base=new THREE.Vector3(...foot),mid=base.clone().add(new THREE.Vector3(0,0,h/2)).applyMatrix4(M),top=base.clone().add(new THREE.Vector3(0,0,h)).applyMatrix4(M);
 return {center:mid,size:top.distanceTo(base.applyMatrix4(M))};
}
