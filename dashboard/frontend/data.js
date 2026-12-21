import {csvText} from './export.mjs';
export {time} from './export.mjs';
import {useEffect, useState} from 'react';

export const color = x => x == null ? 'muted' : ['sell','neutral','buy'][x+1];
export const title = x => x == null ? 'Нет данных' : ['Снижение','Нейтрально','Рост'][x+1];
export const percent = x => x == null ? '—' : (100*x).toFixed(1).replace('.',',')+'%';
export const period = span => span<60 ? span+' мин' : span/60+' ч';
export const price = (x, decimals) => x.toLocaleString('ru-RU', {minimumFractionDigits:decimals,maximumFractionDigits:decimals});
export const probability = row => row?.[row[0]+2];

export async function get(url, signal){
  const res=await fetch(url,{signal});
  const data=await res.json();
  if(!res.ok) throw Error(data.detail||'Ошибка сервера');
  return data;
}

export function useMarket(symbol, date, ids, retry){
  const key=symbol+'/'+date;
  const [book,setBook]=useState({});
  const [results,setResults]=useState({});
  const [problems,setProblems]=useState({});
  const [error,setError]=useState('');
  useEffect(()=>{
    const control=new AbortController();
    setError('');setResults({});setProblems({});setBook({});
    if(!symbol||!date)return;
    get('/api/history/'+key,control.signal).then(data=>{
      if(!control.signal.aborted)setBook({...data,key});
    }).catch(e=>{if(!control.signal.aborted)setError(e.message)});
    return ()=>control.abort();
  },[key,retry]);
  useEffect(()=>{
    if(book.key!==key)return;
    const control=new AbortController();
    for (const id of ids){
      if(results[id]||problems[id])continue;
      get('/api/predictions/'+key+'/'+id, control.signal).then(data=>{
        if(!control.signal.aborted)setResults(prev=>({...prev,[id]:data}));
      }).catch(e=>{if(!control.signal.aborted)setProblems(prev=>({...prev,[id]:e.message}))});
    }
    return ()=>control.abort();
  },[key,book,ids.join(',')]);
  return {book:book.key===key?book:null,results,problems,error};
}

export function download(bars,truth,models,results,start,end,date,symbol,horizon){
  const csv=csvText(bars,truth,models,results,start,end,date,horizon);
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  link.download=symbol+'-'+date+'-'+bars[end][0]+'.csv';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
