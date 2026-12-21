export const pad = x => String(x).padStart(2,'0');
export const time = t => pad(Math.floor(t/60))+':'+pad(t%60);

export function csvText(bars,truth,models,results,start,end,date,horizon){
  const lines=[['UTC','open','high','low','close','volume','rd','actual',
    ...models.flatMap(m=>['class','sell','neutral','buy'].map(v=>m.id+'_'+v))]];
  for(let i=start;i<=end;i++){
    const [minute,...bar]=bars[i];
    lines.push([date+'T'+time(minute)+':00Z',...bar,minute+horizon<=bars[end][0]?truth[i]:null,
       ...models.flatMap(m=>results[m.id]?.predictions[i]??[null,null,null,null])]);
  }
  return lines.map(row=>row.join(',')).join('\n');
}
