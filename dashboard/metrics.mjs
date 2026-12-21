// Same run boundaries and ten-minute search as src.metrics.temporal.
// Skipped predictions and missing candles break both series.
function runs(samples, field) {
  const out=[];
  for (const [i, sample] of samples.entries()) {
    const prev=out.at(-1);
    if (!prev || prev.value!==sample[field] || sample.minute!==samples[i-1].minute+1)
      out.push({start:i, value:sample[field], length:1});
    else prev.length++;
  }
  return out;
}

function temporal(samples) {
  const n=samples.length;
  const decisions=runs(samples,'pred');
  let adjacent=0, falseCount=0, found=0, totalDelay=0;
  for(let i=1;i<n;i++) if(samples[i].minute===samples[i-1].minute+1) adjacent++;
  for(const {start,length} of decisions) {
    const a=start-1, b=start+length;
    if(length>2 || a<0 || b>=n) continue;
    if(samples[b].minute-samples[a].minute===b-a && samples[a].pred===samples[b].pred &&
       samples.slice(a,b+1).every(s=>s.actual===samples[a].actual)) falseCount++;
  }
  const moves=runs(samples,'actual').filter(r=>r.value!==0);
  for(const {start,length,value} of moves) {
    for(let k=0;k<Math.min(10,length);k++) {
      if(samples[start+k].pred===value) {
        found++;
        totalDelay+=k;
        break;
      }
    }
  }
  return {
    duration:n?n/decisions.length:null,
    falseRate:adjacent?1000*falseCount/adjacent:null,
    missed:moves.length?1-found/moves.length:null,
    delay:found?totalDelay/found:null,
    moves:moves.length,found
  };
}

export function score(rows, truth, bars, start, end, horizon) {
  const cm = Array.from({length:3},()=>[0,0,0]);
  let n=0, correct=0;
  const samples=[];
  for(let i=start;i<=end;i++){
    if(bars[i][0]+horizon>bars[end][0] || truth[i]==null || !rows?.[i]) continue;
    const pred=rows[i][0], actual=truth[i];
    samples.push({minute:bars[i][0],actual,pred});
    cm[actual+1][pred+1]++;
    n++;
    if(actual===pred)correct++;
  }
  const f1=cm.reduce((s,row,i)=>{
    const count=row.reduce((a,b)=>a+b)+cm.reduce((a,r)=>a+r[i],0);
    return s+(count?2*row[i]/count:0);
  },0)/3;
  return {...temporal(samples),cm,n,correct,acc:n?correct/n:null,f1:n?f1:null};
}
