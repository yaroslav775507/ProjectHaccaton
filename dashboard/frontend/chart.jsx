import React,{useEffect,useRef,useState} from 'react';
import {ChartCandlestick,ChartNoAxesCombined,ChartNoAxesColumn,Maximize2,Minimize2,Pause,Play,SkipBack,SkipForward,RotateCcw,ChevronDown,TrendingUp,TrendingDown,Minus,Info,Clock3} from 'lucide-react';
import {time,price,percent,period,color,probability,title} from './data';

export function Plot({numbered=false,bars,start,end,rows,digits,showVolume,signals,line,seek}) {
  const box=useRef(null);
  const [size,measure]=useState([800,340]);
  const [hover,setHover]=useState(null);
  useEffect(()=>{
    const observer=new ResizeObserver(([e])=>measure([e.contentRect.width,e.contentRect.height]));
    observer.observe(box.current);
    return ()=>observer.disconnect();
  },[]);
  useEffect(()=>setHover(null),[end,start,bars]);
  const [w,h]=size;
  const data=bars.slice(start,end+1);
  const low=Math.min(...data.map(r=>r[3])), high=Math.max(...data.map(r=>r[2]));
  const maxVol=Math.max(...data.map(r=>r[5]),1);
  const pad=Math.max((high-low)*.13,Math.pow(10,-digits));
  const top=high+pad, bottom=low-pad;
  const base=h-30, floor=showVolume?base*.80:base-5;
  const left=10, right=w-Math.max(73,price(high,digits).length*7.7+16);
  const step=(right-left)/Math.max(data.length,5);
  const x=i=>left+step*(i+.5);
  const y=p=>6+(top-p)/(top-bottom)*(floor-6);
  const vol=v=>v/maxVol*(base-floor-4);
  const last=data.at(-1), mark=hover==null?last:data[hover]||last;
  const markerColor=last[4]>=last[1]?'var(--buy)':'var(--sell)';
  const ticks=Math.max(2,Math.floor((right-left)/102));
  const priceTicks=Math.max(4,Math.floor(floor/32));
  const rawStep=(top-bottom)/priceTicks, mag=10**Math.floor(Math.log10(rawStep));
  const unit=[1,1.5,2,2.5,3,4,5,6,8,10].find(v=>v*mag>=rawStep)*mag;
  const index=e=>Math.min(data.length-1,Math.max(0,Math.floor((e.clientX-box.current.getBoundingClientRect().left-left)/step)));
  const points=data.map((r,i)=>x(i)+','+y(r[4])).join(' ');
  return <>
    <div className="ohlc"><span className="timeframe">1 мин</span>
      {['О','В','Н','З'].map((l,i)=><span key={l}>{l} <b className={mark[4]>=mark[1]?'buy':'sell'}>{price(mark[i+1],digits)}</b></span>)}
      <span className="volume">Объём <b>{mark[5].toLocaleString('ru-RU',{maximumFractionDigits:2})}</b></span>
    </div>
    <div className="plot" ref={box} onPointerMove={e=>setHover(index(e))} onPointerLeave={()=>setHover(null)}
         onClick={e=>seek?.(bars[start+index(e)][0])}>
      <svg width="100%" height="100%" aria-label="График минутных свечей и объёма">
        <defs><linearGradient id="area" x1="0" x2="0" y1="0" y2="1"><stop stopColor="var(--buy)" stopOpacity=".23"/><stop offset="1" stopColor="var(--buy)" stopOpacity="0"/></linearGradient></defs>
        {Array.from({length:priceTicks+2},(_,i)=>{
          const p=Math.ceil(bottom/unit)*unit+i*unit, cy=y(p);
          if(cy<8||cy>floor)return null;
          return <g key={i}><line x1={0} x2={right} y1={cy} y2={cy} className="gridline"/>
            {Math.abs(cy-y(last[4]))>18&&<text x={right+10} y={cy+4}>{price(p,digits)}</text>}</g>
        })}
        {data.map(([t],i)=>{
          const n=data.length/ticks;
          const stride=[1,2,5,10,15,20,30,60,120].find(v=>v>=n*.8)||120;
          return t%stride===0&&x(i)>20&&x(i)<right-18?<g key={t}>
            <line x1={x(i)} x2={x(i)} y1={0} y2={base} className="gridline"/>
            <text textAnchor="middle" x={x(i)} y={h-9}>{numbered?t:time(t)}</text>
          </g>:null;
        })}
        {line&&<><polygon points={x(0)+','+floor+' '+points+' '+x(data.length-1)+','+floor} fill="url(#area)"/>
          <polyline points={points} fill="none" stroke="var(--buy)" strokeWidth="2" strokeLinejoin="round"/></>}
        {data.map(([t,o,high,low,c,v],i)=>{
          const fill=c>=o?'var(--buy)':'var(--sell)';
          const bw=Math.max(1,step*.69);
          const pred=rows?.[start+i]?.[0];
          const show=signals&&pred&&pred!==rows?.[start+i-1]?.[0];
          return <g key={t} fill={fill}>
            {!line&&<><line x1={x(i)} x2={x(i)} y1={y(high)} y2={y(low)} stroke={fill} strokeWidth={step>7?1.3:1}/>
              <rect x={x(i)-bw/2} width={bw} y={Math.min(y(o),y(c))} height={Math.max(1,Math.abs(y(c)-y(o)))} rx=".65"/></>}
            {showVolume&&<rect x={x(i)-bw/2} width={bw} y={base-vol(v)} height={Math.max(1,vol(v))} opacity=".53" rx=".7"/>}
            {show?<path d="M0 0 L6 7 H2 V12 H-2 V7 H-6 Z" fill={pred===1?'var(--buy)':'var(--sell)'}
               stroke="var(--panel)" strokeWidth="1.1" strokeLinejoin="round"
               transform={'translate('+x(i)+' '+(pred===1?y(line?c:low)+5:y(line?c:high)-5)+') scale('+(step<5?.68:1)+') rotate('+(pred===1?0:180)+')'}/>:null}
          </g>
        })}
        <line x1="0" x2={right+4} y1={y(last[4])} y2={y(last[4])} stroke={markerColor} strokeDasharray="4 4" opacity=".8"/>
        <rect x={right+2} y={y(last[4])-10.5} width={w-right-6} height={21} rx="4" fill={markerColor}/>
        <text className="pricetag" x={(w+right)/2-1} y={y(last[4])+4} textAnchor="middle">{price(last[4],digits)}</text>
        {hover!=null&&<g>
          <line x1={x(hover)} x2={x(hover)} y1={0} y2={base} stroke="var(--muted)" strokeDasharray="4 4"/>
          <line y1={y(mark[4])} y2={y(mark[4])} x1={0} x2={right} stroke="var(--muted)" strokeDasharray="4 4"/>
          <circle cx={x(hover)} cy={y(mark[4])} r={4} fill="var(--text)" stroke="var(--bg)"/>
        </g>}
      </svg>
      {hover!=null&&<div className="tooltip" style={x(hover)<w*.52?{right:86}:{left:16}}>
        <b>{numbered?'Свеча '+mark[0]:time(mark[0])+' UTC'}</b>
        <span>Закрытие <strong>{price(mark[4],digits)}</strong></span>
        <span>RD <strong>{mark[6].toFixed(4)}</strong></span>
        {rows?.[start+hover]&&<b className={color(rows[start+hover][0])}>{title(rows[start+hover][0])} · {percent(probability(rows[start+hover]))}</b>}
      </div>}
    </div>
  </>
}

export function Controls({bars,end,seek,playing,setPlaying,speed,setSpeed}){
  return <div className="controls">
    <button className="icon" title="В начало дня" onClick={()=>seek(bars[0][0])}><RotateCcw size={16}/></button>
    <button className="icon" title="Назад на свечу" disabled={!end} onClick={()=>seek(bars[end-1][0])}><SkipBack fill="currentColor" size={15}/></button>
    <button className="play" aria-label={playing?'Пауза':'Воспроизвести'} onClick={()=>{
      if(!playing&&end===bars.length-1)seek(bars[0][0]);setPlaying(!playing)
    }}>{playing?<Pause size={17} fill="currentColor"/>:<Play size={17} fill="currentColor"/>}</button>
    <button className="icon" title="Вперёд на свечу" disabled={end===bars.length-1} onClick={()=>seek(bars[end+1][0])}><SkipForward size={15} fill="currentColor"/></button>
    <label className="speed">{speed}× <ChevronDown size={13}/><select aria-label="Скорость воспроизведения" value={speed} onChange={e=>setSpeed(+e.target.value)}>{[.5,1,2,4,8].map(n=><option key={n} value={n}>{n}×</option>)}</select></label>
    <span className="now">{time(bars[end][0])}</span>
    <input type="range" min="0" max={bars.length-1} value={end} aria-label="Позиция в истории"
      style={{'--progress':100*end/Math.max(1,bars.length-1)+'%'}} onChange={e=>seek(bars[+e.target.value][0])}/>
    <span className="finish">{time(bars.at(-1)[0])}</span>
  </div>
}

export function Chart({rows,model,span,setSpan,digits,controls,start}){
  const [volume,toggleVolume]=useState(true),[line,setLine]=useState(false),[signals,toggle]=useState(true),[full,expand]=useState(false);
  useEffect(()=>{
    const exit=e=>{if(e.key==='Escape')expand(false)};
    window.addEventListener('keydown',exit);
    return ()=>window.removeEventListener('keydown',exit);
  },[]);
  return <section className={'panel chart'+(full?' fullscreen':'')}>
    <div className="bar">
      <div className="group">
        <button className={'icon '+(!line?'on':'')} title="Свечи" onClick={()=>setLine(false)}><ChartCandlestick size={19}/></button>
        <button className={'icon '+(line?'on':'')} title="Линия" onClick={()=>setLine(true)}><ChartNoAxesCombined size={18}/></button>
      </div><span className="divider"/>
      <div className="ranges">{[30,60,120,240].map(n=><button key={n} className={n===span?'on':''} onClick={()=>setSpan(n)}>{period(n)}</button>)}</div>
      <span className="grow"/>
      <button className="signals" aria-pressed={signals} onClick={()=>toggle(!signals)} title="Начало нового сигнала на графике"><i className={'switch '+(signals?'checked':'')}/>Сигналы <span>{model.name}</span></button>
      <span className="divider"/>
      <button className={'icon '+(volume?'bright':'')} title="Объём" aria-pressed={volume} onClick={()=>toggleVolume(!volume)}><ChartNoAxesColumn size={18}/></button>
      <button className="icon" title={full?'Свернуть':'Развернуть'} onClick={()=>expand(!full)}>{full?<Minimize2 size={17}/>:<Maximize2 size={17}/>}</button>
    </div>
    <Plot {...controls} rows={rows} start={start} digits={digits} showVolume={volume} signals={signals} line={line}/>
    <Controls {...controls}/>
  </section>
}

export function Arrow({code,size=16}){
  const Icon=code===1?TrendingUp:code===-1?TrendingDown:Minus;
  return <Icon size={size} strokeWidth={2.25}/>;
}

export function Gauge({row,model,select,error,loading,help,retry,horizon}){
  const p=probability(row), code=row?.[0], tone=color(code);
  return <section className="panel forecast">
    <div className="forecastHead"><h2>Прогноз</h2>
      <button title="Как читать прогноз" className="icon" onClick={help}><Info size={15}/></button>
      {select?<button className="picker" onClick={select}><span className="miniDot"/>{model.name}<ChevronDown size={15}/></button>:<span className="picker">{model.name}</span>}
    </div>
    {!row?<div className="empty">{loading?<><div className="spinner"/>Расчёт прогноза…</>:error?<>{error}<button className="btn" onClick={retry}>Повторить</button></>:<>Нет прогноза<br/>Нужно 64 свечи подряд</>}</div>:p==null?
      <div className="empty"><b className={tone}>{title(code)}</b><p>{model.description}</p>Метод не оценивает вероятности</div>:<>
      <div className={'meter '+tone}>
        <svg viewBox="0 0 260 155" aria-hidden="true">
          {Array.from({length:62},(_,i)=><line key={i} x1={130} x2={130} y1={13} y2={30} stroke={i+.5<=p*62?'currentColor':'var(--track)'}
            strokeWidth="3.1" strokeLinecap="round" transform={'rotate('+(-104+i*208/61)+' 130 127)'}/>)}
        </svg>
        <div className="reading"><strong>{percent(p)}</strong><span><Arrow code={code} size={19}/>{title(code)}</span></div>
      </div>
      <div className="horizon"><Clock3 size={14}/>Горизонт {horizon} мин</div>
      <div className="probabilities">
        {[1,0,-1].map(k=><div key={k} className={'prob '+color(k)}>
          <div><i/>{title(k)}</div><div className="track"><div style={{width:row[k+2]*100+'%'}}/></div><b>{percent(row[k+2])}</b>
        </div>)}
      </div>
    </>}
  </section>
}
