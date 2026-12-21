import React,{useEffect,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {CalendarDays,ChartCandlestick,Check,ChevronDown,ChevronLeft,ChevronRight,CircleHelp,Clock3,Cpu,Database,Download,GitCompareArrows,Layers3,Network,Plus,Search,Sun,Moon,X,Boxes,Workflow,Info,ArrowUpRight,ArrowDownRight} from 'lucide-react';
import {Chart,Gauge,Controls,Arrow} from './chart';
import {get,time,percent,period,price,color,title,useMarket,probability,download} from './data';
import {score} from './metrics.mjs';
import './style.css';
import {Live} from './live';
import {Radio} from 'lucide-react';

const tabs=[['Обзор',ChartCandlestick],['Сравнение',GitCompareArrows],['Модели',Boxes],['Live',Radio]];
const dateLabel=d=>new Date(d+'T00:00Z').toLocaleDateString('ru-RU',{timeZone:'UTC',day:'numeric',month:'long',year:'numeric'}).replace(' г.','');
const minutes=x=>x==null?'—':x.toFixed(2).replace('.',',');
const fmt=x=>x==null?'—':x.toFixed(3).replace('.',',');
function ModelIcon({id}) {
  const [Icon,hue]=({majority:[Layers3,'#a8b7cb'],rule:[Workflow,'#edb75c'],v1:[Boxes,'#6da9ff'],flat:[Network,'#ad94ff']})[id]??[Cpu,'#40d4c2'];
  return <i className="modelIcon" style={{'--hue':hue}}><Icon size={17}/></i>
}
function Header({tab,change,light,theme,help,online}){
  return <header><div className="shell nav">
    <button className="brand" onClick={()=>change(0)}><img src="/mark.svg" alt="" width="33"/>MarketScreener</button>
    <nav>{tabs.map(([label,Icon],i)=><button key={i} className={tab===i?'current':''} onClick={()=>change(i)}><Icon size={17}/>{label}</button>)}</nav>
    <div className="tools">{tab!==3&&<span className={'status '+(online?'buy':'sell')}><i/>{online?'Локальный архив':'Нет связи'}</span>}
      <span className="divider"/>
      <button className="icon" title="Сменить тему" onClick={theme}>{light?<Moon size={18}/>:<Sun size={18}/>}</button>
      <button className="icon" title="Справка" onClick={help}><CircleHelp size={18}/></button>
    </div>
  </div></header>
}

function SymbolIcon({symbol}){
  return symbol==='ZEC'?<svg viewBox="0 0 40 40" width="36" height="36" className="coin"><circle cx="20" cy="20" r="20" fill="#f3b540"/><path fill="#171c24" d="M18 6h4v4h7v4L17 26h12v4h-7v4h-4v-4h-7v-4l12-12H11v-4h7z"/></svg>:<i className="coin otherCoin">{symbol.slice(0,1)}</i>
}

function Toolbar({symbol,changeSymbol,date,dates,setDate,change,priceText,range,currentTime,seek,intervals}){
  const pos=dates.indexOf(date);
  const dataset=Object.entries(intervals).find(([_,[a,b]])=>a<=date&&date<b)?.[0];
  return <div className="toolbar">
    <div className="market">
      <button className="symbol" onClick={changeSymbol}><SymbolIcon symbol={symbol}/>{symbol}<ChevronDown size={17}/></button>
      <span className="divider"/>
      <strong>{priceText}</strong>
      {change!=null&&<span className={'move '+(change>=0?'buy':'sell')}>{change>=0?<ArrowUpRight size={15}/>:<ArrowDownRight size={15}/>}{change>=0?'+':''}{percent(change)}</span>}
      <span className="sub">за {period(range)}</span>
    </div>
    <div className="dateTools">
      <span className="archive"><Database size={14}/>{{train:'Обучение',validation:'Валидация',test:'Тест'}[dataset]} · История</span>
      <div className="dateField">
        <button className="icon" disabled={pos===0} title="Предыдущий день" onClick={()=>setDate(dates[pos-1])}><ChevronLeft size={16}/></button>
        <label><CalendarDays size={16}/>{dateLabel(date)}<select value={date} aria-label="Дата" onChange={e=>setDate(e.target.value)}>{dates.map(v=><option key={v} value={v}>{dateLabel(v)}</option>)}</select></label>
        <button className="icon" disabled={pos===dates.length-1} title="Следующий день" onClick={()=>setDate(dates[pos+1])}><ChevronRight size={16}/></button>
      </div>
      <label className="clock"><Clock3 size={15}/><input aria-label="Время UTC" type="time" value={time(currentTime)} onChange={e=>{if(e.target.value)seek(Math.round(e.target.valueAsNumber/60000))}}/><span>UTC</span></label>
    </div>
  </div>
}

function Signals({values,start,end,seek,bars,horizon,truth}){
  const seq=values?.slice(start,end+1);
  return <div className={'stripe'+(end-start>120?' dense':'')} title="Сигналы по минутам. Нажмите для перехода" onClick={e=>{
    e.stopPropagation();
    const r=e.currentTarget.getBoundingClientRect();
    seek(bars[Math.min(end,start+Math.floor((e.clientX-r.left)/r.width*(end-start+1)))][0])
  }}>{seq?.map((row,i)=>{
    const code=truth?(bars[start+i][0]+horizon<=bars[end][0]?row:null):row?.[0];
    return <i className={color(code)} key={i} title={time(bars[start+i][0])+' · '+title(code)}/>
  })}</div>
}

function Table({models,primary,setPrimary,remove,span,choose,results,problems,controls,start,metrics,help,save}){
  const {bars,end,seek}=controls;
  return <section className="panel tableBox">
    <div className="heading">
      <h2>Сравнение моделей</h2><span className="count">{models.length}</span>
      <button title="Как считаются метрики" className="icon" onClick={help}><Info size={15}/></button>
      <span className="grow"/>
      <button className="icon download" onClick={save} title="Экспорт CSV" disabled={models.some(m=>!results[m.id])}><Download size={17}/></button>
      <button className="btn accent" onClick={choose}><Plus size={16}/>Добавить модель</button>
    </div>
    <div className="scroll"><table>
      <thead><tr><th>Модель</th><th>Сигнал</th><th>Вероятность</th><th>Динамика за {period(span)}</th><th>Accuracy</th><th>Macro-F1</th><th/></tr></thead>
      <tbody>{models.map(m=>{
        const data=results[m.id]?.predictions, row=data?.[end], code=row?.[0], p=probability(row), stats=metrics[m.id];
        return <tr key={m.id} onClick={()=>setPrimary(m.id)} className={primary===m.id?'activeRow':''}>
          <td><button className="modelName" title={'Показать '+m.name+' на графике'}><ModelIcon id={m.id}/>{m.name}{primary===m.id&&<ChartCandlestick size={15} className="buy"/>}</button></td>
          <td><span title={problems[m.id]} className={'tag '+color(code)}>{row&&<Arrow code={code}/>}{data?title(code):problems[m.id]?'Ошибка':'Расчёт…'}</span></td>
          <td><div className={'likelihood '+color(code)}><div className="track"><div style={{width:(p??0)*100+'%'}}/></div><b>{percent(p)}</b></div></td>
          <td><Signals values={data} {...{bars,seek,start,end}}/></td>
          <td title={stats.correct+' из '+stats.n}>{percent(stats.acc)}</td>
          <td>{fmt(stats.f1)}</td>
          <td><button title={'Убрать '+m.name} className="icon delete" disabled={models.length===1} onClick={e=>{e.stopPropagation();remove(m.id)}}><X size={15}/></button></td>
        </tr>
      })}</tbody>
    </table></div>
  </section>
}

function Compare({models,results,metrics,controls,start,book,horizon,span,setSpan,choose,save,help}){
  const {bars,end,seek}=controls;
  const props={bars,start,end,seek,horizon};
  return <>
    <section className="panel comparison">
      <div className="heading"><h2>Сигналы по минутам</h2><button className="icon" onClick={help}><Info size={16}/></button><span className="grow"/>
        <div className="ranges">{[30,60,120,240].map(n=><button key={n} className={span===n?'on':''} onClick={()=>setSpan(n)}>{period(n)}</button>)}</div>
        <button className="btn accent" onClick={choose}><Plus size={15}/>Модели</button>
      </div>
      <div className="legend">{[1,0,-1,null].map(k=><span key={k} className={color(k)}><i/>{title(k)}</span>)}</div>
      {models.map(m=><div className="compareRow" key={m.id}><div className="modelName"><ModelIcon id={m.id}/>{m.name}</div>
        <Signals values={results[m.id]?.predictions} {...props}/></div>)}
      <div className="compareRow actual"><div className="modelName"><Check size={17}/>Факт</div><Signals truth values={book.truth} {...props}/></div>
      <div className="timeRow"><span>{time(bars[start][0])}</span><span>{time(bars[end][0])} UTC</span></div>
      <Controls {...controls}/>
    </section>
    <div className="heading plain"><h2>Качество за {period(span)}</h2><span className="grow"/><button className="btn" onClick={save} disabled={models.some(m=>!results[m.id])}><Download size={15}/>Экспорт CSV</button></div>
    <section className="panel diagnostics">
      <div className="scroll"><table>
        <thead><tr><th>Модель</th><th>Окон</th><th>Accuracy</th><th>Macro-F1</th>
          <th>Состояние, мин</th><th>Ложных / 1000</th><th>Пропуск серий</th><th>Задержка, мин</th></tr></thead>
        <tbody>{models.map(m=>{
          const s=metrics[m.id];
          return <tr key={m.id}><td><span className="modelName"><ModelIcon id={m.id}/>{m.name}</span></td>
            <td>{s.n}</td><td>{percent(s.acc)}</td><td>{fmt(s.f1)}</td>
            <td>{minutes(s.duration)}</td><td>{minutes(s.falseRate)}</td>
            <td title={'Найдено серий: '+s.found+' из '+s.moves}>{percent(s.missed)}</td><td>{minutes(s.delay)}</td></tr>
        })}</tbody>
      </table></div>
      <p>Средняя длительность состояния и задержка указаны в минутах. Задержка учитывает только найденные серии. <button onClick={help}>Как считаем</button></p>
    </section>
    <div className="matrixGrid">{models.map(m=>{
      const s=metrics[m.id];
      return <section key={m.id} className="panel matrix">
        <div className="modelName"><ModelIcon id={m.id}/>{m.name}<span className="grow"/><small>{s.n} оценок</small></div>
        <div className="pair"><span>Accuracy <b>{percent(s.acc)}</b></span><span>Macro-F1 <b>{fmt(s.f1)}</b></span></div>
        <small>Строки — факт, столбцы — прогноз</small>
        <div className="grid"><span/>{[1,0,-1].map(k=><span key={k}>{title(k)}</span>)}
          {[1,0,-1].map(k=><React.Fragment key={k}><span>{title(k)}</span>{[1,0,-1].map(c=><b className={k===c?'buy':s.cm[k+1][c+1]?'sell':''} key={c}>{s.cm[k+1][c+1]}</b>)}</React.Fragment>)}
        </div>
      </section>
    })}</div>
  </>
}

function ModelList({all,ids,toggle,results,problems,select,primary}){
  return <div className="modelList">{all.map(m=>{
    const checked=ids.includes(m.id);
    return <button key={m.id} title={problems[m.id]||results[m.id]?.version||m.id} disabled={!select&&checked&&ids.length===1}
        onClick={()=>select?select(m.id):toggle(m.id)}>
      <ModelIcon id={m.id}/><div><b>{m.name}</b><small>{m.description}</small></div>
      <span className="grow"/>
      {problems[m.id]&&<span className="sell">Ошибка</span>}
      {select?primary===m.id&&<Check size={18} className="buy"/>:<i className={'check '+(checked?'checked':'')}>{checked&&<Check size={14}/>}</i>}
    </button>
  })}</div>
}

function Modal({mode,close,list,symbols,selectSymbol,symbol}){
  const [q,setQ]=useState('');
  useEffect(()=>{
    const esc=e=>{if(e.key==='Escape')close()};
    window.addEventListener('keydown',esc);
    return ()=>window.removeEventListener('keydown',esc)
  },[]);
  const names=symbols.filter(s=>s.includes(q.toUpperCase().trim()));
  return <div className="veil" onMouseDown={e=>{if(e.target===e.currentTarget)close()}}>
    <section className="panel modal" role="dialog" aria-modal="true">
      <div className="heading"><h2>{{choose:'Модели для сравнения',primary:'Модель на графике',symbol:'Выбор инструмента',help:'Как читать дашборд'}[mode]}</h2><span className="grow"/><button className="icon" onClick={close} title="Закрыть"><X size={19}/></button></div>
      {mode==='symbol'?<>
        <label className="search"><Search size={18}/><input autoFocus placeholder="Найти инструмент" value={q} onChange={e=>setQ(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&names.length)selectSymbol(names[0])}}/></label>
        <div className="symbols">{names.length?names.map(s=><button key={s} onClick={()=>selectSymbol(s)}><SymbolIcon symbol={s}/>{s}{s===symbol&&<Check size={16} className="buy"/>}</button>):<p>Нет совпадений</p>}</div>
      </>:mode==='help'?<div className="help">
        <b>Live</b><p>Номера 1–64 обозначают порядок свечей в окне. Прогноз относится к последней закрытой свече. Выход из вкладки останавливает обновление.</p>
        <b>История, время UTC</b><p>Свечи закрыты. Время обозначает начало каждой минуты. Нажмите на свечу или переместите ползунок для просмотра прогноза в этот момент. Один шаг плеера равен одной свече. Пропущенные минуты не заполняются.</p>
        <b>Сигналы</b><p>Стрелка отмечает начало нового направленного сигнала. Модель анализирует 64 свечи подряд. Класс выбирается с учётом порогов, поэтому его вероятность может быть ниже другой. Она не показывает доходность.</p>
        <b>Факт и метрики</b><p>Для оценки нужна история 10 следующих минут. Пока эти свечи не закрылись по времени плеера, факт скрыт. Пропуски и границы выборок исключаются. Метрики относятся к видимому отрезку. Accuracy — доля совпадений, Macro-F1 — среднее F1 трёх классов, отсутствующий класс получает 0.</p>
        <b>Серии и задержка</b><p>Состояние длится до смены прогноза или разрыва. Ложное переключение — возврат к прежнему прогнозу через 1–2 минуты при неизменной разметке, в расчёте на 1000 смежных пар минут. Серия роста или снижения пропущена, если в первые 10 минут этой серии нет совпадения. Задержка — время до первого совпадения. Границы просмотра обрезают серии. Прочерк означает, что данных для расчёта нет.</p>
        <b>Смена модели</b><p>Выберите строку в таблице, чтобы сменить прогноз и маркеры. В разделе «Модели» можно подключить другие сборки. Обучение и валидация не дают независимой оценки качества.</p>
      </div>:<ModelList {...list} select={mode==='primary'?list.select:null}/>}
      {mode==='choose'&&<button className="solid" onClick={close}>Готово · {list.ids.length}</button>}
    </section>
  </div>
}

function Dashboard({catalog}){
  const symbols=Object.keys(catalog.symbols), all=catalog.models.filter(m=>m.available);
  const [symbol,setSymbol]=useState(symbols.includes('ZEC')?'ZEC':symbols[0]);
  const dates=catalog.symbols[symbol]??[];
  const [date,setDate]=useState(dates.at(-1)),[minute,setMinute]=useState(990);
  const [tab,setTab]=useState(symbols.length?0:3),[mode,modal]=useState(''),[span,setSpan]=useState(120);
  const [playing,setPlaying]=useState(false),[speed,setSpeed]=useState(1);
  const [retry,refresh]=useState(0),[light,setLight]=useState(localStorage.getItem('ms-theme')==='light');
  const [ids,setIds]=useState(()=>{
    const saved=localStorage.getItem('ms-replay-models')?.split(',').filter(id=>all.some(m=>m.id===id));
    return saved?.length?saved:all.map(m=>m.id)
  });
  const primary=ids[0], models=ids.map(id=>all.find(m=>m.id===id));
  const {book,results,problems,error}=useMarket(symbol,date,ids,retry);
  const bars=book?.bars??[], end=bars.length?Math.max(0,bars.findLastIndex(r=>r[0]<=minute)):0;
  const currentTime=bars[end]?.[0]??minute, start=bars.findIndex(r=>r[0]>currentTime-span);
  const horizon=catalog.horizon;
  const seek=n=>{setPlaying(false);setMinute(n)};
  const open=name=>{setPlaying(false);modal(name)};
  const updateDay=d=>{setPlaying(false);setDate(d)};
  const select=id=>{setIds([id,...ids.filter(k=>k!==id)]);modal('')};
  function toggle(id) {
    if(ids.includes(id)){
      if(ids.length>1)setIds(ids.filter(k=>k!==id))
    }else setIds([...ids,id])
  }
  useEffect(()=>localStorage.setItem('ms-replay-models',ids.join(',')),[ids]);
  useEffect(()=>{document.documentElement.classList.toggle('light',light);localStorage.setItem('ms-theme',light?'light':'dark')},[light]);
  useEffect(()=>{
    if(!playing||!book||ids.some(k=>!results[k]&&!problems[k]))return;
    if(end>=bars.length-1){setPlaying(false);return}
    const timer=setTimeout(()=>setMinute(bars[end+1][0]),1000/speed);
    return ()=>clearTimeout(timer)
  },[playing,book,end,speed,results,problems,ids]);
  const controls={bars,end,seek,playing,setPlaying,speed,setSpeed};
  const metrics=book?Object.fromEntries(ids.map(k=>[k,score(results[k]?.predictions,book.truth,bars,start,end,horizon)])):{};
  const last=bars[end]?.[4], digits=Math.min(10,Math.max(2,4-Math.floor(Math.log10(last||1))));
  const rows=results[primary]?.predictions;
  const list={all,ids,toggle,results,problems,primary,select};
  const help=()=>open('help'), choose=()=>open('choose'), save=()=>download(bars,book.truth,models,results,start,end,date,symbol,horizon);
  const again=()=>refresh(n=>n+1);
  return <>
    <Header tab={tab} change={i=>{setPlaying(false);setTab(i)}} light={light} theme={()=>setLight(!light)} help={help} online={!error}/>
    <main className="shell">
      {tab===3?<Live configured={catalog.liveConfigured} models={all} help={help}/>:!symbols.length&&tab!==2?
        <div className="panel empty">Для истории подготовьте .cache/series по инструкции в README.
          <button className="btn" onClick={()=>setTab(3)}>Перейти в Live</button></div>:<>
      {tab!==2&&<Toolbar {...{symbol,date,dates,seek,currentTime}} intervals={catalog.intervals} range={span} changeSymbol={()=>open('symbol')}
        setDate={updateDay} priceText={last?price(last,digits):'—'} change={last?last/bars[start][1]-1:null}/>}
      {Object.keys(problems).some(k=>ids.includes(k))&&<div className="warning">Не удалось загрузить {models.filter(m=>problems[m.id]).map(m=>m.name).join(', ')} <button className="btn" onClick={again}>Повторить</button></div>}
      {tab===2?<section className="panel library"><div className="heading"><h2>Доступные модели</h2><span className="count">{all.length}</span><span className="grow"/><button className="btn accent" onClick={()=>setTab(0)}>На график · {ids.length}</button></div>
        <p>Выберите модели для совместного просмотра. Прогнозы рассчитываются локально на одних и тех же свечах.</p>
        <ModelList {...list} select={null}/>
        <p>Majority и Rule работают без весов. Чтобы добавить V1, Flat или V2, установите соответствующие файлы из релиза в artifacts/ и обновите страницу.</p>
      </section>:!book?<div className="empty">{error?<>{error}<button className="btn" onClick={again}>Повторить</button></>:<><div className="spinner"/>Загрузка истории…</>}</div>:tab===1?
        <Compare {...{models,results,metrics,controls,start,book,horizon,span,setSpan,choose,save,help}}/>:
        <>
          <div className="hero">
            <Chart {...{rows,span,setSpan,digits,controls,start}} model={models[0]}/>
            <Gauge row={rows?.[end]} model={models[0]} select={()=>open('primary')} error={problems[primary]} loading={!rows&&!problems[primary]} retry={again} help={help} horizon={horizon}/>
          </div>
          <Table {...{models,primary,span,choose,results,problems,controls,start,metrics,help,save}} setPrimary={select} remove={toggle}/>
        </>}
      </>}
      <footer><span>MarketScreener · 1 мин</span><span>{tab===3?'Live · UTC':'Исторические данные · UTC'}</span></footer>
    </main>
    {mode&&<Modal {...{mode,list,symbols,symbol}} close={()=>modal('')} selectSymbol={s=>{
      setSymbol(s);if(!catalog.symbols[s].includes(date))updateDay(catalog.symbols[s].at(-1));modal('')
    }}/>}
  </>
}

function App(){
  const [data,setData]=useState(null), [error,setError]=useState('');
  useEffect(()=>{get('/api/catalog').then(setData).catch(()=>setError('Не удалось подключиться к API.'))},[]);
  return data?<Dashboard catalog={data}/>:<div className="empty intro">{error?<>{error}<button className="btn" onClick={()=>location.reload()}>Повторить</button></>:<><div className="spinner"/>MarketScreener</>}</div>
}
createRoot(document.getElementById('root')).render(<App/>);
