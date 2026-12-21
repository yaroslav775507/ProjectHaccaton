import React,{useEffect,useState} from 'react';
import {Radio,ChevronDown} from 'lucide-react';
import {Plot,Gauge} from './chart';
import {price} from './data';

const stamp=t=>new Date(t).toISOString().slice(0,19).replace('T',' ')+' UTC';
const reasons={
  WARMUP:'Источник собирает окно из 64 свечей.',
  STALE:'Окно устарело. Ожидаем новые данные.',
  NO_DATA:'Нет данных для выбранного инструмента.',
  DUPLICATE:'Получено несколько окон одного инструмента.',
  UNCLOSED_OR_FUTURE:'Проверьте время сервера и закрытие свечей.'
};

function Feed({model,stop,help,selection,choose}){
  const [data,setData]=useState(null),[error,fail]=useState('');
  const symbol=selection||data?.symbol||'';
  const [expired,expire]=useState(false);
  useEffect(()=>{
    let timer,expiry;
    const controller=new AbortController();
    let target=selection;
    async function refresh(){
      const start=performance.now();
      try{
        const res=await fetch('/api/live?'+new URLSearchParams({symbol:target,key:model.id}),{
          method:'POST',headers:{'X-Dashboard':'live'},signal:controller.signal
        });
        const next=await res.json();
        if(controller.signal.aborted)return;
        if(!res.ok){fail(next.detail||'Ошибка Live');return}
        clearTimeout(expiry);
        const left=next.ttl-(performance.now()-start);
        expire(left<=0);
        if(left>0)expiry=setTimeout(()=>expire(true),left);
        setData(next);
        if(!target)target=next.symbol;
        timer=setTimeout(refresh,60000);
      }catch{
        if(!controller.signal.aborted)fail('Нет связи с дашбордом.');
      }
    }
    refresh();
    return ()=>{controller.abort();clearTimeout(timer);clearTimeout(expiry)};
  },[selection,model.id]);
  if(error)return <div className="panel empty" role="alert">{error}<button className="btn" onClick={stop}>Назад</button></div>;
  if(!data)return <div className="panel empty"><div className="spinner"/>Запрашиваем окна MarketScreener…</div>;
  const current=data.symbol===symbol;
  const last=data.bars?.at(-1)[4];
  const digits=Math.min(10,Math.max(2,4-Math.floor(Math.log10(last||1))));
  return <>
    <div className="toolbar">
      <div className="market">
        <label className="btn liveSelect">{symbol||'Инструмент'}<ChevronDown size={15}/>
          <select aria-label="Инструмент Live" value={symbol} onChange={e=>choose(e.target.value)}>
            {!data.symbols.includes(symbol)&&<option value={symbol}>{symbol||'Нет данных'}</option>}
            {data.symbols.map(s=><option key={s}>{s}</option>)}
          </select>
        </label>
        {current&&!expired&&last!=null&&<strong>{price(last,digits)}</strong>}
      </div>
      <span className="liveMeta">Готово {data.ready} из {data.symbols.length} · {stamp(data.generated)}</span>
    </div>
    {!current||data.reason||expired?<div className="panel empty" role="status">
      {!current?'Обновление…':expired?reasons.STALE:reasons[data.reason]||'Окно не прошло проверку · '+data.reason}
    </div>:<div className="hero">
      <section className="panel chart">
        <div className="bar"><h2>64 свечи</h2><span className="grow"/><span className="liveMeta">Закрытие · {stamp(data.closed)}</span></div>
        <Plot bars={data.bars} start={0} end={data.bars.length-1} digits={digits} showVolume numbered/>
      </section>
      <Gauge row={data.row} model={model} horizon={10} help={help}/>
    </div>}
  </>
}

export function Live({models,help,configured}){
  const options=models.filter(m=>['v2','flat','v1'].includes(m.id));
  const [key,setKey]=useState(options[0]?.id),[active,setActive]=useState(configured);
  const [selection,choose]=useState('');
  const model=options.find(m=>m.id===key);
  if(!model)return <div className="panel empty">Для Live установите веса V2, Flat или V1 в artifacts/ и обновите страницу.</div>;
  return <>
    <div className="toolbar liveTools">
      <div className="market"><Radio size={19}/><h2>MarketScreener · Live</h2></div>
      <div className="market">
        <label className="btn liveSelect">{model.name}<ChevronDown size={15}/>
          <select aria-label="Модель Live" value={key} onChange={e=>setKey(e.target.value)}>
            {options.map(m=><option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
        </label>
        <button className="btn accent" onClick={()=>setActive(!active)}>{active?'Остановить':'Подключить'}</button>
      </div>
    </div>
    {active?<Feed selection={selection} choose={choose} key={key} model={model} stop={()=>setActive(false)} help={help}/>:
      <section className="panel empty">
        <Radio size={28}/>Выберите модель и нажмите «Подключить». Данные обновляются раз в минуту.
        {!configured&&<span>Укажите MS_API_USERNAME и MS_API_PASSWORD в окружении или .venv/.env.</span>}
      </section>}
  </>
}
