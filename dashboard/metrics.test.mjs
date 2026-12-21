import test from 'node:test';
import assert from 'node:assert/strict';
import {csvText} from './export.mjs';
import {score} from './metrics.mjs';

function sample(pred, actual, times=pred.map((_,i)=>i)) {
  const bars=[...times,times.at(-1)+10].map(t=>[t]);
  return score(pred.map(y=>y==null?null:[y]),actual,bars,0,pred.length,10);
}

test('delayed detection, missed movement and short false reversal',()=>{
  const s=sample([0,1,0,1,0,0],[1,1,1,1,-1,-1]);
  assert.equal(s.duration,6/5);
  assert.equal(s.falseRate,400);
  assert.equal(s.delay,1);
  assert.equal(s.missed,.5);
  assert.equal(s.acc,2/6);
  assert.equal(s.f1,2/9);
});

test('missing minutes and missing predictions split runs',()=>{
  for(const s of [sample([1,0,1],[1,1,1],[0,1,3]), sample([1,0,null,1],[1,1,1,1])]){
    assert.equal(s.falseRate,0);
    assert.equal(s.moves,2);
    assert.equal(s.duration,1);
  }
});

test('labels are available only after the horizon',()=>{
  const s=score([[1],[-1],[0]],[1,-1,0],[[0],[1],[10]],0,2,10);
  assert.equal(s.n,1);
  assert.equal(s.acc,1);
  assert.equal(s.falseRate,null);
  assert.equal(sample([0],[0]).missed,null);
  assert.equal(sample([0],[1]).delay,null);
  assert.equal(sample([null],[1]).duration,null);
});

test('first hit after ten bars is too late',()=>{
  const s=sample([...Array(10).fill(0),1],Array(11).fill(1));
  assert.equal(s.missed,1);
  assert.equal(s.delay,null);
});

test('CSV includes only selected bars, mature labels and real probabilities',()=>{
  const bars=[0,1,2,11].map(t=>[t,1,2,0.5,1.5,10,3]);
  const results={rule:{predictions:[null,[1,null,null,null],null,[0,null,null,null]]}};
  const csv=csvText(bars,[1,-1,1,0],[{id:'rule'}],results,1,3,'2026-10-22',10);
  assert.deepEqual(csv.split('\n'),[
    'UTC,open,high,low,close,volume,rd,actual,rule_class,rule_sell,rule_neutral,rule_buy',
    '2026-10-22T00:01:00Z,1,2,0.5,1.5,10,3,-1,1,,,',
    '2026-10-22T00:02:00Z,1,2,0.5,1.5,10,3,,,,,',
    '2026-10-22T00:11:00Z,1,2,0.5,1.5,10,3,,0,,,'
  ]);
});
