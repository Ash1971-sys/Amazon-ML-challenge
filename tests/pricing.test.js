'use strict';
const assert=require('node:assert/strict');
const test=require('node:test');
const {features,trainModel,parseCSV,demoData,presets,predictionsCSV}=require('../web/model.js');
const model=trainModel(demoData(),true);
test('demo is reproducible and uses separate training and validation rows',()=>{
  assert.deepEqual(model.stats,trainModel(demoData(),true).stats);
  assert.equal(model.stats.count,896);
  assert.equal(model.stats.holdout,180);
  assert.ok(model.stats.model.mae<model.stats.baseline.mae);
  assert.ok(model.stats.model.smape<model.stats.baseline.smape);
});
test('recognizes multipacks, unit conversions and explicit liquid units',()=>{
  for(const s of ['2 × 250 g tea','2x250 g tea','2-pack tea 250 g','tea 250 g pack of 2']){
    const f=features(s);assert.equal(f.pack,2);assert.ok(Math.abs(f.oz-8.81849)<.001);
  }
  assert.equal(features('Coffee 2 lbs').oz,32);
  assert.equal(features('Coffee 3 fl oz').volume,true);
  assert.ok(Math.abs(features('Oil 1 liter').oz-features('Oil 1000 ml').oz)<.001);
  assert.equal(features('Coffee 12 oz').pack,1);
});
test('pack chart matches single prediction and changes with quantity',()=>{
  for(const text of presets){
    const r=model.estimate(text);
    assert.equal(r.price,r.curve.find(([n])=>n===r.f.pack)[1]);
    assert.ok(r.curve.at(-1)[1]>r.curve[0][1]);
    assert.equal(r.related.length,3);
    assert.ok(Number.isFinite(r.price)&&r.price>0);
  }
});
test('rejects empty, zero-pack and unsupported inputs',()=>{
  for(const t of ['','123','Coffee pack of 0','Coffee pack of 12000'])assert.throws(()=>model.estimate(t));
  assert.equal(model.estimate('zzzzzz').known.length,0);
});
test('CSV reader supports BOM, reordered headers, embedded commas, quotes and newlines',()=>{
  const r=parseCSV('\uFEFFcatalog_content,extra,sample_id\r\n"Tea ""rose"",\n4 oz",y,0009\r\n');
  assert.equal(r[0].id,'0009');
  assert.equal(r[0].text,'Tea "rose",\n4 oz');
});
test('rejects unsafe or duplicate IDs, missing fields and malformed quotes',()=>{
  const header='sample_id,catalog_content\n';
  for(const s of ['1,Tea\n1,Tea','1,"Tea','1,Bad,Row','2,','=1+1,Coffee','@bad,Tea','-cmd,Tea','+abc,Tea','1,A"b'])assert.throws(()=>parseCSV(header+s));
  assert.throws(()=>parseCSV('id,title\n1,Tea'));
});
test('ordered export preserves IDs, rounds prices and matches listing estimates',()=>{
  const r=model.batch([{id:'002',text:presets[0]},{id:'001',text:presets[1]}]);
  assert.equal(predictionsCSV(r),'sample_id,price\r\n002,'+model.estimate(presets[0]).price.toFixed(2)+'\r\n001,'+model.estimate(presets[1]).price.toFixed(2)+'\r\n');
});
test('custom training uses user prices and handles constant prices',()=>{
  const rows=parseCSV('catalog_content,price\n'+'Tea in a tin,38.50\n'.repeat(35),true);
  const custom=trainModel(rows);
  assert.equal(custom.stats.demo,false);
  assert.equal(custom.estimate('Tea').price,38.5);
  assert.equal(custom.stats.model.mae,0);
  assert.throws(()=>trainModel(rows.slice(0,29)));
  rows[20].price=-2;assert.throws(()=>trainModel(rows));
});
test('unrecognized terms are flagged, never inserted into the CSV',()=>{
  const rows=model.batch([{id:'a',text:'<script>zzzz</script>'}]);
  assert.equal(rows[0].weak,true);
  assert.ok(!predictionsCSV(rows).includes('script'));
});
test('reads labeled catalog quantity fields and converts units',()=>{
  assert.equal(features('Item Name: Tea\nValue: 2.0\nUnit: Count').pack,2);
  assert.equal(features('Item Name: Juice\nValue: 32\nUnit: Fluid Ounce').oz,32);
  assert.equal(features('Item Name: Coffee\nValue: 2\nUnit: Pound').oz,32);
});
test('no holdout rows affect the trained vocabulary or prices',()=>{
  const rows=demoData();
  const shuffled=Array.from(rows.keys());
  let state=2025;
  for(let i=shuffled.length-1;i>0;i--){
    state=(Math.imul(1664525,state)+1013904223)>>>0;
    const j=Math.floor(state/4294967296*(i+1));
    [shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]];
  }
  for(const i of shuffled.slice(0,180))rows[i]={text:'Unseen coffee',price:200};
  const changed=trainModel(rows);
  assert.deepEqual(changed.estimate(presets[0]),model.estimate(presets[0]));
  assert.notEqual(changed.stats.model.mae,model.stats.model.mae);
});