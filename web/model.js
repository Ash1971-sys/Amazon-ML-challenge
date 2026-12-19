/* PriceLab browser model. Also imported by the Node test suite. */
'use strict';
const presets = [
  'Summit dark roast coffee beans, 12 oz, pack of 2',
  'Willow jasmine green tea, 4 oz, pack of 3',
  'Orchard wildflower honey, 16 oz, pack of 1',
  'Dusk dark chocolate, 3.5 oz, pack of 6'
];
function random(seed) {
  return () => ((seed = (Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);
}
function demoData(){
  const rand=random(24), rows=[];
  const catalog=[
    ['coffee beans',13,12,['medium roast','dark roast','espresso','light roast']],
    ['green tea',8,4,['mint','jasmine','loose leaf','lemon']],
    ['honey',10,16,['raw','wildflower','clover','amber']],
    ['chocolate',4,3.5,['milk','dark','almond','sea salt']],
    ['oatmeal',6,16,['maple','plain','cinnamon','quick']],
    ['almonds',9,12,['raw','roasted','salted','smoked']],
    ['pasta',3,16,['rigatoni','penne','fusilli','spaghetti']],
    ['granola',7,12,['vanilla','maple','berry','cocoa']]
  ];
  for (const [name,base,oz,types] of catalog) {
    ['Summit','Willow','Orchard','Dusk'].forEach((brand,i)=>{
      for (const scale of [.5,1,1.5,2]) for (const pack of [1,2,3,4,6,8,12]) {
        const type=types[Math.floor(rand()*types.length)];
        const price=base*(.91+.06*i)*scale**.72*pack**.88*(.86+.28*rand());
        rows.push({text:brand+' '+type+' '+name+', '+(oz*scale)+' oz, pack of '+pack,price:+price.toFixed(2)});
      }
    });
  }
  return rows;
}
function features(text){
  const s=text.normalize('NFKC').toLowerCase()
    .replace(/\bvalue:\s*(\d+(?:\.\d+)?)\s*unit:\s*([a-z]+)/g,(_,v,u)=>String(Number(v))+' '+u)
    .replace(/\bfluid\s+ounces?\b/g,'fl oz')
    .replace(/\b(milligrams?|millilit(?:er|re)s?|centilit(?:er|re)s?)\b/g,u=>u.startsWith('millig')?'mg':u.startsWith('centi')?'cl':'ml')
    .replace(/(\d)\s*[×x]\s*(?=\d)/g,'$1 x ');
  const m=s.match(/\b(?:pack|set|case|box)\s+of\s+(\d+)\b|\b(\d+)\s*[- ]?(?:packs?|pk|ct|count|pieces|pcs)\b|\b(\d+)\s+x\s+\d/);
  const n=Number(m?.[1]||m?.[2]||m?.[3]||1);
  const unit=s.match(/\b(\d+(?:\.\d+)?)\s*[- ]?(mg|kg|g|grams?|kilograms?|ounces?|oz|pounds?|lbs?|ml|cl|liters?|litres?|l|fl\.?\s*oz)\b/);
  let oz=0,volume=false;
  if(unit){
    const u=unit[2]; volume=/^(ml|cl|l(?!b)|fl)/.test(u);
    const factor=volume?(u==='ml'?1/29.5735:u==='cl'?10/29.5735:u.startsWith('fl')?1:1000/29.5735):
      u==='mg'?1/28349.5:/^(kg|kilogram)/.test(u)?1000/28.3495:u[0]==='g'?1/28.3495:/^(lb|pound)/.test(u)?16:1;
    oz=Number(unit[1])*factor;
  }
  const terms=s.replace(/(\d)(?=[a-z])/g,'$1 ');
  const words=[...new Set((terms.match(/[\p{L}]{2,}/gu)||[]).filter(w=>!stops.has(w)))].slice(0,48);
  return {pack:n,oz,volume,words};
}
const stops=new Set('of in for and or on to with the from per pcs ct lb lbs pound pounds fl oz ounce ounces mg kg gram grams kilogram kilograms ml cl liter liters litre litres pack packs count pk box set case pieces item name brand description unit value product bullet point'.split(' '));
function check(f){
  if(!f.words.length) throw Error('Include a product name such as coffee beans.');
  if(!(f.pack>=1&&f.pack<=10000&&f.oz>=0&&f.oz<=1e6))throw Error('Check the pack count and product size.');
}
function shuffle(a,seed){
  const rand=random(seed);
  for(let i=a.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[a[i],a[j]]=[a[j],a[i]]}
  return a;
}
function median(a){return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2;}
function score(rows){
  const n=rows.length;
  return {
    mae:rows.reduce((s,[y,p])=>s+Math.abs(y-p),0)/n,
    smape:rows.reduce((s,[y,p])=>s+200*Math.abs(y-p)/(y+p),0)/n
  };
}
// Sparse linear regression of log price on token indicators and numeric features.
function fit(train){
  const vocab=new Map(), counts=new Map();
  for(const r of train)for(const w of r.f.words)if(counts.has(w)||counts.size<100000)counts.set(w,(counts.get(w)||0)+1);
  for(const [w,count] of counts)if(count>=2)vocab.set(w,5+vocab.size);
  const coeff=new Float64Array(5+vocab.size);
  coeff[0]=train.reduce((s,r)=>s+Math.log(r.price),0)/train.length;
  function encode(f){
    const ids=[];
    for(const w of f.words)if(vocab.has(w))ids.push(vocab.get(w));
    return {ids,a:Math.log(f.pack)/2,b:f.oz?Math.log(f.oz/8)/2:0,c:+!!f.oz,d:+f.volume};
  }
  function linear(x){
    let s=coeff[0]+coeff[1]*x.a+coeff[2]*x.b+coeff[3]*x.c+coeff[4]*x.d;
    for(const id of x.ids)s+=coeff[id];
    return s;
  }
  const batch=train.map(r=>({x:encode(r.f),y:Math.log(r.price)}));
  const epochs=train.length<2000?38:14;
  for(let e=0;e<epochs;e++){
    shuffle(batch,42+e);
    for(const {x,y} of batch){
      const lr=.22/(1+e*.21)/(1+x.ids.length+x.a*x.a+x.b*x.b+x.c+x.d);
      const step=lr*(y-linear(x));
      coeff[0]+=step;coeff[1]+=step*x.a;coeff[2]+=step*x.b;coeff[3]+=step*x.c;coeff[4]+=step*x.d;
      for(const id of x.ids)coeff[id]+=step-.002*lr*coeff[id];
    }
  }
  const prices=train.map(r=>r.price).sort((a,b)=>a-b);
  function price(f){
    return Math.min(prices.at(-1),Math.max(prices[0],Math.exp(linear(encode(f)))));
  }
  return {price,median:median(prices),known:f=>f.words.filter(w=>vocab.has(w)),terms:vocab.size};
}
// Shuffle whole normalized listing groups so repetitions cannot leak into validation.
function groupedSplit(data){
  const groups=new Map();
  for(const r of data){
    const key=r.text.normalize('NFKC').trim().toLowerCase().replace(/\s+/gu,' ');
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(r);
  }
  if(groups.size<2)throw Error('Include at least two distinct catalog descriptions for validation.');
  const shuffled=shuffle([...groups.values()],2025);
  const k=Math.ceil(shuffled.length/5);
  return {train:shuffled.slice(k).flat(),valid:shuffled.slice(0,k).flat(),groups:groups.size};
}
function auditCSV(records){
  // Numeric columns only. No catalog text or user-supplied identifiers enter the file.
  return 'record_number,actual,predicted,absolute_error,smape_pct\r\n'+records.map(
    r=>[r.record,r.actual,r.predicted.toFixed(4),r.error.toFixed(4),r.smape.toFixed(4)].join(',')
  ).join('\r\n')+'\r\n';
}
function trainModel(rows,demo=false){
  if(rows.length<30||rows.length>80000)throw Error('Use 30 to 80,000 training rows.');
  const data=rows.map(({text,price},i)=>{
    if(!text.trim()||!(price>=.01&&price<=1e9))throw Error('Check the listing and positive price in record '+(i+1)+'.');
    const f=features(text);
    try{check(f)}catch(err){throw Error('Record '+(i+1)+': '+err.message)}
    return {text,price,f,record:i+1};
  });
  const {train,valid,groups}=groupedSplit(data), m=fit(train);
  const test=valid.map(r=>[r.price,m.price(r.f)]);
  const errors=test.map(([actual,predicted],i)=>{
    const error=Math.abs(actual-predicted);
    return {record:valid[i].record,actual,predicted,error,smape:200*error/(actual+predicted)};
  }).sort((a,b)=>b.error-a.error||a.record-b.record);
  const worst=errors.slice(0,5).map(r=>({...r,text:data[r.record-1].text.slice(0,110)}));
  const stats={demo,count:data.length,holdout:valid.length,groups,worst,audit:auditCSV(errors),
    terms:m.terms,median:m.median,model:score(test),
    baseline:score(test.map(([y])=>[y,m.median])),example:train[0].text};
  function estimate(text){
    const f=features(text);check(f);
    const known=m.known(f), price=m.price(f);
    const steps=[...new Set([1,2,3,4,6,8,12,f.pack])].sort((a,b)=>a-b);
    const related=[];
    const terms=new Set(known);
    for(const r of train){
      let overlap=0;
      for(const w of r.f.words)if(terms.has(w))overlap++;
      if(!overlap)continue;
      const sim=overlap/(Math.sqrt(r.f.words.length*f.words.length)*(1+.32*Math.abs(Math.log(r.f.pack/f.pack))+.25*Math.abs(Math.log((1+r.f.oz)/(1+f.oz)))));
      if(related.length===3&&sim<=related[2].sim)continue;
      related.push({sim,text:r.text.slice(0,160),price:r.price});
      related.sort((a,b)=>b.sim-a.sim);related.length=Math.min(3,related.length);
    }
    return {f,known,price,related,curve:steps.map(n=>[n,m.price({...f,pack:n})])};
  }
  function batch(rows){
    return rows.map(({id,text},i)=>{
      const f=features(text);
      try{check(f)}catch(e){throw Error('Record '+(i+1)+': '+e.message)}
      return {id,price:m.price(f).toFixed(2),weak:!m.known(f).length};
    });
  }
  return {stats,estimate,batch};
}
function parseCSV(raw,training=false){
  const s=raw.replace(/^\uFEFF/,'');
  let fields=[],field='',quoted=false,closed=false,keys,ids=new Set(),out=[];
  for(let i=0;i<=s.length;i++){
    const c=i===s.length?'\n':s[i];
    if(quoted){
      if(c==='"'){if(s[i+1]==='"'){field+='"';i++}else{quoted=false;closed=true}}
      else field+=c;
      continue;
    }
    if(c==='"'&&!field&&!closed){quoted=true;continue}
    if(c===','||c==='\n'||c==='\r'){
      fields.push(field.trim());field='';closed=false;
      if(c===',')continue;
      if(c==='\r'&&s[i+1]==='\n')i++;
      const row=fields;fields=[];
      if(row.length===1&&!row[0])continue;
      if(!keys){
        keys=row.map(x=>x.toLowerCase());
        if(!keys.includes('catalog_content')||!keys.includes(training?'price':'sample_id')||new Set(keys).size!==keys.length)
          throw Error('Expected unique CSV headers including catalog_content and '+(training?'price.':'sample_id.'));
        continue;
      }
      const ix=out.length+1;
      if(row.length!==keys.length)throw Error('Column count mismatch in record '+ix+'. Quote text containing commas.');
      const text=row[keys.indexOf('catalog_content')], id=row[keys.indexOf('sample_id')];
      if(!text||text.length>12000)throw Error('Record '+ix+' needs 1–12,000 characters of catalog text.');
      if(!training){
        if(!/^[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}$/.test(id)||ids.has(id))throw Error('Invalid or duplicate sample_id in record '+ix+'. Use letters, numbers, underscores, dots or hyphens.');
        ids.add(id);
      }
      const rawPrice=row[keys.indexOf('price')];
      out.push({id,text,price:training&&/^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(rawPrice)?Number(rawPrice):NaN});
      if(out.length>80000)throw Error('Maximum 80,000 records per file.');
    }else if(c==='"'||closed)throw Error('Check quotation marks in CSV record '+(out.length+1)+'.');
    else field+=c;
  }
  if(quoted||!out.length)throw Error('Check the CSV for unclosed quotes or missing records.');
  return out;
}
function predictionsCSV(rows){
  return 'sample_id,price\r\n'+rows.map(r=>r.id+','+r.price).join('\r\n')+'\r\n';
}
if(typeof module!=='undefined')module.exports={groupedSplit,features,trainModel,parseCSV,demoData,presets,predictionsCSV};
