'use strict';
const $=id=>document.getElementById(id);
const write=(id,s)=>$(id).textContent=s;
const fmt=n=>n.toLocaleString('en-US');
const pages={
  estimate:['Product price estimator','Explore how a listing’s wording, size and quantity affect its estimated price.'],
  batch:['Batch pricing','Generate prices for a catalog and export the predictions as a CSV.'],
  model:['Model report','Compare the model with a median baseline or train it on your own listings.']
};
let stats, predictions='', latest='', current='estimate', busy=false;
const num=n=>n.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
const money=n=>(stats.demo?'$':'')+num(n);
function route(){
  current=Object.hasOwn(pages,location.hash.slice(1))?location.hash.slice(1):'estimate';
  write('title',pages[current][0]);write('sub',pages[current][1]);
  document.querySelectorAll('.page').forEach(el=>el.hidden=el.id!==current);
  document.querySelectorAll('nav a').forEach(a=>{
    if(a.hash==='#'+current)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
  });
  $('error').hidden=true;window.scrollTo(0,0);
}
addEventListener('hashchange',route);route();
function art(i){
  const shapes=[
    '<path fill="#622a1c" d="M25 8h40l4 57H21z"/><path fill="#b45531" d="M25 8h36l4 57H21z"/><path fill="#eb9060" d="M25 8h36v6H25z"/><path stroke="#753520" d="M25 12h35M23 60h40"/><rect x="28" y="21" width="30" height="31" rx="2" fill="#ffe0a1"/><path fill="#803c29" d="m30 39 10-11 5 7 4-5 7 9z"/><circle cx="51" cy="27" r="3" fill="#ed7048"/><path stroke="#87462b" stroke-width="2" d="M34 44h18m-14 4h10"/>',
    '<path fill="#1b5548" d="m22 18 11-7h34v48l-11 7H22z"/><path fill="#78a583" d="M22 18h34v48H22z"/><path fill="#b9d6a6" d="m22 18 11-7h34l-11 7z"/><path stroke="#23564e" stroke-width="2" d="M28 24h22m-19 34h16"/><circle fill="#ffefbc" cx="39" cy="41" r="13"/><path fill="#357359" d="M39 50q-16-13-9-14 8 0 9 14-1-19 10-18 0 10-10 18"/>',
    '<rect x="27" y="11" width="36" height="12" rx="3" fill="#653521"/><path fill="#b86806" d="M28 21h34q0 4 5 9v29q-2 7-9 7H32q-7 0-9-7V30q5-5 5-9"/><rect x="25" y="28" width="39" height="35" rx="7" fill="#ef9e14"/><path stroke="#ffcf5a" stroke-width="3" d="M29 31v27M30 15h29"/><path fill="#fff1c1" d="M23 35h44v20H23z"/><path fill="#ee9e20" d="m45 36 8 5v9l-8 4-8-4v-9z"/><path stroke="#704425" stroke-width="2" d="M41 43h8m-8 4h8"/>',
    '<g transform="rotate(12 45 36)"><rect x="27" y="6" width="35" height="60" rx="2" fill="#48283b"/><path fill="#f3ba76" d="M29 8h31v11H29z"/><path fill="#714060" d="M27 14h35v49H27z"/><path fill="#eac1d9" d="M27 20h35v30H27z"/><path fill="#58263a" d="m44 23 11 11-11 11-11-11z"/><path stroke="#f4c476" stroke-width="2" d="M38 34h12M35 55h19"/></g>'
  ];
  return '<svg viewBox="0 0 90 74" aria-hidden="true"><ellipse cx="45" cy="65" rx="26" ry="4" fill="#201e36" opacity=".11"/>'+shapes[i]+'</svg>';
}
['Coffee','Tea','Honey','Chocolate'].forEach((name,i)=>{
  const button=document.createElement('button');button.className='pick';button.innerHTML=art(i)+name;
  button.onclick=()=>choose(presets[i]);$('picks').append(button);
});
function showError(message){
  $('error').hidden=false;write('error',message);
  $('error').scrollIntoView({block:'nearest'});
}
function lock(value){
  busy=value;
  document.querySelectorAll('button,input,textarea').forEach(el=>el.disabled=value);
}
const worker=new Worker('worker.js');
worker.onerror=()=>{lock(false);$('busy').hidden=true;showError('The model could not load. Refresh the page or open the app from an HTTP server.')};
function run(task,value){
  if(busy)return;
  $('error').hidden=true;lock(true);
  $('busy').hidden=task==='estimate'||task==='demo';
  write('busy',task==='batch'?'Pricing your catalog…':'Training on this device…');
  worker.postMessage({task,value});
}
function sync(){
  const t=$('listing').value.trim(),f=features(t);
  write('parsed',fmt(f.pack)+(f.pack===1?' item':' items')+' per pack · '+(f.oz?(f.oz<.01?'<0.01':Number(f.oz.toFixed(2)))+(f.volume?' fl oz':' oz')+' each':'Size unspecified'));
  write('chars',fmt(t.length)+' characters');
  [...$('picks').children].forEach((b,i)=>b.setAttribute('aria-pressed',t===presets[i]?'true':'false'));
  if(t!==latest){
    latest='';
    write('price','—');write('unit','Estimate to refresh this comparison.');
    $('bars').replaceChildren();$('matches').replaceChildren();write('notice','');write('chartlabel','Total price');
  }
}
function choose(t){
  $('listing').value=t;sync();run('estimate',t);
}
$('single').onsubmit=e=>{e.preventDefault();choose($('listing').value.trim())};
$('listing').oninput=()=>{sync();$('error').hidden=true};
$('reset').onclick=()=>choose(stats.demo?presets[0]:stats.example);
function withPack(t,n){
  const clean=t.replace(/\b(?:pack|set|case|box)\s+of\s+\d+\b|\b\d+\s*[- ]?(?:packs?|pk|ct|count|pieces|pcs)\b|\b\d+\s*[×x]\s*(?=\d)/i,'').trim().replace(/[\s,]+$/,'');
  return 'Pack of '+n+' · '+clean.replace(/^[·, ]+/,'');
}
function renderEstimate(r,t){
  latest=t;sync();
  const weak=!r.known.length;
  write('price',money(r.price));
  write('unit',money(r.price/r.f.pack)+' per item  ·  '+r.known.length+' of '+r.f.words.length+' terms recognized');
  const note=weak?'No matching product terms. The estimate only reflects size and count.':
    (stats.demo&&!r.known.some(w=>['coffee','tea','honey','chocolate','oatmeal','almonds','pasta','granola'].includes(w)))?
    'Outside the demo catalog. Train on your own products for a more useful estimate.':
    'Select a bar to change pack size. '+(stats.demo?'Illustrative prices from synthetic data.':'Estimates use your training currency.');
  write('notice',note);
  const top=Math.max(...r.curve.map(x=>x[1]));
  $('bars').replaceChildren();
  for(const [n,price] of r.curve){
    const b=document.createElement('button'),bar=document.createElement('i');
    b.className='bar';b.setAttribute('aria-pressed',String(n===r.f.pack));
    b.title=n+(n===1?' item · ':' items · ')+money(price);b.setAttribute('aria-label',b.title);
    bar.style.height=(price/top*88)+'px';
    b.append(bar,document.createTextNode(n+'×'));
    b.onmouseenter=b.onfocus=()=>write('chartlabel',b.title);
    b.onmouseleave=b.onblur=()=>write('chartlabel','Total price');
    b.onclick=()=>choose(withPack(t,n));
    $('bars').append(b);
  }
  write('chartlabel','Total price');
  $('matches').replaceChildren();
  if(!r.related.length)write('matches','No matching listings in the training data.');
  for(const row of r.related){
    const div=document.createElement('div'),name=document.createElement('span'),value=document.createElement('b');
    div.className='item';name.textContent=row.text;value.textContent=money(row.price);
    div.append(name,value);$('matches').append(div);
  }
}
function row(id,values){
  const tr=document.createElement('tr');
  for(const value of values){const td=document.createElement('td');td.textContent=value;tr.append(td)}
  $(id).append(tr);
}
function report(s){
  stats=s;
  $('preview').hidden=true;predictions='';$('examples').hidden=!s.demo;
  write('currency',s.demo?'USD':'Your currency');
  write('status',(s.demo?'Synthetic demo':'Custom model')+' · '+fmt(s.count)+' rows');
  write('foot',s.demo?'Synthetic demo data · Illustrative estimates':'Custom data · Local to this tab');
  write('split',fmt(s.count-s.holdout)+' training rows · '+fmt(s.holdout)+' validation rows · '+fmt(s.terms)+' learned terms');
  $('metrics').replaceChildren();
  for(const [name,m] of [['Log-linear model',s.model],['Median baseline',s.baseline]])row('metrics',[name,money(m.mae),num(m.smape)+'%']);
  $('auditPanel').hidden=false;
  write('auditInfo','Showing '+s.worst.length+' of '+fmt(s.holdout)+' held-out listings, ranked by absolute error. The CSV includes every validation record and its original row number, starting at 1 after the header.');
  write('groupInfo',fmt(s.groups)+' distinct descriptions · '+fmt(s.count-s.groups)+' repeated rows. Each description appears on only one side of the split.');
  $('auditRows').replaceChildren();
  const largest=s.worst[0].error;
  for(const e of s.worst){
    row('auditRows',[e.text,money(e.actual),money(e.predicted),money(e.error)]);
    const cell=$('auditRows').lastElementChild.lastElementChild;
    cell.style.setProperty('--fill',(largest?100*e.error/largest:0)+'%');
  }
  write('trainstatus',s.demo?'Synthetic demo active.':'Training complete. Use Estimator or Batch pricing to make predictions.');
  choose(s.demo?presets[0]:s.example);
}
worker.onmessage=({data:{task,result,error,text}})=>{
  $('busy').hidden=true;lock(false);
  if(error){showError(error);return}
  if(task==='estimate')renderEstimate(result,text);
  else if(task==='batch'){
    $('preview').hidden=false;predictions=result.csv;
    write('count',fmt(result.count)+' predictions');
    write('warnings','Showing the first '+result.preview.length+' rows. '+fmt(result.weak)+' listings had no matching product terms.'+(stats.demo?' Demo estimates only.':''));
    $('rows').replaceChildren();
    for(const r of result.preview)row('rows',[r.id,r.weak?'No matching terms':'Matched',money(+r.price)]);
  }else report(result);
};
function download(name,data){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([data],{type:'text/csv;charset=utf-8'}));
  a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
const template='sample_id,catalog_content\r\n'+presets.map((t,i)=>(i+1)+',"'+t+'"').join('\r\n');
$('template').onclick=()=>download('catalog.csv',template);
$('exampleBatch').onclick=()=>run('batch',template);
$('auditExport').onclick=()=>download('validation-errors.csv',stats.audit);
$('export').onclick=()=>download('predictions.csv',predictions);
$('demo').onclick=()=>run('demo');
$('trainTemplate').onclick=()=>download('synthetic-training.csv','catalog_content,price\r\n'+demoData().map(r=>'"'+r.text+'",'+r.price).join('\r\n'));
for(const [id,task] of [['batchfile','batch'],['trainfile','train']]){
  $(id).onchange=async e=>{
    const file=e.target.files[0];e.target.value='';
    if(!file)return;
    if(task==='batch'){$('preview').hidden=true;predictions=''}
    else write('trainstatus','The current model stays active until training succeeds.');
    if(file.size>64*1024*1024)return showError('Choose a CSV up to 64 MiB.');
    lock(true);
    try{const raw=await file.text();lock(false);run(task,raw)}
    catch{lock(false);showError('Could not read this file. Check it is a UTF-8 CSV.')}
  };
}
run('demo');
