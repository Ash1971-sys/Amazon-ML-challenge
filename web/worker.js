'use strict';
importScripts('model.js');
let model;
onmessage=({data:{task,value}})=>{
  try{
    if(task==='demo'||task==='train'){
      const next=trainModel(task==='demo'?demoData():parseCSV(value,true),task==='demo');
      model=next;
      postMessage({task,result:model.stats});
    }else if(task==='estimate'){
      postMessage({task,result:model.estimate(value),text:value});
    }else if(task==='batch'){
      const rows=model.batch(parseCSV(value));
      postMessage({task,result:{count:rows.length,weak:rows.filter(r=>r.weak).length,preview:rows.slice(0,12),csv:predictionsCSV(rows)}});
    }
  }catch(e){postMessage({task,error:e.message})}
};