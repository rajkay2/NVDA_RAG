const $=id=>document.getElementById(id), data=JSON.parse($("snapshot").textContent);
const pct=x=>(x>0?"+":"")+(x*100).toFixed(1)+"%", num=x=>(100*x).toFixed(1);
const configs=Object.fromEntries(["Q1","Q2"].map(q=>[q,{...data.assumptions[q].base,n:252,tag:"base"}]));
let quarter="Q1";
function track(start,width,style="",zero=false){
  return '<div class="track '+(zero?'zero':'')+'"><div class="fill '+style+'" style="left:'+start+'%;width:'+width+'%"></div></div>';
}
function bar(t,shape,val){return '<div class="barrow"><b>'+t+'</b>'+shape+'<span class="num">'+val+'</span></div>'}
function draw(){
  const c=configs[quarter], slopes=data.slopes[c.n];
  document.querySelectorAll("[data-q]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.q===quarter));
  document.querySelectorAll("[data-preset]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.preset===c.tag));
  for(const q of ["Q1","Q2"]) $(q).hidden=q!==quarter;
  $("period").textContent=quarter==="Q1"?"Jan – Mar 2027":"Apr – Jun 2027";
  $("saved").textContent=quarter+" · Saved scenarios";
  $("assumed").textContent=Object.entries(data.assumptions[quarter]).map(([name,v])=>name[0].toUpperCase()+name.slice(1)+" · QQQ "+pct(v.QQQ)+" / NVDA "+pct(v.NVDA)).join("     |     ");
  $("length").value=c.n;
  for(const id of ["qqq","nvda"]){
    $(id).value=c[id.toUpperCase()]*100;
    $(id+"Out").textContent=pct(c[id.toUpperCase()]);
  }
  $("case").textContent=quarter+" · "+c.tag+" · "+c.n+" days";
  const values=data.tickers.map(t=>slopes[t].qqq_beta*c.QQQ+slopes[t].nvda_beta*c.NVDA);
  const scale=Math.max(.1,Math.ceil(Math.max(...values.map(Math.abs))*10)/10);
  $("response").innerHTML=values.map((x,i)=>{
    const w=Math.abs(x)/scale*50;
    return bar(data.tickers[i],track(x<0?50-w:50,w,x<0?"negative":"",true),pct(x));
  }).join("");
}
document.querySelectorAll("[data-q]").forEach(b=>b.onclick=()=>{quarter=b.dataset.q;draw()});
document.querySelectorAll("[data-preset]").forEach(b=>b.onclick=()=>{
  const tag=b.dataset.preset;Object.assign(configs[quarter],data.assumptions[quarter][tag],{tag});draw();
});
for(const id of ["qqq","nvda"]) $(id).oninput=()=>{
  const c=configs[quarter];c[id.toUpperCase()]=Number($(id).value)/100;c.tag="custom";draw();
};
$("length").onchange=()=>{configs[quarter].n=Number($("length").value);draw()};
$("reset").onclick=()=>{configs[quarter]={...data.assumptions[quarter].base,n:252,tag:"base"};draw()};
draw();

const metrics=data.metrics;
const upper=Math.max(...data.tickers.map(t=>metrics[t].volatility))*1.05;
$("vol").innerHTML=data.tickers.map(t=>bar(t,track(0,metrics[t].volatility/upper*100),num(metrics[t].volatility)+"%")).join("");
const errorLimit=Math.max(...data.tickers.flatMap(t=>[metrics[t].mae,metrics[t].flat]))*1.05;
$("errors").innerHTML=data.tickers.map(t=>{
  const m=metrics[t];
  return bar(t,'<div class="dual">'+track(0,m.mae/errorLimit*100)+track(0,m.flat/errorLimit*100,"flat")+'</div>',num(m.mae)+" / "+num(m.flat));
}).join("");

const hist=data.history, colors=["#0b7967","#b35722","#5054a3"];
data.tickers.forEach(t=>$("ticker").add(new Option(t,t)));
function lineChart(reset=false){
  const svg=$("chart"), width=svg.clientWidth||700, height=svg.clientHeight||272;
  const start=hist.index.indexOf($("range").value), dates=hist.index.slice(start);
  const symbols=[$("ticker").value,"NVDA","QQQ"];
  const series=symbols.map(t=>{
    const i=hist.columns.indexOf(t);
    return hist.data.slice(start).map(row=>100*row[i]/hist.data[start][i]);
  });
  const cursor=$("cursor");cursor.max=dates.length-1;if(reset)cursor.value=cursor.max;
  const j=Number(cursor.value);
  const low=Math.floor(Math.min(...series.flat())/5)*5, high=Math.ceil(Math.max(...series.flat())/5)*5;
  const x=i=>34+i*(width-55)/(dates.length-1), y=v=>32+(high-v)*(height-62)/(high-low);
  const step=Math.max(5,Math.ceil((high-low)/25)*5);
  const label=(a,b,s,anchor="middle")=>'<text x="'+a+'" y="'+b+'" font-size="11" fill="#425e6b" text-anchor="'+anchor+'">'+s+'</text>';
  const line=(a,b,c,d,color,dash="")=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
  let html="";
  for(let v=100-Math.floor((100-low)/step)*step;v<=high;v+=step){
    html+=line(32,y(v),width-16,y(v),v===100?"#859ca6":"#dce6ea")+label(25,y(v)+4,v,"end");
  }
  for(const [date,title] of [["2026-12-04","Notice"],["2026-12-09","10-Q"]]){
    const a=x(dates.indexOf(date));
    html+=line(a,27,a,height-28,"#7f98a0","4 4")+label(a,15,title,date.endsWith("04")&&a>85?"end":"start");
  }
  html+=line(x(j),25,x(j),height-28,"#9cb0ba");
  series.forEach((arr,i)=>{
    html+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.4" points="'+arr.map((v,k)=>x(k)+","+y(v)).join(" ")+'"/>';
    html+='<circle cx="'+x(j)+'" cy="'+y(arr[j])+'" r="4" fill="'+colors[i]+'"/>';
  });
  html+=label(34,height-6,dates[0].slice(5),"start")+label(width-20,height-6,dates.at(-1).slice(5),"end");
  svg.innerHTML=html;
  $("day").textContent=dates[j];
  $("legend").innerHTML=symbols.map((t,i)=>'<b style="color:'+colors[i]+'">'+t+" "+series[i][j].toFixed(2)+'</b>').join("");
}
$("range").onchange=()=>lineChart(true);$("ticker").onchange=()=>lineChart();
$("cursor").oninput=()=>lineChart();window.addEventListener("resize",()=>lineChart());
$("chart").onpointermove=e=>{
  const box=$("chart").getBoundingClientRect();
  $("cursor").value=Math.round((e.clientX-box.left-34)/(box.width-55)*Number($("cursor").max));lineChart();
};
lineChart(true);

const live=document.body.dataset.mode;
$("how").textContent=live==="openai"?"Live OpenAI Q&A. Submitting a question sends it and selected public passages to OpenAI. API charges apply.":live==="local"?"Search the local Chroma collection. Results are extracts from the six PDFs.":"Offline search across six selected excerpts. Start the local app for full-document Q&A.";
if(live==="openai") $("submit").textContent="Ask OpenAI";
function offline(question,ticker,asOf){
  const stop=new Set("what how who which was were the did this with from that its why are does for and have has filing about".split(" "));
  const tokens=[...new Set(question.toLowerCase().match(/[a-z0-9]{3,}/g)||[])].filter(t=>!stop.has(t));
  const hits=data.docs.filter(d=>d.date<=asOf&&(!ticker||d.label.startsWith(ticker+"_"))).map(d=>{
    const text=(d.label+" "+d.excerpt).toLowerCase();
    return {...d,score:tokens.filter(t=>text.includes(t)).length};
  }).filter(d=>d.score).sort((a,b)=>b.score-a.score).slice(0,3);
  return {items:hits,gap:hits.length?"":"No matching excerpt. Try a company name or a more specific term."};
}
function renderAnswer(answer){
  const dest=$("answers");dest.replaceChildren();
  for(const item of answer.items){
    const p=document.createElement("p");
    if(item.statement){const b=document.createElement("b");b.textContent=item.statement;p.append(b,document.createElement("br"))}
    const a=document.createElement("a");a.textContent=item.label+" · "+item.date;a.href=item.url;a.target="_blank";a.rel="noopener noreferrer";
    p.append(document.createTextNode(item.excerpt),document.createElement("br"),a);dest.append(p);
  }
  if(answer.gap)dest.append(document.createTextNode(answer.gap));
}
$("ask").onsubmit=async e=>{
  e.preventDefault();const q=$("question").value.trim(),ticker=$("issuer").value,day=$("asof").value;
  if(!q)return;
  $("submit").disabled=true;$("answers").textContent="Searching…";
  try{
    if(!live){renderAnswer(offline(q,ticker,day));return}
    const reply=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json","X-Research":"dashboard"},body:JSON.stringify({question:q,ticker,day})});
    if(!reply.ok)throw Error();
    renderAnswer(await reply.json());
  }catch{$("answers").textContent="Unable to retrieve evidence. Check the local server and the research date."}
  finally{$("submit").disabled=false}
};
