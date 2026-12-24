const $=id=>document.getElementById(id);
const audio=$('audio'), wave=$('wave'), examples=[...document.querySelectorAll('[data-index]')];
const colors=['var(--happy)','var(--sad)','var(--angry)'];
let waveform, url, recorder, timer, busy=false;
const percent=v=>(v*100).toFixed(1)+'%';
const showError=message=>{$('error').textContent=message; $('error').hidden=!message};
function render(p){
  const top=p.indexOf(Math.max(...p));
  $('match').textContent=model.labels[top];
  $('caption').textContent=p[top]<.55?'Weak match':'Closest match';
  const hero=document.querySelector('.hero');
  hero.style.setProperty('--color',colors[top]);
  hero.style.setProperty('--tint',['#fff6df','#ecf2ff','#fff0e9'][top]);
  const path=make(180,i=>{
    const t=i*2*Math.PI/180, r=49+4*Math.cos(t*12);
    return (i?'L':'M')+(60+r*Math.cos(t))+','+(60+r*Math.sin(t));
  }).join('')+'Z';
  $('outline').setAttribute('d',path);
  $('expression').setAttribute('d',[
    'M35 54q7-13 14 0M71 54q7-13 14 0M41 69q19 26 38 0',
    'M35 47l13-6M85 47l-13-6M44 53v6M76 53v6M43 81q17-22 34 0',
    'M33 42l18 9M87 42l-18 9M46 55v4M74 55v4M44 80q16-19 32 0'
  ][top]);
  $('scores').innerHTML=p.map((v,i)=>'<div class="row">'+model.labels[i]+'<span>'+percent(v)+'</span><div class="bar"><div style="background:'+colors[i]+';width:'+v*100+'%"></div></div></div>').join('');
}
function draw(){
  if(!waveform)return;
  const w=wave.width=Math.round(wave.clientWidth*2), h=wave.height=134;
  const ctx=wave.getContext('2d'), n=Math.max(1,Math.floor(w/8));
  const progress=audio.duration?audio.currentTime/audio.duration:0;
  ctx.lineWidth=5; ctx.lineCap='round';
  for(let i=0;i<n;i++){
    let peak=0;
    for(let j=Math.floor(i*waveform.length/n);j<(i+1)*waveform.length/n;j++) peak=Math.max(peak,Math.abs(waveform[j]));
    const a=2+58*Math.sqrt(peak);
    ctx.strokeStyle=i/n<progress?'#85b6a6':'#007366';
    ctx.beginPath(); ctx.moveTo(i*8+4,h/2-a); ctx.lineTo(i*8+4,h/2+a);ctx.stroke();
  }
}
// Peak-normalize the playback copy so quiet examples are easier to hear.
function playable(x){
  const data=new ArrayBuffer(44+2*x.length), d=new DataView(data);
  const put=(offset,str)=>[...str].forEach((c,i)=>d.setUint8(offset+i,c.charCodeAt(0)));
  const int=(offset,value)=>d.setUint32(offset,value,true), small=(offset,value)=>d.setUint16(offset,value,true);
  put(0,'RIFF');int(4,36+x.length*2);put(8,'WAVEfmt ');int(16,16);small(20,1);small(22,1);
  int(24,16000);int(28,32000);small(32,2);small(34,16);put(36,'data');int(40,2*x.length);
  let peak=0;
  for(const v of x)peak=Math.max(peak,Math.abs(v));
  waveform=x.map(v=>v/peak);
  waveform.forEach((v,i)=>d.setInt16(44+2*i,Math.round(v*28000),true));
  return new Blob([data],{type:'audio/wav'});
}
function lock(state){
  busy=state;
  for(const btn of [...examples,$('upload'),$('record')]) btn.disabled=state;
  $('toggle').disabled=state||!url;
}
async function decode(buffer){
  const ctx=new OfflineAudioContext(1,1,16000);
  let decoded;
  try{decoded=await ctx.decodeAudioData(buffer)}
  catch{throw Error('Cannot decode this file. Try a PCM WAV recording.')}
  const x=new Float32Array(decoded.length);
  for(let c=0;c<decoded.numberOfChannels;c++){
    const channel=decoded.getChannelData(c);
    for(let i=0;i<x.length;i++) x[i]+=channel[i]/decoded.numberOfChannels;
  }
  return x;
}
async function analyze(blob,label,index=-1){
  lock(true);showError('');audio.pause();
  try{
    if(blob.size>12*1024*1024)throw Error('Choose an audio file smaller than 12 MB.');
    const x=await decode(await blob.arrayBuffer());
    const p=classify(features(x));
    if(url)URL.revokeObjectURL(url);
    url=URL.createObjectURL(playable(x)); audio.src=url;
    $('name').textContent=label;
    $('duration').textContent=(x.length/16000).toFixed(1)+' s';
    examples.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    draw();render(p);
  }catch(e){showError(e.message+(url?' Previous result still shown.':''))}
  finally{lock(false)}
}
function demo(i){
  const bytes=Uint8Array.from(atob(samples[i]),c=>c.charCodeAt(0));
  return analyze(new Blob([bytes]),model.labels[i]+' example · Actor 19',i);
}
examples.forEach((btn,i)=>btn.onclick=()=>demo(i));
$('upload').onclick=()=>$('file').click();
$('file').onchange=event=>{
  const file=event.target.files[0];
  if(file)analyze(file,file.name);
  event.target.value='';
};
$('toggle').onclick=()=>audio.paused?audio.play().catch(()=>showError('Playback failed. Please reload the app.')):audio.pause();
function playback(){
  const text=audio.paused?'Play audio':'Pause audio';
  $('playIcon').setAttribute('href',audio.paused?'#play':'#pause');
  $('toggle').setAttribute('aria-label',text);$('toggle').title=text;draw();
}
audio.onplay=audio.onpause=playback;audio.ontimeupdate=draw;
window.addEventListener('resize',draw);
function resetMic(){
  clearInterval(timer);recorder=null;
  $('record').classList.remove('live');
  $('record').querySelector('span').textContent='Record voice';
  lock(false);
}
$('record').onclick=async()=>{
  if(recorder?.state==='recording'){recorder.stop();$('record').disabled=true;return}
  if(busy)return;
  lock(true);audio.pause();showError('');
  let stream;
  try{
    stream=await navigator.mediaDevices.getUserMedia({audio:true});
    recorder=new MediaRecorder(stream);
    const chunks=[];
    recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
    recorder.onstop=()=>{
      stream.getTracks().forEach(t=>t.stop());
      const blob=new Blob(chunks,{type:recorder.mimeType});
      resetMic();analyze(blob,'Microphone recording');
    };
    recorder.onerror=()=>{stream.getTracks().forEach(t=>t.stop());showError('Recording interrupted. Try a WAV file.')};
    recorder.start();
    $('record').disabled=false;
    $('record').classList.add('live');
    const start=performance.now();
    const tick=()=>{
      const elapsed=(performance.now()-start)/1000;
      $('record').querySelector('span').textContent='Stop · '+elapsed.toFixed(1)+' s';
      if(elapsed>=11.6 && recorder.state==='recording') recorder.stop();
    };
    tick();timer=setInterval(tick,100);
  }catch{
    stream?.getTracks().forEach(t=>t.stop());resetMic();
    showError('Microphone unavailable. Allow microphone access in Edge or Chrome, or choose Open audio.');
  }
};
$('details').onclick=()=>$('about').showModal();
const correct=metrics.confusion.reduce((s,row,i)=>s+row[i],0);
const accuracy=(metrics.accuracy*100).toFixed(2)+'%';
$('stat').textContent=accuracy+' test accuracy · '+metrics.count+' acted clips';
$('numbers').textContent='Training used actors 01–14 and validation used actors 15–18. The model matched '+correct+' of '+metrics.count+' clips from actors 19–24 ('+accuracy+' accuracy, '+metrics.macro_f1.toFixed(3)+' macro F1).';
$('matrix').innerHTML=metrics.confusion.map((row,i)=>'<tr><th>'+model.labels[i]+'</th>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
demo(0);
