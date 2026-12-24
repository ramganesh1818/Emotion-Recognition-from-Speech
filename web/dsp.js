// Offline implementation of speech.py. All waveforms here are mono 16 kHz.
const make = (n, f) => Array.from({length:n}, (_,i)=>f(i));
const zeros = n => new Float64Array(n);
const sum = a => a.reduce((s,x)=>s+x,0);
const dot = (a,b) => {let s=0; for(let i=0;i<a.length;i++) s+=a[i]*b[i]; return s};
const win = make(512,i=>.5-.5*Math.cos(2*Math.PI*i/511));
const scale = make(42,i=>700*(Math.exp(Math.log1p(60/700)+(Math.log1p(7400/700)-Math.log1p(60/700))*i/41)-1));
const bins = make(257,i=>16000*i/512);
const filters = make(40,i=>{
  const [a,b,c]=scale.slice(i,i+3);
  return bins.map(f=>Math.max(0,Math.min((f-a)/(b-a),(c-f)/(c-b))));
});
const basis = make(20,k=>make(40,j=>Math.cos(Math.PI/40*k*(j+.5))*Math.sqrt((k?2:1)/40)));
const cos = make(256,i=>Math.cos(2*Math.PI*i/512));
const sin = make(256,i=>Math.sin(2*Math.PI*i/512));

function fft(re,im,inverse=false){
  for(let i=1,j=0;i<512;i++){
    let bit=256;
    for(;j&bit;bit>>=1) j^=bit;
    j^=bit;
    if(i<j){
      [re[i],re[j]]=[re[j],re[i]];
      [im[i],im[j]]=[im[j],im[i]];
    }
  }
  for(let n=2;n<=512;n*=2){
    for(let i=0;i<512;i+=n) for(let k=0;k<n/2;k++){
      let p=i+k, q=p+n/2, t=k*512/n, c=cos[t], s=inverse?sin[t]:-sin[t];
      let a=c*re[q]-s*im[q], b=s*re[q]+c*im[q];
      re[q]=re[p]-a; im[q]=im[p]-b; re[p]+=a; im[p]+=b;
    }
  }
  if(inverse) for(let i=0;i<512;i++) re[i]/=512;
}

function features(samples){
  if(samples.length<9600 || samples.length>192000) throw Error('Choose a clip between 0.6 and 12 seconds long.');
  const mean=sum(samples)/samples.length, x=Float64Array.from(samples,v=>v-mean);
  let peak=0;
  for(const v of x) peak=Math.max(peak,Math.abs(v));
  if(!Number.isFinite(peak)||peak<.0005) throw Error('Audio is too quiet. Move closer to the microphone and try again.');
  for(let i=0;i<x.length;i++) x[i]/=peak;
  const rms=make(1+Math.floor((x.length-512)/160),i=>{
    let s=0;
    for(let j=i*160;j<i*160+512;j++) s+=x[j]*x[j];
    return Math.sqrt(s/512);
  });
  const threshold=Math.max(...rms)*.04;
  const active=rms.map((v,i)=>v>threshold?i:-1).filter(i=>i>=0);
  if(active.length<25) throw Error('Too little speech. Try a full sentence.');
  const frames=[];
  for(let i=Math.max(0,active[0]-6);i<Math.min(rms.length,active.at(-1)+7);i++){
    const re=zeros(512), im=zeros(512);
    let changes=0;
    for(let j=0;j<512;j++){
      const k=i*160+j;
      if(j && (x[k]>=0)!==(x[k-1]>=0)) changes++;
      re[j]=win[j]*x[k];
    }
    fft(re,im);
    const power=make(257,k=>re[k]*re[k]+im[k]*im[k]);
    const logmel=filters.map(f=>Math.log(dot(f,power)+1e-8));
    const frame=basis.map(row=>dot(row,logmel));
    const centroid=dot(power,bins)/(sum(power)+1e-8);
    im.fill(0);
    for(let j=0;j<512;j++) re[j]=power[Math.min(j,512-j)];
    fft(re,im,true);
    let lag=29, best=-Infinity;
    for(let j=29;j<=220;j++) if(re[j]>re[j-1] && re[j]>=re[j+1] && re[j]>best){
      lag=j; best=re[j];
    }
    const strength=Math.max(0,re[lag]/(re[0]+1e-8));
    frame.push(Math.log(rms[i]+.0001),changes/511,centroid,strength,strength>.28?Math.log(16000/lag/180):0);
    frames.push(frame);
  }
  return make(25,c=>make(128,i=>{
    const pos=i*(frames.length-1)/127, a=Math.floor(pos), t=pos-a;
    return (1-t)*frames[a][c]+t*frames[Math.min(a+1,frames.length-1)][c];
  }));
}

// A fused temporal convolution, ReLU and 2:1 max pool.
function block(x,layer){
  const n=x[0].length;
  return layer.w.map((filters,o)=>{
    const y=zeros(n).fill(layer.b[o]);
    for(let c=0;c<x.length;c++){
      let r=x[c], w=filters[c];
      for(let j=0;j<5;j++){
        const start=Math.max(0,2-j), stop=Math.min(n,n+2-j);
        for(let i=start;i<stop;i++) y[i]+=r[i+j-2]*w[j];
      }
    }
    return make(n/2,i=>Math.max(0,y[2*i],y[2*i+1]));
  });
}
function classify(raw){
  const normalized=raw.map((row,i)=>row.map(v=>Math.max(-5,Math.min(5,(v-model.mean[i])/model.std[i]))));
  const votes=model.models.map(layers=>{
    let h=normalized;
    for(const layer of layers.slice(0,-1)) h=block(h,layer);
    const averages=h.map(r=>sum(r)/r.length);
    const pooled=averages.concat(h.map((r,i)=>Math.sqrt(sum(r.map(v=>(v-averages[i])**2))/r.length)));
    const head=layers.at(-1), z=head.w.map((w,i)=>dot(w,pooled)+head.b[i]);
    const exp=z.map(v=>Math.exp(v-Math.max(...z)));
    return exp.map(v=>v/sum(exp));
  });
  return make(3,c=>sum(votes.map(v=>v[c]))/votes.length);
}
