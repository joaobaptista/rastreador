// Parte comum ao rastreador e ao experimento: câmera, detecção e calibração.
// ---------- Matemática (sem dependência do navegador) ----------
// Pontos do MediaPipe: íris, cantos e pálpebras de cada olho
const EYES=[{iris:468,a:33,b:133,up:159,lo:145},{iris:473,a:362,b:263,up:386,lo:374}];

function eyeFeatures(lm,e,w,h){
  const P=i=>[lm[i].x*w,lm[i].y*h];
  const a=P(e.a),b=P(e.b),c=P(e.iris),u=P(e.up),l=P(e.lo);
  const dx=b[0]-a[0],dy=b[1]-a[1],L=Math.hypot(dx,dy)||1;
  const ex=dx/L,ey=dy/L,mx=c[0]-(a[0]+b[0])/2,my=c[1]-(a[1]+b[1])/2;
  return {x:(mx*ex+my*ey)/L, y:(-mx*ey+my*ex)/L, open:Math.hypot(u[0]-l[0],u[1]-l[1])/L};
}
// Vetor: olhar médio, abertura, termos quadráticos e posição/rotação da cabeça
function features(lm,m,w,h){
  const A=eyeFeatures(lm,EYES[0],w,h),B=eyeFeatures(lm,EYES[1],w,h);
  const x=(A.x+B.x)/2,y=(A.y+B.y)/2,o=(A.open+B.open)/2;
  const f=[x,y,o,x*x*5,y*y*5,x*y*5];
  if(m) f.push(Math.atan2(m[8],m[10]),Math.asin(Math.max(-1,Math.min(1,-m[9]))),m[12]/50,m[13]/50,m[14]/100);
  else f.push(0,0,0,0,0);
  return {f,open:o};
}
const FLOOR=[.01,.01,.02,.01,.01,.01,.05,.05,.05,.05,.05];

function solve(A,B){ // eliminação de Gauss com pivô
  const n=A.length,M=A.map((r,i)=>[...r,...B[i]]),w=M[0].length;
  for(let i=0;i<n;i++){
    let p=i;for(let r=i+1;r<n;r++)if(Math.abs(M[r][i])>Math.abs(M[p][i]))p=r;
    [M[i],M[p]]=[M[p],M[i]];
    for(let r=0;r<n;r++)if(r!==i){const k=M[r][i]/M[i][i];for(let c=i;c<w;c++)M[r][c]-=k*M[i][c];}
  }
  return M.map((r,i)=>r.slice(n).map(v=>v/r[i]));
}
function trainRidge(X,Y,lambda=.01){
  const n=X.length,d=X[0].length;
  const mean=X[0].map((_,j)=>X.reduce((s,r)=>s+r[j],0)/n);
  const sd=mean.map((m,j)=>Math.max(FLOOR[j],Math.sqrt(X.reduce((s,r)=>s+(r[j]-m)**2,0)/n)));
  const ym=[0,1].map(k=>Y.reduce((s,r)=>s+r[k],0)/n);
  const Z=X.map(r=>r.map((v,j)=>(v-mean[j])/sd[j]));
  const A=[],B=[];
  for(let i=0;i<d;i++){
    A.push([]);B.push([0,0]);
    for(let j=0;j<d;j++){let s=0;for(const z of Z)s+=z[i]*z[j];A[i].push(s/n+(i===j?lambda:0));}
    for(let k=0;k<2;k++)B[i][k]=Z.reduce((s,z,q)=>s+z[i]*(Y[q][k]-ym[k]),0)/n;
  }
  const W=solve(A,B);
  return f=>[0,1].map(k=>ym[k]+f.reduce((s,v,j)=>s+(v-mean[j])/sd[j]*W[j][k],0));
}
// Filtro One Euro: suaviza parado, responde rápido em movimento
class OneEuro{
  constructor(min=.8,beta=4){this.min=min;this.beta=beta;this.x=null;this.dx=0;}
  next(v,t){
    if(this.x===null){this.x=v;this.t=t;return v;}
    const dt=Math.max(.001,(t-this.t)/1000);this.t=t;
    const a=fc=>1/(1+1/(2*Math.PI*fc*dt));
    this.dx+=a(1)*((v-this.x)/dt-this.dx);
    this.x+=a(this.min+this.beta*Math.abs(this.dx))*(v-this.x);
    return this.x;
  }
}
const median=a=>{const s=[...a].sort((p,q)=>p-q);return s[Math.floor(s.length/2)];};

// ---------- Câmera e detecção ----------
const VERSION='0.10.14';
const LIB=`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}`;
const MODEL='https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let landmarker=null,latest=null;

// Liga a câmera e chama onFrame a cada quadro: {f,open,t,dist} ou null sem rosto
async function ligarCamera(cam,avisar,onFrame){
  if(!navigator.mediaDevices?.getUserMedia)throw new Error('A câmera não funciona com a página aberta assim. No iPhone, abra o endereço https no Safari. No computador, use o Chrome ou Edge.');
  if(!cam.srcObject){
    avisar('Aguardando permissão da câmera…');
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720},facingMode:'user'}});
    cam.srcObject=stream;await cam.play();
  }
  if(landmarker)return;
  avisar('Baixando o modelo…');
  const v=await import(`${LIB}/vision_bundle.mjs`);
  const files=await v.FilesetResolver.forVisionTasks(`${LIB}/wasm`);
  const make=delegate=>v.FaceLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:MODEL,delegate},runningMode:'VIDEO',numFaces:1,outputFacialTransformationMatrixes:true});
  try{landmarker=await make('GPU');}catch{landmarker=await make('CPU');}
  let last=-1,dist=null;
  (function loop(){
    requestAnimationFrame(loop);
    if(cam.readyState<2||cam.currentTime===last)return;
    last=cam.currentTime;
    const t=performance.now(),r=landmarker.detectForVideo(cam,t),lm=r.faceLandmarks?.[0];
    if(!lm){latest=null;dist=null;onFrame(null);return;}
    const m=r.facialTransformationMatrixes?.[0]?.data;
    // Distância estimada do rosto à câmera, em cm (supõe uma lente padrão)
    if(m)dist=dist===null?-m[14]:dist+.15*(-m[14]-dist);
    latest={...features(lm,m,cam.videoWidth,cam.videoHeight),t,dist};
    onFrame(latest);
  })();
}
// ---------- Calibração ----------
async function collect(el,x,y){
  el.style.left=x*100+'%';el.style.top=y*100+'%';el.className='';el.hidden=false;
  await sleep(900);el.className='rec';
  const out=[];let last=0;const begin=performance.now();
  while(out.length<25&&performance.now()-begin<6000){
    if(latest&&latest.t!==last&&latest.open>.12){last=latest.t;out.push(latest.f);}
    await sleep(15);
  }
  el.hidden=true;
  if(out.length<10)throw new Error('Não consegui ver seus olhos. Melhore a luz, centralize o rosto e tente de novo.');
  return out;
}
// Mede o erro, em px, em pontos que não entram na calibração: 4, ou 2 na versão curta
async function measure(el,fn,curta=false){
  const errs=[];
  for(const p of [[.3,.3],[.7,.7],[.7,.3],[.3,.7]].slice(0,curta?2:4)){
    const q=(await collect(el,...p)).map(fn);
    errs.push(Math.hypot((median(q.map(v=>v[0]))-p[0])*innerWidth,(median(q.map(v=>v[1]))-p[1])*innerHeight));
  }
  return errs.reduce((a,b)=>a+b)/errs.length;
}
// Completa: 9 pontos. Curta: centro e 4 cantos, para quem se cansa rápido
async function calibrar(el,curta=false){
  const X=[],Y=[];
  for(const p of [[.5,.5],[.08,.08],[.92,.92],[.92,.08],[.08,.92],[.5,.08],[.5,.92],[.08,.5],[.92,.5]].slice(0,curta?5:9))
    for(const f of await collect(el,...p)){X.push(f);Y.push(p);}
  const model=trainRidge(X,Y);
  return {model,erro:await measure(el,model,curta)};
}
function mensagemErro(e){
  return {TypeError:'Não foi possível baixar o modelo. Verifique a internet e tente de novo.',NotAllowedError:'A câmera foi bloqueada. Libere o acesso nas permissões do navegador.',NotFoundError:'Nenhuma câmera encontrada.',NotReadableError:'A câmera está em uso por outro programa.'}[e.name]||e.message||'Não foi possível carregar o modelo. Verifique a internet.';
}
