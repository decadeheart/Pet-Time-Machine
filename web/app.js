'use strict';
const $=id=>document.getElementById(id), all=q=>[...document.querySelectorAll(q)];
const hide=(id,yes=true)=>$(id).hidden=yes,txt=(id,v)=>$(id).textContent=v;
const icons={cat:'猫咪',dog:'狗狗'};
let page='welcome',pet='cat',sample='cat',months=2,source='',current=null,prior='welcome',savedId='',toastTimer,task=null,job=null,readId=0;
let videoMode=false,pickingVideo=false,clipSession=null,readingPhoto=false;
let demoMode=null;

async function status(){
 if(!['127.0.0.1','localhost','[::1]'].includes(location.hostname)||window!==window.top)
  throw Error('请使用启动脚本打开本机页面。');
 const abort=new AbortController(), timer=setTimeout(()=>abort.abort(),8000);
 try{
  const response=await fetch('/api/status',{mode:'same-origin',redirect:'error',cache:'no-store',signal:abort.signal});
  const state=await valid(response).then(r=>r.json());
  if(typeof state.demo!=='boolean')throw Error('请确认本机服务版本后刷新本页。');
  return state
 }finally{clearTimeout(timer)}
}
async function connect(){
 try{
  const state=await status();
  demoMode=state.demo;
  document.body.dataset.mode=demoMode?'demo':'local';
  txt('runtime',demoMode?'样片模式':'本机生成');
  if(demoMode){
   txt('heroBlurb','猫咪和狗狗的 5 秒舞蹈样片');
   txt('clipFormat','5 秒竖屏 MP4 · 配乐版和无声版');
   txt('videoLabel','体验猫狗舞蹈');
   $('videoIcon').setAttribute('href','#film');
   txt('choiceHint','只展示预制样片，不会生成新作品');
   txt('photoLabel','看幼年照样片');
   txt('photoBlurb','切换猫狗，看看它们两个月大的样子。');
   txt('retryLabel','再看一张');txt('againLabel','换个主角');
   txt('stop','返回选择');
   hide('try');hide('change')
  }else{
   $('file').disabled=false
  }
  for(const id of ['chooseVideo','choose','try'])$(id).disabled=false;
  count()
 }catch{
  txt('runtime','未连接');hide('connection',false)
 }
}
$('reconnect').onclick=()=>location.reload();
function durationValue(value){
 const seconds=Number(value);
 return /^\d{1,3}$/.test(value)&&seconds>=1&&seconds<=300?seconds:null
}
function updateDuration(){
 const input=$('duration'),seconds=input.disabled?5:durationValue(input.value);
 $('generate').disabled=readingPhoto||!seconds;
 if(input.disabled)return;
 input.setAttribute('aria-invalid',String(!seconds));
 mark('#durationOptions button','duration',seconds);
 txt('durationHint',!seconds?'请输入 1 到 300 之间的整数秒数。':
  seconds>=30?'长片需要更多时间和内存，建议先用 5 秒试试。':
  '可直接输入秒数。时长越长，生成越慢。');
 txt('startLabel',seconds?'生成 '+seconds+' 秒舞蹈短片':'在本机生成短片')
}
$('duration').oninput=updateDuration;
$('duration').onkeydown=e=>{if(e.key==='Enter')e.preventDefault()};
for(const button of all('#durationOptions button'))button.onclick=()=>{
 $('duration').value=button.dataset.duration;updateDuration()
};
function setMode(video){
 videoMode=video;
 hide('photoOptions',video);hide('clipInfo',!video);hide('agreeTerms',!video);
 $('duration').disabled=!video||demoMode!==false;
 hide('durationOptions',$('duration').disabled);
 txt('formTitle',video?'萌宠舞蹈':demoMode?'幼年照样片':'先认识一下它');
 txt('presetHint',video?'仅展示预制舞蹈样片。':'预制样片展示两个月大的模样。名字会印在纪念卡上。');
 txt('startLabel',demoMode?(video?'查看舞蹈样片':'查看幼年照样片'):(video?'在本机生成短片':'在本机生成幼年照'));
 $('startIcon').setAttribute('href',video?'#film':'#clock');
 txt('working',demoMode?'正在读取内置样片':video?'正在制作萌宠短片':'时光正在倒转');
 updateDuration()
}
function flash(s){txt('toast',s);hide('toast',false);clearTimeout(toastTimer);toastTimer=setTimeout(()=>hide('toast'),5000)}
function show(p){
 if(page==='videoResult'&&p!==page)$('clip').pause();
 page=p;for(const node of all('main>section'))node.hidden=node.id!==p;hide('toast');window.scrollTo({top:0,behavior:'instant'});syncDemo()
}
function mark(sel,key,val){for(const node of all(sel))node.setAttribute('aria-pressed',String(node.dataset[key]===String(val)))}
function selectPet(v){pet=v;mark('.pets button','pet',v)}
function selectMonth(v){months=Number(v);mark('.ages button','age',v)}
for(const b of all('#sampleSwitch button'))b.onclick=()=>{
 sample=b.dataset.pet;mark('#sampleSwitch button','pet',sample);
 document.querySelector('.pictures').style.setProperty('--pair','url('+sample+'.jpg)');
};
for(const b of all('.pets button'))b.onclick=()=>{
 if(demoMode)pick(null,b.dataset.pet,videoMode);else selectPet(b.dataset.pet)
};
for(const b of all('.ages button'))b.onclick=()=>selectMonth(b.dataset.age);
for(const button of all('.close'))button.onclick=()=>button.closest('dialog').close();
for(const b of all('.privacy'))b.onclick=e=>{e.preventDefault();$('privacy').showModal()};
$('tips').onclick=()=>$('guide').showModal();
$('readTerms').onclick=()=>$('terms').showModal();
for(const modal of all('dialog'))modal.onclick=e=>{if(e.target===modal){const r=modal.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)modal.close()}};
function home(){
 if(task){if(!confirm('要取消当前生成吗？'))return;task.abort();return}
 ++readId;readingPhoto=false;source='';current=null;clearVideo();$('duration').value=5;setMode(false);$('name').value='';selectMonth(2);
 for(const id of ['original','young','preview','spinning'])$(id).removeAttribute('src');
 $('grid').replaceChildren();show('welcome')
}
$('home').onclick=home;
all('.back').forEach(b=>b.onclick=()=>{if(page==='library'&&prior!=='welcome')show(prior);else home()});
function canvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c}
function load(url){return new Promise((ok,bad)=>{const im=new Image();im.onload=()=>ok(im);im.onerror=()=>bad(Error('无法打开照片，请选用 JPG、PNG、WebP 或浏览器支持的 HEIC。'));im.src=url})}
async function pick(file,kind,video=page==='welcome'||(page==='form'&&videoMode)){
 if(task||demoMode===null)return;
 if(file&&demoMode)return flash('样片模式不读取个人照片。要用自己的照片，请启动本机生成版。');
 if(file&&(file.size<=0||file.size>15*1024*1024||!(/^(image\/(jpeg|png|webp|heif|heic))$/i.test(file.type)||(!file.type&&/\.(jpe?g|png|webp|heic|heif)$/i.test(file.name)))))return flash('请选用 15 MB 以内的 JPG、PNG、WebP 或 HEIC 照片。');
 const seq=++readId,fromSample=!file;
 readingPhoto=true;$('generate').disabled=true;
 const url=file?URL.createObjectURL(file):kind+'.jpg';
 try{
  const im=await load(url);
  const w=fromSample?im.naturalWidth/2:im.naturalWidth,h=im.naturalHeight;
  if(seq!==readId||task)return;
  if(Math.min(w,h)<128||Math.max(w,h)/Math.min(w,h)>5||w*h>50000000)throw Error('请换一张短边至少 128 像素、5000 万像素以内的非全景照片。');
  const f=Math.min(1080/Math.max(w,h),1),c=canvas(Math.round(w*f),Math.round(h*f)),ct=c.getContext('2d');
  ct.fillStyle='#fff9ee';ct.fillRect(0,0,c.width,c.height);
  ct.drawImage(im,0,0,w,h,0,0,c.width,c.height);
  source=c.toDataURL('image/jpeg',.91);
  if(!source.startsWith('data:image/jpeg'))throw Error('图片过大，试试较小的 JPG。');
  clearVideo();setMode(video);
  if(page!=='form'){$('name').value='';selectMonth(2)}
  if(kind)selectPet(kind);
  $('preview').src=source;current=null;
  show('form')
 }catch(e){flash(e.message)}finally{
  if(seq===readId){readingPhoto=false;updateDuration()}
  if(file)URL.revokeObjectURL(url)
 }
}
function choose(video){
 if(demoMode)return pick(null,page==='videoResult'?(pet==='cat'?'dog':'cat'):sample,video);
 if(demoMode===false){pickingVideo=video;$('file').click()}
}
$('choose').onclick=()=>choose(false);
$('chooseVideo').onclick=$('againVideo').onclick=()=>choose(true);
$('change').onclick=()=>choose(videoMode);
$('file').onchange=e=>{if(e.target.files[0])pick(e.target.files[0],null,pickingVideo);e.target.value=''};
$('try').onclick=()=>pick(null,sample,false);
window.addEventListener('paste',e=>{if(!document.querySelector('dialog[open]')&&e.clipboardData.files[0])pick(e.clipboardData.files[0])});
window.addEventListener('dragover',e=>{e.preventDefault();if(demoMode===false&&!task&&!document.querySelector('dialog[open]'))hide('drop',false)});
window.addEventListener('dragleave',e=>{if(!e.relatedTarget)hide('drop')});
window.addEventListener('drop',e=>{e.preventDefault();hide('drop');if(e.dataTransfer.files[0]&&!document.querySelector('dialog[open]'))pick(e.dataTransfer.files[0])});
const api=path=>'/api/'+(videoMode?'video/':'')+path;
function call(path,id='',signal,body,headers={}){
 return fetch(api(path),{
  method:'POST',mode:'same-origin',redirect:'error',cache:'no-store',
  headers:{'X-Pet-App':'1','X-Job':id,...headers},
  signal,body,keepalive:path==='cancel'
 })
}
const discard=id=>{if(id)call('cancel',id).catch(()=>{})};
window.addEventListener('pagehide',()=>{
 discard(job);job=null;task?.abort()
});
async function valid(r){
 if(r.ok)return r;
 const info=await r.json().catch(()=>({}));
 throw Error(info.error||'本机暂时无法处理，请稍后再试。')
}
const dataURL=b=>new Promise((ok,fail)=>{const r=new FileReader();r.onload=()=>ok(r.result);r.onerror=fail;r.readAsDataURL(b)});
function bytes(src){const binary=atob(src.slice(src.indexOf(',')+1));return Uint8Array.from(binary,ch=>ch.charCodeAt(0))}
function pausePoll(ms,signal){
 return new Promise(resolve=>{
  function finish(){clearTimeout(timer);signal.removeEventListener('abort',finish);resolve()}
  const timer=setTimeout(finish,ms);
  signal.addEventListener('abort',finish,{once:true})
 })
}
async function create(){
 if(task||readingPhoto||!source||demoMode===null)return;
 const custom=videoMode&&!demoMode;
 const duration=custom?durationValue($('duration').value):5;
 if(!duration){updateDuration();$('duration').focus();return}
 task=new AbortController();
 const {signal}=task,start=Date.now();
 const name=$('name').value.trim();
 let timer,timedOut=false;
 function limit(ms=20000){
  clearTimeout(timer);
  timer=setTimeout(()=>{timedOut=true;task.abort()},ms)
 }
 $('album').disabled=true;
 hide('clipProgress');$('clipProgress').value=0;
 if(custom)txt('working','正在制作 '+duration+' 秒短片');
 $('spinning').src=source;show('loading');txt('msg','正在确认本机服务状态…');
 const elapsed=()=>txt('elapsed','已用时 '+Math.floor((Date.now()-start)/1000)+' 秒');
 elapsed();const clock=setInterval(elapsed,1000);
 try{
  const ready=await status();
  signal.throwIfAborted();
  if(ready.demo!==demoMode)throw Error('运行模式已变更，请刷新页面后重试。');
  if(ready.busy)throw Error('本机正在处理其他任务，请稍后重试。');
  if(!ready.online)throw Error('本机服务暂时不可用，请检查启动窗口。');
  // A demo request carries only the sample choice, never a file.
  const headers={'X-Pet':pet,'X-Month':String(months)};
  if(custom)headers['X-Duration']=String(duration);
  if(!demoMode)headers['Content-Type']='image/jpeg';
  limit();
  const accepted=await valid(await call('create','',signal,demoMode?null:bytes(source),headers));
  job=(await accepted.json()).id;
  clearTimeout(timer);
  if(!job)throw Error('本机服务未返回任务编号。');
  txt('msg',demoMode?'准备展示预制作品…':'首次启动需要加载模型，请保持页面打开。');
  for(;;){
   signal.throwIfAborted();
   await pausePoll(demoMode?150:900,signal);
   signal.throwIfAborted();
   limit();
   const response=await valid(await call('result',job,signal));
   if(response.status===202){
    const progress=custom?await response.json().catch(()=>null):null;
    clearTimeout(timer);
    if(progress?.total>0&&progress.completed>0){
     const percent=Math.min(100,Math.floor(100*progress.completed/progress.total));
     $('clipProgress').value=percent;hide('clipProgress',false);
     txt('msg',percent===100?'正在封装视频…':'已生成 '+percent+'%，请保持页面打开。')
    }else if(!demoMode&&Date.now()-start>5000)txt('msg','正在本机运行，耗时取决于显卡性能。');
    continue
   }
   if(!response.headers.get('content-type')?.startsWith(videoMode?'video/mp4':'image/png'))
    throw Error('没有收到完整作品，请检查本机服务。');
   if(custom){
    // The polling timeout applies to each status request, not the full render.
    limit(Math.max(20000,duration*1000));
    txt('msg','正在读取本机生成的短片…')
   }
   const blob=await response.blob();
   clearTimeout(timer);
   if(!blob.size)throw Error('收到的作品为空，请重试。');
   const item={id:uid(),source,name,pet,months,created:Date.now()};
   if(videoMode){
    item.video=blob;item.videoKind='dance';
    item.duration=durationValue(response.headers.get('X-Duration'))||duration
   }else{
    item.photo=await dataURL(blob);await load(item.photo)
   }
   signal.throwIfAborted();
   display(item);break
  }
 }catch(err){
  show('form');
  if(timedOut)flash('本机服务响应超时，请检查启动窗口。');
  else if(signal.aborted)flash(demoMode?'已返回样片选择':'已取消本次生成');
  else flash(err instanceof TypeError||err.name==='AbortError'?'无法连接本机服务，请检查启动窗口。':err.message)
 }finally{
  clearTimeout(timer);clearInterval(clock);
  discard(job);job=null;task=null;$('album').disabled=false
 }
}
// Selecting a photo, typing a name or opening a notice never starts processing.
$('settings').onsubmit=e=>e.preventDefault();
$('name').onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)e.preventDefault()};
$('generate').onclick=e=>{e.preventDefault();if(e.isTrusted&&page==='form')create()};
$('stop').onclick=()=>task?.abort();
function slide(flag){
 $('viewer').classList.toggle('sliding',flag);hide('slider',!flag);hide('handle',!flag);
 txt('compare',flag?'◫　并排查看':'⇆　滑动对比');$('slider').value=50;$('slider').oninput()
}
$('slider').oninput=()=>$('viewer').style.setProperty('--x',$('slider').value+'%');
$('compare').onclick=()=>slide($('slider').hidden);
function clearVideo(){
 if(!clipSession)return;
 const clip=$('clip');
 clip.pause();clip.removeAttribute('src');clip.load();
 $('downloadVideo').removeAttribute('href');
 for(const id of ['withMusic','withoutMusic','shareVideo'])$(id).onclick=null;
 for(const url of clipSession.urls)URL.revokeObjectURL(url);
 clipSession=null
}
$('clip').onerror=()=>{
 if(clipSession)txt('videoHint','当前浏览器无法预览，请下载 MP4 后用系统播放器打开。')
};
function setVideoShare(blob,filename){
 let share;
 try{
  const files=[new File([blob],filename,{type:'video/mp4'})];
  if(navigator.share&&navigator.canShare?.({files}))share=()=>navigator.share({files})
 }catch{}
 hide('shareVideo',!share);
 $('shareVideo').onclick=share?async()=>{
  try{await share()}catch(err){if(err.name!=='AbortError')flash('分享失败，请下载 MP4 保存。')}
 }:null;
 const phone=/iPhone|iPad|iPod/.test(navigator.userAgent)||(navigator.platform==='MacIntel'&&navigator.maxTouchPoints>1);
 txt('videoHint',demoMode?'这是预制样片。安装模型后，可在本机为自己的宠物制作短片。':phone&&share?'点「分享 / 保存」，再选「存储视频」即可保存到系统相册。':
  phone?'下载后在「文件」中打开短片，点分享，再选「存储视频」。':
  '下载可保存到设备。「放入相册」仅保存在当前浏览器中。')
}
async function displayVideo(item){
 const dance=item.videoKind==='dance',title=dance?'萌宠舞蹈':'萌宠大头照';
 const duration=durationValue(item.duration)||5;
 const label='AI 生成 · '+duration+' 秒 · ';
 const clip=$('clip'),download=$('downloadVideo');
 const session=clipSession={urls:[]};
 txt('clipTitle',title);txt('clipDesc',label+'竖屏 MP4');txt('videoHint','');
 hide('editDuration',demoMode||!item.source);
 hide('clipVersions');hide('clipButtons');show('videoResult');
 // Keep one original in the album. Both versions are prepared locally so a
 // share or download tap can use the selected file within the same gesture.
 const silent=dance&&typeof silentDance==='function'?await silentDance(item.video):null;
 if(session!==clipSession)return;
 const files=silent?[item.video,silent]:[item.video];
 session.urls=files.map(blob=>URL.createObjectURL(blob));
 function select(quiet,preview){
  const index=quiet?1:0,version=silent?(quiet?'无声版':'配乐版'):'';
  item.noMusic=quiet;
  $('withMusic').setAttribute('aria-pressed',String(!quiet));
  $('withoutMusic').setAttribute('aria-pressed',String(quiet));
  txt('clipDesc',label+(!dance?'竖屏无声 MP4':
   !silent?'仅可保存原版':
   quiet?'无音轨，可自行配乐':
   preview?'原创配乐':'点「配乐版」试听'));
  download.download=title+(duration===5?'':'-'+duration+'秒')+(version?'-'+version:'')+'-AI生成.mp4';
  download.href=session.urls[index];
  download.querySelector('span').textContent='下载'+version+' MP4';
  setVideoShare(files[index],download.download);
  if(clip.src!==download.href)clip.src=download.href;
  clip.muted=quiet||!preview;
  if(preview)clip.play().catch(()=>{})
 }
 if(silent){
  $('withMusic').onclick=()=>select(false,true);
  $('withoutMusic').onclick=()=>select(true,true);
  hide('clipVersions',false)
 }
 select(!!silent&&item.noMusic===true,false);
 hide('clipButtons',false)
}
function setFavorite(saved){
 const button=$(current.video?'videoFav':'fav');
 button.disabled=saved;button.querySelector('span').textContent=saved?'已收藏':'放入相册'
}
function display(item,saved=false){
 if(item.video)$('duration').value=durationValue(item.duration)||5;
 clearVideo();setMode(!!item.video);
 current=item;source=item.source;selectPet(item.pet);selectMonth(item.months);$('name').value=item.name;$('preview').src=item.source;
 setFavorite(saved);
 if(item.video){displayVideo(item);return}
 $('original').src=item.source;$('young').src=item.photo;
 txt('title',(item.name||'它')+'的小时候');txt('agelabel',item.months+' 个月 · AI 生成');
 txt('tag',demoMode?'预制样片':saved?'我的相册':'时光来信');
 slide(false);show('result')
}
$('retry').onclick=()=>show('form');
$('editDuration').onclick=()=>{
 clearVideo();show('form');$('duration').focus();$('duration').select()
};
const request=dbreq=>new Promise((ok,no)=>{dbreq.onsuccess=()=>ok(dbreq.result);dbreq.onerror=()=>no(dbreq.error)});
async function dbCall(method,arg){
 const o=indexedDB.open(demoMode?'pet-time-machine-samples':'pet-time-machine-local',1);o.onupgradeneeded=()=>o.result.createObjectStore('memories',{keyPath:'id'});
 const db=await request(o),t=db.transaction('memories',['put','delete'].includes(method)?'readwrite':'readonly');
 const done=new Promise((ok,no)=>{t.oncomplete=ok;t.onabort=()=>no(t.error)});
 const store=t.objectStore('memories');
 try{const [result]=await Promise.all([request(arg===undefined?store[method]():store[method](arg)),done]);return result}finally{db.close()}
}
async function count(){try{const n=await dbCall('count');txt('total',n);hide('total',!n)}catch{hide('total')}}
$('fav').onclick=$('videoFav').onclick=async()=>{
 if(!current)return;
 const item=current;
 try{await dbCall('put',item);if(item===current){setFavorite(true);flash('已添加到本浏览器的相册。')}count()}catch{flash('相册无法保存或空间不足，请先下载到设备。')}
};
async function library(){
 try{
  const items=await dbCall('getAll');$('grid').replaceChildren();hide('empty',!!items.length);
  for(const item of items.sort((a,b)=>b.created-a.created)){
   const wrap=document.createElement('article'),button=document.createElement('button'),img=new Image(),row=document.createElement('div'),remove=document.createElement('button'),name=document.createElement('span');
   if(item.video)button.className='clipThumb';
   wrap.className='saved';img.src=item.video?item.source:item.photo;img.alt=(item.name||icons[item.pet])+(item.video?'的 AI 短片':'的纪念照');img.loading='lazy';button.append(img);button.onclick=()=>display(item,true);
   row.className='flex';name.textContent=(item.name||icons[item.pet])+' · '+(item.video?(durationValue(item.duration)||5)+' 秒短片':item.months+' 个月');remove.textContent='移除';remove.onclick=()=>{savedId=item.id;$('confirm').showModal()};
   row.append(name,remove);wrap.append(button,row);$('grid').append(wrap)
  }
  show('library')
 }catch{flash('当前浏览器无法使用本地相册，请直接下载。')}
}
$('album').onclick=()=>{if(page!=='library'&&!task&&demoMode!==null){++readId;readingPhoto=false;updateDuration();prior=page;library()}};
$('remove').onclick=async()=>{try{await dbCall('delete',savedId);if(savedId===current?.id)setFavorite(false);$('confirm').close();count();await library()}catch{flash('移除失败，请稍后重试。')}};
function paint(ctx,photo,x,y,d){
 const side=Math.min(photo.width,photo.height);
 ctx.drawImage(photo,(photo.width-side)/2,(photo.height-side)/2,side,side,x,y,d,d)
}
async function save(card){
 const it=current;if(!it)return;
 try{
  const [past,now]=await Promise.all([load(it.photo),load(it.source)]);
  const c=canvas(card?1600:past.width,card?1070:past.height),ctx=c.getContext('2d');
  if(card){
   ctx.fillStyle='#fcf7ed';ctx.fillRect(0,0,c.width,c.height);
   ctx.fillStyle='#412d23';ctx.font='bold 54px "Songti SC",serif';ctx.fillText((it.name||'它')+'的小时候',56,90,1150);
   ctx.fillStyle='#b5532f';ctx.font='34px sans-serif';ctx.fillText('遇见你之前',1350,88);
   paint(ctx,now,54,138,732);paint(ctx,past,814,138,732);
   ctx.textAlign='center';ctx.fillStyle='#492d23';ctx.font='38px "Kaiti SC",serif';ctx.fillText('现在',420,930);ctx.fillText(it.months+' 个月',1180,930);
   ctx.font='28px sans-serif';ctx.fillStyle='#826652';ctx.fillText('AI 生成的幼年想象图    ·    宠物时光机',800,1025);
  }else{
   ctx.drawImage(past,0,0);ctx.fillStyle='#24180cb0';ctx.fillRect(14,c.height-49,164,35);
   ctx.fillStyle='#fff';ctx.font='18px sans-serif';ctx.fillText('AI 生成 · 幼年想象',26,c.height-25)
  }
  const blob=await new Promise(ok=>c.toBlob(ok,'image/png'));
  const a=document.createElement('a');const labelled=labelPng(blob,it.id+(card?'-pair':'-young'));a.href=URL.createObjectURL(labelled);a.download=(card?'遇见你之前':'AI幼年照')+'-'+it.months+'个月.png';
  if(matchMedia('(pointer:coarse)').matches || /MicroMessenger/i.test(navigator.userAgent)){
   $('saveimage').src=await dataURL(labelled);
   $('direct').onclick=()=>{document.body.appendChild(a);a.click();a.remove()};
   $('phone').onclose=()=>{URL.revokeObjectURL(a.href);$('saveimage').removeAttribute('src');$('direct').onclick=null};
   $('phone').showModal();
  }else{
   document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),60000)
  }
 }catch{flash('下载失败，请换用系统浏览器打开。')}
}
$('pic').onclick=()=>save(false);$('card').onclick=()=>save(true);
// Load the bundled example only when the player is visible.
function setupDemo(){
 const video=$('demo'),toggle=$('demoToggle'),sound=$('demoSound');
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 let visible=false,wanted=!reduced.matches,loading=false,failed=false;
 function button(node,label,icon){
  node.setAttribute('aria-label',label);
  node.title=label;
  node.querySelector('use').setAttribute('href','#'+icon+'Icon')
 }
 function controls(){
  button(toggle,video.paused?'播放样片':'暂停样片',video.paused?'play':'pause');
  button(sound,video.muted?'打开声音':'关闭声音',video.muted?'mute':'sound')
 }
 function stop(){
  video.muted=true;
  video.pause();
  controls()
 }
 function fallback(){
  failed=true;stop();
  video.removeAttribute('src');
  video.load();
  document.querySelector('.demoControls').hidden=true;
  document.querySelector('.demoFallback').hidden=false
 }
 function onScreen(){
  return page==='welcome'&&visible&&!document.hidden&&!document.querySelector('dialog[open]')
 }
 async function sync(){
  if(!onScreen()){stop();return}
  if(!wanted||loading||failed)return;
  if(!video.hasAttribute('src')){
   loading=true;
   try{
    const {previewBlob}=await import('./dance-preview.js');
    video.src=URL.createObjectURL(previewBlob())
   }catch{fallback();return}
   finally{loading=false}
  }
  if(!onScreen()||!wanted||!video.paused)return;
  try{await video.play()}
  catch(err){
   // Low-power mode and some in-app browsers require an explicit tap.
   if(err.name==='NotAllowedError'){wanted=false;stop()}
   else if(err.name!=='AbortError')fallback()
  }
 }
 video.onplay=video.onpause=video.onvolumechange=controls;
 video.onerror=()=>{if(!failed)fallback()};
 toggle.onclick=()=>{
  wanted=video.paused;
  if(wanted)sync();else video.pause()
 };
 video.onclick=()=>toggle.click();
 sound.onclick=()=>{
  video.muted=!video.muted;
  if(!video.muted){wanted=true;sync()}
 };
 const preference=()=>{wanted=!reduced.matches;if(wanted)sync();else stop()};
 if(reduced.addEventListener)reduced.addEventListener('change',preference);
 else reduced.addListener(preference);
 document.addEventListener('visibilitychange',sync);
 window.addEventListener('pagehide',stop);
 window.addEventListener('pageshow',sync);
 const modalObserver=new MutationObserver(sync);
 for(const modal of all('dialog'))modalObserver.observe(modal,{attributes:true,attributeFilter:['open']});
 if('IntersectionObserver' in window){
  new IntersectionObserver(entries=>{
   visible=entries[entries.length-1].intersectionRatio>=.25;
   sync()
  },{threshold:[0,.25]}).observe(video)
 }else{
  visible=true;requestAnimationFrame(sync)
 }
 controls();
 return sync
}
const syncDemo=setupDemo();
connect();
