'use strict';

// Both generations of the dance exporter write one interleaved mdat followed by
// moov. Only handle that layout. An old silent clip or another format stays as is.
async function silentDance(blob){
 if(!blob || !blob.size || blob.size>3*1024*1024)return null;
 try{
  const data=new Uint8Array(await blob.arrayBuffer());
  const view=new DataView(data.buffer);
  const uint=at=>view.getUint32(at);
  const tag=at=>String.fromCharCode(...data.subarray(at,at+4));
  function check(ok){if(!ok)throw Error('Unsupported dance MP4')}
  function boxes(start,end){
   const list=[];
   for(let at=start;at<end;){
    const size=uint(at);
    check(size>=8 && at+size<=end && list.length<64);
    list.push({type:tag(at+4),start:at,end:at+size});
    at+=size
   }
   return list
  }
  function child(parent,type){
   const found=boxes(parent.start+8,parent.end).filter(box=>box.type===type);
   check(found.length===1);
   return found[0]
  }
  const top=boxes(0,data.length);
  check(/^ftyp(free)?mdatmoov$/.test(top.map(box=>box.type).join('')));
  const mdat=top[top.length-2],moov=top[top.length-1];
  const tracks=boxes(moov.start+8,moov.end).filter(box=>box.type==='trak');
  check(tracks.length===2);

  // Expand the sample tables for both tracks so their chunks must account
  // for every byte of mdat exactly once before we discard the audio.
  const chunks=[];
  let audio;
  for(const track of tracks){
   const media=child(track,'mdia'),handler=child(media,'hdlr');
   check(handler.end-handler.start>=20);
   const kind=tag(handler.start+16);
   check(kind==='vide'||(kind==='soun'&&!audio));
   if(kind==='soun')audio=track;
   const table=child(child(media,'minf'),'stbl');
   function entries(type,stride,header=16){
    const box=child(table,type),count=uint(box.start+header-4);
    check(count>0 && count<=1024 && box.start+header+stride*count===box.end);
    return {at:box.start+header,count}
   }
   const offsets=entries('stco',4),sizes=entries('stsz',4,20),runs=entries('stsc',12);
   check(uint(sizes.at-8)===0); // variable sample sizes
   let sample=0;
   for(let r=0;r<runs.count;r++){
    const row=runs.at+12*r,first=uint(row),perChunk=uint(row+4);
    const next=r+1<runs.count?uint(row+12):offsets.count+1;
    check((r!==0||first===1) && first<next && next<=offsets.count+1);
    check(perChunk>0 && uint(row+8)===1 && sample+(next-first)*perChunk<=sizes.count);
    for(let i=first;i<next;i++){
     const field=offsets.at+4*(i-1),start=uint(field);
     let end=start;
     for(let n=0;n<perChunk;n++)end+=uint(sizes.at+4*sample++);
     check(start<end && end<=mdat.end);
     chunks.push({field,start,end,kind})
    }
   }
   check(sample===sizes.count)
  }
  check(audio);
  // Compact H.264 chunks in this private buffer. Keep the entire video track
  // (including timestamps and edit lists) and the original AIGC metadata.
  let read=mdat.start+8,write=read;
  for(const chunk of chunks.sort((a,b)=>a.start-b.start)){
   check(chunk.start===read);
   read=chunk.end;
   if(chunk.kind==='soun')continue;
   data.copyWithin(write,chunk.start,chunk.end);
   view.setUint32(chunk.field,write);
   write+=chunk.end-chunk.start
  }
  check(read===mdat.end);
  view.setUint32(mdat.start,write-mdat.start);
  view.setUint32(moov.start,moov.end-moov.start-(audio.end-audio.start));
  return new Blob([data.subarray(0,write),data.subarray(moov.start,audio.start),
   data.subarray(audio.end)],{type:'video/mp4'})
 }catch{return null}
}
