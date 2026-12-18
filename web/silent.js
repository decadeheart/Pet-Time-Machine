'use strict';

// Both generations of the dance exporter write one interleaved mdat followed by
// moov. Only handle that layout. An old silent clip or another format stays as is.
async function silentDance(blob){
 if(!blob || !blob.size || blob.size>128*1024*1024)return null;
 try{
  function check(ok){if(!ok)throw Error('Unsupported dance MP4')}
  // Read only the top-level headers and the movie index. A five-minute
  // export can have more than 100 MiB of interleaved media.
  const top=[];
  for(let at=0;at<blob.size;){
   check(top.length<4 && at+8<=blob.size);
   const header=new Uint8Array(await blob.slice(at,at+8).arrayBuffer());
   const size=new DataView(header.buffer).getUint32(0);
   check(size>=8 && at+size<=blob.size);
   top.push({type:String.fromCharCode(...header.subarray(4)),start:at,end:at+size});
   at+=size
  }
  check(/^ftyp(free)?mdatmoov$/.test(top.map(box=>box.type).join('')));
  const mdat=top[top.length-2],moov=top[top.length-1];
  check(moov.end-moov.start<=4*1024*1024);
  const data=new Uint8Array(await blob.slice(moov.start).arrayBuffer());
  const view=new DataView(data.buffer);
  const uint=at=>view.getUint32(at);
  const tag=at=>String.fromCharCode(...data.subarray(at,at+4));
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
  const tracks=boxes(8,data.length).filter(box=>box.type==='trak');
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
    // 300 s at 30 fps gives 9,000 frames. 48 kHz AAC with 1,024 samples
    // per packet needs 14,064 entries including the encoder delay.
    check(count>0 && count<=16384 && box.start+header+stride*count===box.end);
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
     for(let n=0;n<perChunk;n++){
      const size=uint(sizes.at+4*sample++);
      check(size>0);
      end+=size
     }
     check(start>=mdat.start+8 && end<=mdat.end);
     chunks.push({field,start,end,kind})
    }
   }
   check(sample===sizes.count)
  }
  check(audio);
  // Keep video chunks as slices of the immutable input. Only the small
  // index and mdat header change. Preserve timestamps, edits and metadata.
  const header=new Uint8Array([0,0,0,0,109,100,97,116]); // mdat
  const parts=[blob.slice(0,mdat.start),header];
  let read=mdat.start+8,write=read;
  for(const chunk of chunks.sort((a,b)=>a.start-b.start)){
   check(chunk.start===read);
   read=chunk.end;
   if(chunk.kind==='soun')continue;
   parts.push(blob.slice(chunk.start,chunk.end));
   view.setUint32(chunk.field,write);
   write+=chunk.end-chunk.start
  }
  check(read===mdat.end);
  new DataView(header.buffer).setUint32(0,write-mdat.start);
  view.setUint32(0,data.length-(audio.end-audio.start));
  parts.push(data.subarray(0,audio.start),data.subarray(audio.end));
  return new Blob(parts,{type:'video/mp4'})
 }catch{return null}
}
