// PNG tEXt fields are ASCII. Canvas encoding otherwise drops the model's attribution.
function labelPng(blob,id){
 const value=JSON.stringify({AIGC:{Label:'1',ContentProducer:'PetTimeMachine-Local',ProduceID:id,
   ReservedCode1:'',ContentPropagator:'PetTimeMachine-Local',PropagateID:id,ReservedCode2:''}});
 const data=new TextEncoder().encode('tEXtAIGC\0'+value);
 let crc=0xffffffff;
 for(const v of data){
  crc^=v;
  for(let i=0;i<8;i++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)
 }
 const chunk=new Uint8Array(data.length+8),view=new DataView(chunk.buffer);
 view.setUint32(0,data.length-4);chunk.set(data,4);view.setUint32(data.length+4,(crc^0xffffffff)>>>0);
 return new Blob([blob.slice(0,33),chunk,blob.slice(33)],{type:'image/png'})
}
function uid(){
 if(crypto.randomUUID)return crypto.randomUUID();
 return Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('')
}
