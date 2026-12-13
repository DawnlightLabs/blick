// An optional graphic for the photographic plate only. Compare small patches
// across exposures. These offsets are independent of the model and demo clips.
export async function drawPlateMotion(canvas: HTMLCanvasElement) {
  const image = new Image();
  image.src = "/gallop.webp";
  await image.decode();
  const width = 144, height = 140;
  const scratch = document.createElement("canvas");
  scratch.width = width;
  scratch.height = height;
  const source = scratch.getContext("2d", {willReadFrequently:true})!;
  const photos = Array.from({length:12},(_,i)=>{
    source.drawImage(image,467*(i%4),456*Math.floor(i/4),467,456,0,0,width,height);
    return source.getImageData(0,0,width,height).data;
  });
  const ctx = canvas.getContext("2d")!;
  ctx.scale(canvas.width/width,canvas.height/height);
  ctx.lineCap="round";
  return (frame:number)=>{
    ctx.clearRect(0,0,width,height);
    const a=photos[frame], b=photos[(frame+1)%12];
    for(let y=32;y<129;y+=10) for(let x=12;x<134;x+=10) {
      const center=y*width+x;
      if(a[4*center]>140) continue;
      let best=Infinity, dx=0, dy=0;
      for(let v=-7;v<=7;v++) for(let u=-7;u<=7;u++) {
        let error=(u*u+v*v)*3;
        for(let j=-3;j<=3;j++) for(let k=-3;k<=3;k++) {
          const p=center+j*width+k;
          error+=Math.abs(a[4*p]-b[4*(p+v*width+u)]);
        }
        if(error<best){best=error;dx=u;dy=v;}
      }
      const length=Math.hypot(dx,dy);
      if(length<2) continue;
      ctx.save();
      ctx.translate(x,y);
      ctx.rotate(Math.atan2(dy,dx));
      ctx.beginPath();
      ctx.moveTo(0,0);ctx.lineTo(length,0);
      ctx.moveTo(length-1.4,-1.2);ctx.lineTo(length,0);ctx.lineTo(length-1.4,1.2);
      ctx.strokeStyle="#191B1D";ctx.lineWidth=1.5;ctx.stroke();
      ctx.strokeStyle="#A8DAF9";ctx.lineWidth=.8;ctx.stroke();
      ctx.restore();
    }
  };
}
