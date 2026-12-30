// A small 3D orientation aid. The shape is fixed, never reconstructed from a face.
export function paint(canvas,pitch,yaw){
  const ctx=canvas.getContext('2d'), w=canvas.width=800, h=canvas.height=430;
  const p=-pitch*Math.PI/180, y=yaw*Math.PI/180;
  const project=([x,v,z])=>{
    const b=v*Math.cos(p)-z*Math.sin(p), c=v*Math.sin(p)+z*Math.cos(p);
    const a=x*Math.cos(y)+c*Math.sin(y), d=-x*Math.sin(y)+c*Math.cos(y);
    const k=1/(1-d/600);
    return [w/2+k*a,h/2+k*b,k];
  };
  function path(points,color,line=1,dots=false){
    ctx.beginPath();ctx.lineWidth=line;ctx.strokeStyle=color;
    points.map(project).forEach(([x,v,k])=>{
      ctx.lineTo(x,v);
      if(dots){ctx.fillStyle=color;ctx.fillRect(x-k,v-k,k*2,k*2)}
    });ctx.stroke();
  }
  const mesh=(a,b)=>{
    const v=Math.sin(b), c=Math.cos(b);
    return [Math.sin(a)*106*c*(1-.25*Math.max(v,0)),v*146,Math.cos(a)*89*c];
  };
  const seq=(n,fn)=>Array.from({length:n+1},(_,i)=>fn(i/n));
  for(let i=-8;i<=8;i++){
    path(seq(36,t=>mesh((t-.5)*Math.PI*1.13,i*.17)),i?'#459baf99':'#46e7cd',1.3,true);
  }
  for(let i=-10;i<=10;i++){
    path(seq(20,t=>mesh(i*.17,(t-.5)*Math.PI*.96)),i?'#559bb5ad':'#d5fffa',1.3,true);
  }
  for(const sign of [-1,1]){
    path([[sign*13,-28,86],[sign*35,-36,84],[sign*62,-28,70]],'#bbfbed',3);
    path(seq(30,t=>[sign*35+14*Math.cos(t*6.283),-15+5*Math.sin(t*6.283),87]),'#bcfbf1',2.4);
    path([[sign*35,-17,87],[sign*35,-13,87]],'#ffffff',4);
  }
  path([[-7,-6,90],[0,18,119],[11,22,88],[0,25,90],[-11,22,88]],'#b9f6ec',2.2);
  path([[-24,53,78],[0,55,84],[24,53,78]],'#b9f6ec',2.4);
  path([[0,18,119],[0,18,182]],'#ffc168',2.2);
  const [x,v]=project([0,18,182]);ctx.beginPath();ctx.arc(x,v,5,0,2*Math.PI);ctx.fillStyle='#ffc168';ctx.fill();
}
