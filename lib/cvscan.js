/* OpenCV-based scan pipeline: corner detection, perspective warp, document filters. */
"use strict";
const CVS=(()=>{
  let ready=false,loading=null;
  const del=(...m)=>m.forEach(x=>{try{x&&x.delete&&x.delete();}catch(e){}});
  function load(){
    if(loading)return loading;
    loading=new Promise((res,rej)=>{
      const s=document.createElement('script');s.src='lib/opencv.js';
      s.onload=async()=>{
        try{
          let c=window.cv;
          // The module object is thenable: awaiting it never settles. Use it directly once Mat exists.
          if(!(c&&c.Mat)){
            await new Promise((r,j)=>{const t0=Date.now();(function poll(){if(window.cv&&window.cv.Mat)r();else if(Date.now()-t0>40000)j(new Error('timeout'));else setTimeout(poll,100);})();});
            c=window.cv;
          }
          window.cv=c;ready=true;res(true);
        }catch(e){rej(e);}
      };
      s.onerror=()=>rej(new Error('opencv load'));document.head.appendChild(s);
    });
    loading.catch(()=>{loading=null;});
    return loading;
  }
  const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
  function orderPts(p){
    const s=p.map(q=>q[0]+q[1]),d=p.map(q=>q[0]-q[1]);
    return[p[s.indexOf(Math.min(...s))],p[d.indexOf(Math.max(...d))],p[s.indexOf(Math.max(...s))],p[d.indexOf(Math.min(...d))]];
  }
  function polyArea(p){let a=0;for(let i=0;i<4;i++){const j=(i+1)%4;a+=p[i][0]*p[j][1]-p[j][0]*p[i][1];}return Math.abs(a)/2;}
  function isConvex(p){let sg=0;for(let i=0;i<4;i++){const a=p[i],b=p[(i+1)%4],c=p[(i+2)%4];const z=(b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]);if(Math.abs(z)<1e-6)continue;const s=z>0?1:-1;if(sg&&s!==sg)return false;sg=s;}return true;}

  /* Find the page as a quadrilateral. Several candidate masks, scored by how much real edge lies along the sides. */
  function detect(canvas){
    const src=cv.imread(canvas),W=src.cols,H=src.rows,k=640/Math.max(W,H),w=Math.round(W*k),h=Math.round(H*k);
    const small=new cv.Mat(),gray=new cv.Mat(),blur=new cv.Mat();
    cv.resize(src,small,new cv.Size(w,h),0,0,cv.INTER_AREA);
    cv.cvtColor(small,gray,cv.COLOR_RGBA2GRAY);cv.GaussianBlur(gray,blur,new cv.Size(5,5),0);
    // gradient magnitude for side support
    const gx=new cv.Mat(),gy=new cv.Mat(),mag=new cv.Mat();
    cv.Sobel(blur,gx,cv.CV_32F,1,0,3);cv.Sobel(blur,gy,cv.CV_32F,0,1,3);cv.magnitude(gx,gy,mag);
    const md=mag.data32F;
    const support=q=>{
      let tot=0;
      for(let i=0;i<4;i++){const a=q[i],b=q[(i+1)%4],len=dist(a,b),n=Math.max(8,Math.round(len/6));let hit=0;
        for(let t=0;t<n;t++){const x=a[0]+(b[0]-a[0])*(t+.5)/n,y=a[1]+(b[1]-a[1])*(t+.5)/n;let best=0;
          for(let dx=-3;dx<=3;dx++)for(let dy=-3;dy<=3;dy++){const xx=Math.round(x+dx),yy=Math.round(y+dy);if(xx<0||yy<0||xx>=w||yy>=h)continue;const m=md[yy*w+xx];if(m>best)best=m;}
          if(best>90)hit++;}
        tot+=hit/n;}
      return tot/4;
    };
    const cands=[];
    const consider=mask=>{
      const m=new cv.Mat(),pad=new cv.Mat(),ker=cv.getStructuringElement(cv.MORPH_RECT,new cv.Size(5,5));
      cv.morphologyEx(mask,m,cv.MORPH_CLOSE,ker);cv.copyMakeBorder(m,pad,4,4,4,4,cv.BORDER_CONSTANT,new cv.Scalar(0));
      const cs=new cv.MatVector(),hier=new cv.Mat();cv.findContours(pad,cs,hier,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE);
      const arr=[];for(let i=0;i<cs.size();i++){const c=cs.get(i);arr.push({i,a:cv.contourArea(c)});c.delete();}
      arr.sort((x,y)=>y.a-x.a);
      for(const it of arr.slice(0,4)){
        if(it.a<w*h*.1)break;
        const c=cs.get(it.i),hull=new cv.Mat();cv.convexHull(c,hull);
        const peri=cv.arcLength(hull,true);let quad=null;
        for(const e of[.015,.02,.03,.04,.06]){const ap=new cv.Mat();cv.approxPolyDP(hull,ap,e*peri,true);if(ap.rows===4){quad=[];for(let r=0;r<4;r++)quad.push([ap.data32S[r*2]-4,ap.data32S[r*2+1]-4]);ap.delete();break;}ap.delete();}
        if(!quad){const rr=cv.minAreaRect(hull);const v=cv.RotatedRect.points(rr);quad=v.map(p=>[p.x-4,p.y-4]);}
        del(hull,c);
        quad=orderPts(quad.map(p=>[Math.min(w-1,Math.max(0,p[0])),Math.min(h-1,Math.max(0,p[1]))]));
        const qa=polyArea(quad),ratio=qa/(w*h);
        if(ratio<.12||ratio>.985||!isConvex(quad))continue;
        const rect=Math.min(1,it.a/qa);if(rect<.8)continue;
        const sup=support(quad);
        cands.push({quad,score:Math.pow(sup,1.5)*rect*Math.pow(ratio,.35)});
      }
      del(m,pad,ker,cs,hier);
    };
    // 1. Otsu both polarities
    for(const inv of[false,true]){const t=new cv.Mat();cv.threshold(blur,t,0,255,(inv?cv.THRESH_BINARY_INV:cv.THRESH_BINARY)|cv.THRESH_OTSU);consider(t);t.delete();}
    // 2. low saturation + bright (paper on coloured desk)
    {const hsv=new cv.Mat(),rgb=new cv.Mat(),t=new cv.Mat();cv.cvtColor(small,rgb,cv.COLOR_RGBA2RGB);cv.cvtColor(rgb,hsv,cv.COLOR_RGB2HSV);
      const lo=new cv.Mat(h,w,hsv.type(),[0,0,120,0]),hi=new cv.Mat(h,w,hsv.type(),[180,70,255,255]);cv.inRange(hsv,lo,hi,t);consider(t);del(hsv,rgb,t,lo,hi);}
    // 3. edge map, closed by dilation
    {const e=new cv.Mat(),ker=cv.getStructuringElement(cv.MORPH_ELLIPSE,new cv.Size(5,5));
      const med=(()=>{const a=Array.from(gray.data).sort((x,y)=>x-y);return a[a.length>>1];})();
      cv.Canny(blur,e,Math.max(10,.66*med*.5),Math.min(255,1.33*med*.8+20));cv.dilate(e,e,ker,new cv.Point(-1,-1),2);
      // fill: flood the outside, invert -> solid regions
      const pad=new cv.Mat();cv.copyMakeBorder(e,pad,1,1,1,1,cv.BORDER_CONSTANT,new cv.Scalar(0));
      const ff=pad.clone();cv.floodFill(ff,new cv.Mat(),new cv.Point(0,0),new cv.Scalar(128));
      const solid=new cv.Mat(h,w,cv.CV_8UC1);for(let y=0;y<h;y++)for(let x=0;x<w;x++)solid.data[y*w+x]=ff.data[(y+1)*(w+2)+(x+1)]===128?0:255;
      consider(solid);del(e,ker,pad,ff,solid);}
    del(src,small,gray,blur,gx,gy,mag);
    if(!cands.length){const mx=W*.05,my=H*.05;return[[mx,my],[W-mx,my],[W-mx,H-my],[mx,H-my]];}
    cands.sort((a,b)=>b.score-a.score);
    return cands[0].quad.map(p=>[p[0]/k,p[1]/k]);
  }

  /* Perspective warp to a flat page. Snaps to A4 ratio when close. */
  function warp(canvas,pts,maxSide=2800){
    let Wd=Math.max(dist(pts[0],pts[1]),dist(pts[3],pts[2])),Ht=Math.max(dist(pts[0],pts[3]),dist(pts[1],pts[2]));
    const A4=1.41421,r=Ht/Wd;
    if(Math.abs(r-A4)<A4*.06)Ht=Wd*A4;else if(Math.abs(1/r-A4)<A4*.06)Wd=Ht*A4;
    const s=Math.min(1,maxSide/Math.max(Wd,Ht));Wd=Math.max(16,Math.round(Wd*s));Ht=Math.max(16,Math.round(Ht*s));
    const src=cv.imread(canvas),dst=new cv.Mat();
    const a=cv.matFromArray(4,1,cv.CV_32FC2,pts.flat()),b=cv.matFromArray(4,1,cv.CV_32FC2,[0,0,Wd,0,Wd,Ht,0,Ht]);
    const M=cv.getPerspectiveTransform(a,b);
    cv.warpPerspective(src,dst,M,new cv.Size(Wd,Ht),cv.INTER_CUBIC,cv.BORDER_REPLICATE);
    // trim a hair off every side so desk pixels at the border never reach the filters
    const m=Math.max(2,Math.round(Math.min(Wd,Ht)*.007)),roi=dst.roi(new cv.Rect(m,m,Wd-2*m,Ht-2*m));
    const out=document.createElement('canvas');out.width=Wd-2*m;out.height=Ht-2*m;cv.imshow(out,roi);
    del(src,dst,roi,a,b,M);return out;
  }

  /* Divide out uneven lighting. The floor keeps big dark photos from being washed to white. */
  function normalise(rgb){
    const w=rgb.cols,h=rgb.rows,k=Math.min(1,220/Math.max(w,h));
    const sm=new cv.Mat();cv.resize(rgb,sm,new cv.Size(Math.max(8,Math.round(w*k)),Math.max(8,Math.round(h*k))),0,0,cv.INTER_AREA);
    const ker=cv.getStructuringElement(cv.MORPH_ELLIPSE,new cv.Size(9,9));
    cv.morphologyEx(sm,sm,cv.MORPH_CLOSE,ker);cv.GaussianBlur(sm,sm,new cv.Size(0,0),3);
    // paper level = high percentile of the estimated background luminance
    const g=new cv.Mat();cv.cvtColor(sm,g,cv.COLOR_RGB2GRAY);const arr=Array.from(g.data).sort((x,y)=>x-y);const P=arr[Math.floor(arr.length*.92)]||255;
    const floor=new cv.Mat(sm.rows,sm.cols,sm.type(),[P*.5,P*.5,P*.5,0]);cv.max(sm,floor,sm);
    const bg=new cv.Mat();cv.resize(sm,bg,new cv.Size(w,h),0,0,cv.INTER_LINEAR);
    const out=new cv.Mat();cv.divide(rgb,bg,out,255,-1);
    del(sm,ker,g,floor,bg);return out;
  }
  const lutEnh=(()=>{const l=new Uint8Array(256);for(let i=0;i<256;i++){let v=(i-18)/(238-18);v=Math.min(1,Math.max(0,v));v=Math.pow(v,1.25);l[i]=Math.round(v*255);}return l;})();
  function applyLut(m,lut){const d=m.data;for(let i=0;i<d.length;i++)d[i]=lut[d[i]];}
  function unsharp(m,amt,sigma){const bl=new cv.Mat();cv.GaussianBlur(m,bl,new cv.Size(0,0),sigma);cv.addWeighted(m,1+amt,bl,-amt,0,m);bl.delete();}

  function filter(canvas,p){
    let src=cv.imread(canvas);
    if(p.rot){const q=((p.rot%4)+4)%4,d=new cv.Mat();cv.rotate(src,d,q===1?cv.ROTATE_90_CLOCKWISE:q===2?cv.ROTATE_180:cv.ROTATE_90_COUNTERCLOCKWISE);src.delete();src=d;}
    const rgb=new cv.Mat();cv.cvtColor(src,rgb,cv.COLOR_RGBA2RGB);src.delete();
    let out;
    if(p.filter==='orig'){out=rgb;}
    else{
      const n=normalise(rgb);rgb.delete();
      if(p.filter==='enhance'){
        // keep colour: tone only on luminance so hues do not shift
        applyLut(n,lutEnh);unsharp(n,.7,1.3);out=n;
      }else{
        const g=new cv.Mat();cv.cvtColor(n,g,cv.COLOR_RGB2GRAY);n.delete();
        if(p.filter==='gray'){applyLut(g,lutEnh);unsharp(g,.7,1.3);out=new cv.Mat();cv.cvtColor(g,out,cv.COLOR_GRAY2RGB);g.delete();}
        else{ // bw
          const t=new cv.Mat();cv.GaussianBlur(g,g,new cv.Size(0,0),.9);
          const o=cv.threshold(g,t,0,255,cv.THRESH_BINARY|cv.THRESH_OTSU);
          const thr=Math.min(185,Math.max(140,o));cv.threshold(g,t,thr,255,cv.THRESH_BINARY);
          out=new cv.Mat();cv.cvtColor(t,out,cv.COLOR_GRAY2RGB);del(g,t);
        }
      }
    }
    if(p.b!==0||p.c!==100){const d=new cv.Mat();out.convertTo(d,-1,p.c/100,p.b+(1-p.c/100)*128);out.delete();out=d;}
    const rgba=new cv.Mat();cv.cvtColor(out,rgba,cv.COLOR_RGB2RGBA);
    const cvn=document.createElement('canvas');cvn.width=rgba.cols;cvn.height=rgba.rows;cv.imshow(cvn,rgba);del(out,rgba);return cvn;
  }
  return{load,detect,warp,filter,get ready(){return ready;}};
})();
