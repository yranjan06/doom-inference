// Doom MoE engine: LFM2-MoE inference in ZScript.
// Resident weights (embedding, attention, conv, dense FFN, routers) are loaded once.
// Routed experts stay in the pk3 and are loaded into a fixed-size cache when the router asks for them.
// All work is resumable: Step() does one small unit, so the game keeps running between slices.

class MoeBin
{
    static int I32(string b, int i)
    {
        int at=i*4;
        int v=b.ByteAt(at)|(b.ByteAt(at+1)<<8)|(b.ByteAt(at+2)<<16)|(b.ByteAt(at+3)<<24);
        return v;
    }

    // IEEE-754 double from 8 little-endian bytes. Power of two by repeated squaring.
    static double F64(string b, int i)
    {
        int at=i*8;
        uint lo=uint(b.ByteAt(at))|(uint(b.ByteAt(at+1))<<8)|(uint(b.ByteAt(at+2))<<16)|(uint(b.ByteAt(at+3))<<24);
        uint hi=uint(b.ByteAt(at+4))|(uint(b.ByteAt(at+5))<<8)|(uint(b.ByteAt(at+6))<<16)|(uint(b.ByteAt(at+7))<<24);
        int ex=int((hi>>20)&0x7FFu);
        double frac=(double(hi&0xFFFFFu)*4294967296.0+double(lo))/4503599627370496.0;
        if(ex==0 && frac==0) return (hi&0x80000000u)!=0 ? -0.0 : 0.0;
        double m=ex==0 ? frac : 1.0+frac;
        int p=ex==0 ? -1022 : ex-1023;
        double base=p<0 ? 0.5 : 2.0;
        int n=p<0 ? -p : p;
        double scale=1.0;
        while(n>0) { if((n&1)!=0) scale*=base; base*=base; n>>=1; }
        double v=m*scale;
        return (hi&0x80000000u)!=0 ? -v : v;
    }
}

class MoeMat : Object
{
    // Resident matrix. Loaded once, then repacked 4 bytes per int: the matvec benchmark showed
    // packed ints with 2 rows at a time run ~1.55x faster than reading bytes from the lump string.
    string q;
    Array<int> p;
    Array<double> s;
    int rows, cols, packed;
    string stem;
    bool loaded;

    bool Prepare(string st, int r, int c)
    {
        stem=st; rows=r; cols=c; loaded=false; packed=0;
        int lq=Wads.CheckNumForFullName("w/"..st..".u8");
        int ls=Wads.CheckNumForFullName("w/"..st..".scale");
        if(lq<0 || ls<0) { Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR missing matrix %s",st); return false; }
        if(Wads.GetLumpLength(lq)!=r*c || Wads.GetLumpLength(ls)!=r*8 || (c%4)!=0)
        { Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR wrong size %s (%d x %d)",st,r,c); return false; }
        string sb=Wads.ReadLump(ls);
        s.Resize(r);
        for(int i=0;i<r;i++) s[i]=MoeBin.F64(sb,i);
        return true;
    }

    // Read the lump, then pack a slice per call. True when the matrix is ready.
    bool LoadStep()
    {
        int n=rows*cols/4;
        if(!loaded) { q=Wads.ReadLump(Wads.CheckNumForFullName("w/"..stem..".u8")); loaded=true; p.Resize(n); return false; }
        int end=min(packed+32768,n);
        for(int i=packed;i<end;i++)
        {
            int k=i*4;
            p[i]=q.ByteAt(k)|(q.ByteAt(k+1)<<8)|(q.ByteAt(k+2)<<16)|(q.ByteAt(k+3)<<24);
        }
        packed=end;
        if(packed>=n) { q=""; return true; }
        return false;
    }

    int ByteOf(int i)
    {
        return (p[i>>2]>>((i&3)*8))&255;
    }
}

class MoeExpert : Object
{
    string q;
    Array<double> s;
    int key;
    bool ready;
    double lastUse;
}

class MoeKV : Object
{
    Array<double> k, v;
    int n;
}

class MoeEngine : Object
{
    // config
    int nD, nL, nH, nKV, nHD, nFI, nEI, nE, nK, nDENSE, nV, nCL, nEOS, nBOS, nNORMTOPK, nROPEPOS;
    double nTHETA, nEPS, nRSF;
    Array<int> ltype;
    Array<double> rope;

    // resident weights
    Array<MoeMat> loadList;
    MoeMat embed;
    Array<MoeMat> convIn, convOut, wq, wk, wv, wo, w1, w2, w3, router;
    Array<double> opNorm, ffnNorm, convKernel, qNorm, kNorm, ebias, finalNorm;

    // expert cache
    Array<MoeExpert> slots;
    Array<int> slotOf;
    Array<int> banned;   // token ids that are never picked (e.g. <think>)
    int expertBytes, expertRows;
    double useTick;
    int hits, misses, loadCalls;
    double bytesRead, loadMs, computeMs;

    // vocab (optional) and HUD bookkeeping
    string vocabBlob;
    Array<int> vocabOff;
    Array<int> mark;      // per layer*E+e: 2 = hit this token, 3 = miss this token
    Array<int> marked;
    double residentBytes;

    // state
    Array<double> x, hv, buf, y, outv, ffn, t1, t2, t3, qa, ka, va, att, logits, rlog;
    Array<double> convState;
    Array<MoeKV> kvc;
    Array<int> sel;
    Array<double> selW;
    int loadIndex, pos, tid, layer, st, row, head, ek, curSlot;
    bool error, ready, needLogits, debug;
    int nextId;
    double nextValue;
    string traceLine;

    bool Configure()
    {
        int lc=Wads.CheckNumForFullName("moe/config.i32");
        int lf=Wads.CheckNumForFullName("moe/config.f64");
        int lr=Wads.CheckNumForFullName("moe/rope.f64");
        if(lc<0 || lf<0 || lr<0) { Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR no model in the loaded pk3 files"); return false; }
        string c=Wads.ReadLump(lc);
        nD=MoeBin.I32(c,0); nL=MoeBin.I32(c,1); nH=MoeBin.I32(c,2); nKV=MoeBin.I32(c,3); nHD=MoeBin.I32(c,4);
        nFI=MoeBin.I32(c,5); nEI=MoeBin.I32(c,6); nE=MoeBin.I32(c,7); nK=MoeBin.I32(c,8); nDENSE=MoeBin.I32(c,9);
        nV=MoeBin.I32(c,10); nCL=MoeBin.I32(c,11); nEOS=MoeBin.I32(c,12); nBOS=MoeBin.I32(c,13);
        nNORMTOPK=MoeBin.I32(c,14); nROPEPOS=MoeBin.I32(c,15);
        ltype.Resize(nL);
        for(int l=0;l<nL;l++) ltype[l]=MoeBin.I32(c,16+l);
        string f=Wads.ReadLump(lf);
        nTHETA=MoeBin.F64(f,0); nEPS=MoeBin.F64(f,1); nRSF=MoeBin.F64(f,2);
        string r=Wads.ReadLump(lr);
        int nr=nROPEPOS*(nHD/2)*2;
        rope.Resize(nr);
        for(int i=0;i<nr;i++) rope[i]=MoeBin.F64(r,i);
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_CONFIG hidden=%d layers=%d heads=%d/%d experts=%d top%d dense=%d vocab=%d",nD,nL,nH,nKV,nE,nK,nDENSE,nV);

        embed=Mat("embed",nV,nD);
        convIn.Resize(nL); convOut.Resize(nL); wq.Resize(nL); wk.Resize(nL); wv.Resize(nL); wo.Resize(nL);
        w1.Resize(nL); w2.Resize(nL); w3.Resize(nL); router.Resize(nL);
        opNorm.Resize(nL*nD); ffnNorm.Resize(nL*nD); convKernel.Resize(nL*nD*nCL);
        qNorm.Resize(nL*nHD); kNorm.Resize(nL*nHD); ebias.Resize(nL*nE);
        for(int l=0;l<nL;l++)
        {
            string p=String.Format("L%d.",l);
            Vec(p.."operator_norm",opNorm,l*nD,nD);
            Vec(p.."ffn_norm",ffnNorm,l*nD,nD);
            if(ltype[l]==0)
            {
                convIn[l]=Mat(p.."conv_in",3*nD,nD);
                convOut[l]=Mat(p.."conv_out",nD,nD);
                Vec(p.."conv_kernel",convKernel,l*nD*nCL,nD*nCL);
            }
            else
            {
                wq[l]=Mat(p.."q",nH*nHD,nD); wk[l]=Mat(p.."k",nKV*nHD,nD);
                wv[l]=Mat(p.."v",nKV*nHD,nD); wo[l]=Mat(p.."o",nD,nH*nHD);
                Vec(p.."q_norm",qNorm,l*nHD,nHD); Vec(p.."k_norm",kNorm,l*nHD,nHD);
            }
            if(l<nDENSE) { w1[l]=Mat(p.."w1",nFI,nD); w3[l]=Mat(p.."w3",nFI,nD); w2[l]=Mat(p.."w2",nD,nFI); }
            else { router[l]=Mat(p.."router",nE,nD); Vec(p.."expert_bias",ebias,l*nE,nE); }
        }
        finalNorm.Resize(nD);
        Vec("final_norm",finalNorm,0,nD);

        expertRows=2*nEI+nD;
        expertBytes=3*nEI*nD;
        int cacheMb=CVar.GetCVar('moe_cache_mb').GetInt();
        int n=int(double(cacheMb)*1048576.0/double(expertBytes));
        int all=(nL-nDENSE)*nE;
        int forced=CVar.GetCVar('moe_cache_slots').GetInt();
        if(forced>0) n=forced;
        n=clamp(n,nK,all);
        slots.Resize(n);
        for(int i=0;i<n;i++) { slots[i]=new("MoeExpert"); slots[i].key=-1; }
        slotOf.Resize(nL*nE);
        for(int i=0;i<nL*nE;i++) slotOf[i]=-1;
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_CACHE slots=%d of %d experts (%.1f MB each, %d MB budget)",n,all,expertBytes/1048576.0,cacheMb);

        x.Resize(nD); hv.Resize(nD); buf.Resize(3*nD); y.Resize(nD); outv.Resize(nD); ffn.Resize(nD);
        int big=max(nFI,nEI);
        t1.Resize(big); t2.Resize(big); t3.Resize(nD);
        qa.Resize(nH*nHD); ka.Resize(nKV*nHD); va.Resize(nKV*nHD); att.Resize(nH*nHD);
        logits.Resize(nV); rlog.Resize(nE); sel.Resize(nK); selW.Resize(nK);
        convState.Resize(nL*(nCL-1)*nD);
        kvc.Resize(nL);
        for(int l=0;l<nL;l++) if(ltype[l]!=0) kvc[l]=new("MoeKV");
        mark.Resize(nL*nE);
        for(int i=0;i<nL*nE;i++) mark[i]=0;
        for(int i=0;i<loadList.Size();i++) residentBytes+=double(loadList[i].rows)*loadList[i].cols;
        int lb=Wads.CheckNumForFullName("moe/vocab.bin");
        int li=Wads.CheckNumForFullName("moe/vocab.idx");
        if(lb>=0 && li>=0 && Wads.GetLumpLength(li)==(nV+1)*4)
        {
            vocabBlob=Wads.ReadLump(lb);
            string ib=Wads.ReadLump(li);
            vocabOff.Resize(nV+1);
            for(int i=0;i<=nV;i++) vocabOff[i]=MoeBin.I32(ib,i);
            Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_VOCAB %d tokens",nV);
        }
        return !error;
    }

    bool HasVocab() { return vocabOff.Size()==nV+1; }

    string Decode(int id)
    {
        if(!HasVocab() || id<0 || id>=nV) return String.Format("[%d]",id);
        return vocabBlob.Mid(vocabOff[id],vocabOff[id+1]-vocabOff[id]);
    }

    int CachedCount()
    {
        int n=0;
        for(int i=0;i<slots.Size();i++) if(slots[i].key>=0) n++;
        return n;
    }

    MoeMat Mat(string stem, int r, int c)
    {
        let m=new("MoeMat");
        if(!m.Prepare(stem,r,c)) error=true;
        loadList.Push(m);
        return m;
    }

    void Vec(string stem, Array<double> dst, int at, int count)
    {
        int lump=Wads.CheckNumForFullName("v/"..stem..".f64");
        if(lump<0 || Wads.GetLumpLength(lump)!=count*8) { Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR missing vector %s",stem); error=true; return; }
        string b=Wads.ReadLump(lump);
        for(int i=0;i<count;i++) dst[at+i]=MoeBin.F64(b,i);
    }

    // Loads resident matrices a slice at a time. True when everything is in RAM.
    bool LoadStep()
    {
        if(error) return false;
        if(loadIndex<loadList.Size()) { if(loadList[loadIndex].LoadStep()) loadIndex++; return false; }
        ready=true;
        return true;
    }

    void Reset()
    {
        for(int i=0;i<convState.Size();i++) convState[i]=0;
        for(int l=0;l<nL;l++) if(kvc[l]!=null) { kvc[l].k.Clear(); kvc[l].v.Clear(); kvc[l].n=0; }
    }

    void StartToken(int id, int p, bool wantLogits)
    {
        tid=id; pos=p; needLogits=wantLogits; layer=0; st=0; row=0;
        for(int i=0;i<marked.Size();i++) mark[marked[i]]=0;
        marked.Clear();
        for(int j=0;j<nD;j++) x[j]=(double(embed.ByteOf(tid*nD+j))-128.0)*embed.s[tid];
        traceLine="";
    }

    void Norm(Array<double> src, int so, Array<double> w, int wo, Array<double> dst, int dsto, int n)
    {
        double sum=0;
        for(int j=0;j<n;j++) { double v=src[so+j]; sum+=v*v; }
        double inv=1.0/sqrt(sum/n+nEPS);
        for(int j=0;j<n;j++) dst[dsto+j]=src[so+j]*inv*w[wo+j];
    }

    // rows [first,end) of a uint8 matrix stored at qbase with row scales at sbase
    void Rows(string q, int qbase, Array<double> s, int sbase, int cols, Array<double> inp, Array<double> outp, int first, int end, double bias)
    {
        for(int o=first;o<end;o++)
        {
            double a=0,b=0,c=0,d=0;
            int base=qbase+o*cols;
            int j=0;
            for(;j+3<cols;j+=4)
            {
                a+=q.ByteAt(base+j)*inp[j]; b+=q.ByteAt(base+j+1)*inp[j+1];
                c+=q.ByteAt(base+j+2)*inp[j+2]; d+=q.ByteAt(base+j+3)*inp[j+3];
            }
            for(;j<cols;j++) a+=q.ByteAt(base+j)*inp[j];
            outp[o]=((a+b)+(c+d)-bias)*s[sbase+o];
        }
    }

    // rows [first,end) of a packed matrix, two rows at a time (input values loaded once for both)
    void RowsPacked(Array<int> p, int cols, Array<double> s, Array<double> inp, Array<double> outp, int first, int end, double bias)
    {
        int c4=cols/4;
        int o=first;
        for(;o+1<end;o+=2)
        {
            double a0=0,a1=0;
            int b0=o*c4, b1=b0+c4;
            for(int k=0;k<c4;k++)
            {
                int j=k*4;
                double x0=inp[j], x1=inp[j+1], x2=inp[j+2], x3=inp[j+3];
                int w=p[b0+k];
                a0+=(w&255)*x0+((w>>8)&255)*x1+((w>>16)&255)*x2+((w>>24)&255)*x3;
                w=p[b1+k];
                a1+=(w&255)*x0+((w>>8)&255)*x1+((w>>16)&255)*x2+((w>>24)&255)*x3;
            }
            outp[o]=(a0-bias)*s[o];
            outp[o+1]=(a1-bias)*s[o+1];
        }
        for(;o<end;o++)
        {
            double a=0;
            int b0=o*c4;
            for(int k=0;k<c4;k++)
            {
                int j=k*4; int w=p[b0+k];
                a+=(w&255)*inp[j]+((w>>8)&255)*inp[j+1]+((w>>16)&255)*inp[j+2]+((w>>24)&255)*inp[j+3];
            }
            outp[o]=(a-bias)*s[o];
        }
    }

    double SumOf(Array<double> v, int n) { double t=0; for(int j=0;j<n;j++) t+=v[j]; return 128.0*t; }

    double mvBias;
    // One slice of a matvec over a resident matrix. True when all rows are done.
    bool MV(MoeMat m, Array<double> inp, Array<double> outp)
    {
        if(row==0) mvBias=SumOf(inp,m.cols);
        int end=min(row+16,m.rows);
        RowsPacked(m.p,m.cols,m.s,inp,outp,row,end,mvBias);
        row=end;
        if(row>=m.rows) { row=0; return true; }
        return false;
    }

    // One slice of a matvec over part 0 (w1), 1 (w3) or 2 (w2) of a cached expert.
    bool MVX(MoeExpert ex, int part, Array<double> inp, Array<double> outp)
    {
        int nrows=part==2 ? nD : nEI;
        int ncols=part==2 ? nEI : nD;
        int qbase=part*nEI*nD;
        int sbase=part*nEI;
        if(row==0) mvBias=SumOf(inp,ncols);
        int end=min(row+16,nrows);
        Rows(ex.q,qbase,ex.s,sbase,ncols,inp,outp,row,end,mvBias);
        row=end;
        if(row>=nrows) { row=0; return true; }
        return false;
    }

    // Find or start loading an expert. Returns a slot index; the slot is usable once ready.
    int Acquire(int l, int e)
    {
        int key=l*nE+e;
        int s=slotOf[key];
        useTick+=1;
        marked.Push(key);
        if(s>=0) { slots[s].lastUse=useTick; hits++; mark[key]=2; return s; }
        misses++;
        mark[key]=3;
        int victim=-1;
        double oldest=1e300;
        for(int i=0;i<slots.Size();i++)
        {
            if(slots[i].key<0) { victim=i; break; }
            if(slots[i].lastUse<oldest) { oldest=slots[i].lastUse; victim=i; }
        }
        let ex=slots[victim];
        if(ex.key>=0) slotOf[ex.key]=-1;
        ex.key=key; ex.ready=false; ex.q=""; ex.lastUse=useTick;
        slotOf[key]=victim;
        return victim;
    }

    // Read an expert lump into its slot. One ReadLump per miss; the bytes stay in the string.
    bool LoadExpert(MoeExpert ex)
    {
        if(ex.ready) return true;
        double t=MSTimeF();
        int l=ex.key/nE, e=ex.key%nE;
        string name=String.Format("x/L%dE%d",l,e);
        int lq=Wads.CheckNumForFullName(name..".u8");
        int ls=Wads.CheckNumForFullName(name..".scale");
        if(lq<0 || ls<0 || Wads.GetLumpLength(lq)!=expertBytes || Wads.GetLumpLength(ls)!=expertRows*8)
        { Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR missing expert %s",name); error=true; return false; }
        ex.q=Wads.ReadLump(lq);
        string sb=Wads.ReadLump(ls);
        if(ex.s.Size()!=expertRows) ex.s.Resize(expertRows);
        for(int i=0;i<expertRows;i++) ex.s[i]=MoeBin.F64(sb,i);
        loadCalls++;
        bytesRead+=expertBytes+expertRows*8;
        ex.ready=true;
        loadMs+=MSTimeF()-t;
        return true;
    }

    // Time per stage group, for profiling: 0 misc, 1 conv, 2 attention, 3 dense FFN, 4 router,
    // 5 expert load, 6 expert matvec, 7 logits
    Array<double> prof;
    static const int PGROUP[] = {0,0,0,0,0,0,0,0,0,0, 1,1,1,0,0,0,0,0,0,0, 2,2,2,2,2,2,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
                                 3,3,3,3,0,0,0,0,0,0, 4,4,5,5,6,6,6,6,6,0, 0,0,0,0,0,0,0,0,0,0, 7,7,7};

    bool Step()
    {
        if(prof.Size()!=8) { prof.Resize(8); for(int i=0;i<8;i++) prof[i]=0; }
        int g=st<73 ? PGROUP[st] : 0;
        double t=MSTimeF();
        bool r=StepInner();
        prof[g]+=MSTimeF()-t;
        return r;
    }

    bool StepInner()
    {
        int l=layer;
        switch(st)
        {
        case 0:
            Norm(x,0,opNorm,l*nD,hv,0,nD);
            st=ltype[l]==0 ? 10 : 20;
            return false;

        // short conv
        case 10: if(MV(convIn[l],hv,buf)) st=11; return false;
        case 11:
        {
            int sb=l*(nCL-1)*nD;
            for(int c=0;c<nD;c++)
            {
                double bx=buf[c]*buf[2*nD+c];
                int kb=l*nD*nCL+c*nCL;
                double acc=convKernel[kb+nCL-1]*bx;
                for(int k=0;k<nCL-1;k++) acc+=convKernel[kb+k]*convState[sb+k*nD+c];
                for(int k=0;k<nCL-2;k++) convState[sb+k*nD+c]=convState[sb+(k+1)*nD+c];
                convState[sb+(nCL-2)*nD+c]=bx;
                y[c]=buf[nD+c]*acc;
            }
            st=12; return false;
        }
        case 12: if(MV(convOut[l],y,outv)) st=30; return false;

        // attention
        case 20: if(MV(wq[l],hv,qa)) st=21; return false;
        case 21: if(MV(wk[l],hv,ka)) st=22; return false;
        case 22: if(MV(wv[l],hv,va)) st=23; return false;
        case 23:
        {
            int half=nHD/2;
            int rb=pos*half*2;
            for(int hh=0;hh<nH;hh++) { Norm(qa,hh*nHD,qNorm,l*nHD,qa,hh*nHD,nHD); ApplyRope(qa,hh*nHD,rb,half); }
            let c=kvc[l];
            for(int g=0;g<nKV;g++) { Norm(ka,g*nHD,kNorm,l*nHD,ka,g*nHD,nHD); ApplyRope(ka,g*nHD,rb,half); }
            for(int j=0;j<nKV*nHD;j++) { c.k.Push(ka[j]); c.v.Push(va[j]); }
            c.n++;
            head=0; st=24; return false;
        }
        case 24:
        {
            let c=kvc[l];
            int g=head/(nH/nKV);
            double scale=1.0/sqrt(double(nHD));
            double peak=-1e300;
            Array<double> sc;
            sc.Resize(c.n);
            for(int t=0;t<c.n;t++)
            {
                double acc=0;
                int kb=t*nKV*nHD+g*nHD;
                for(int j=0;j<nHD;j++) acc+=qa[head*nHD+j]*c.k[kb+j];
                sc[t]=acc*scale;
                if(sc[t]>peak) peak=sc[t];
            }
            double tot=0;
            for(int t=0;t<c.n;t++) { sc[t]=exp(sc[t]-peak); tot+=sc[t]; }
            for(int j=0;j<nHD;j++) att[head*nHD+j]=0;
            for(int t=0;t<c.n;t++)
            {
                double p=sc[t]/tot;
                int vb=t*nKV*nHD+g*nHD;
                for(int j=0;j<nHD;j++) att[head*nHD+j]+=p*c.v[vb+j];
            }
            head++;
            if(head>=nH) st=25;
            return false;
        }
        case 25: if(MV(wo[l],att,outv)) st=30; return false;

        // residual, then FFN
        case 30:
            for(int j=0;j<nD;j++) x[j]+=outv[j];
            Norm(x,0,ffnNorm,l*nD,hv,0,nD);
            st=l<nDENSE ? 40 : 50; return false;

        case 40: if(MV(w1[l],hv,t1)) st=41; return false;
        case 41: if(MV(w3[l],hv,t2)) st=42; return false;
        case 42: for(int j=0;j<nFI;j++) t1[j]=t1[j]/(1.0+exp(-t1[j]))*t2[j]; st=43; return false;
        case 43: if(MV(w2[l],t1,ffn)) st=60; return false;

        // routed experts
        case 50: if(MV(router[l],hv,rlog)) st=51; return false;
        case 51:
        {
            for(int k=0;k<nK;k++)
            {
                int best=-1; double bs=-1e300;
                for(int e=0;e<nE;e++)
                {
                    bool used=false;
                    for(int u=0;u<k;u++) if(sel[u]==e) used=true;
                    if(used) continue;
                    double sg=1.0/(1.0+exp(-rlog[e]));
                    double score=sg+ebias[l*nE+e];
                    if(score>bs) { bs=score; best=e; }
                }
                sel[k]=best;
                selW[k]=1.0/(1.0+exp(-rlog[best]));
            }
            if(nNORMTOPK!=0) { double t=0; for(int k=0;k<nK;k++) t+=selW[k]; for(int k=0;k<nK;k++) selW[k]=selW[k]/(t+1e-6); }
            for(int k=0;k<nK;k++) selW[k]*=nRSF;
            if(debug) { string r=String.Format(" L%d:",l); for(int k=0;k<nK;k++) r=r..String.Format("%d,",sel[k]); traceLine=traceLine..r; }
            for(int j=0;j<nD;j++) ffn[j]=0;
            ek=0; st=52; return false;
        }
        case 52: curSlot=Acquire(l,sel[ek]); st=53; return false;
        case 53: if(LoadExpert(slots[curSlot])) st=54; return false;
        case 54: if(MVX(slots[curSlot],0,hv,t1)) st=55; return false;
        case 55: if(MVX(slots[curSlot],1,hv,t2)) st=56; return false;
        case 56: for(int j=0;j<nEI;j++) t1[j]=t1[j]/(1.0+exp(-t1[j]))*t2[j]; st=57; return false;
        case 57: if(MVX(slots[curSlot],2,t1,t3)) st=58; return false;
        case 58:
            for(int j=0;j<nD;j++) ffn[j]+=selW[ek]*t3[j];
            ek++;
            st=ek<nK ? 52 : 60; return false;

        case 60:
            for(int j=0;j<nD;j++) x[j]+=ffn[j];
            layer++;
            st=layer<nL ? 0 : 70; return false;

        // final norm, tied output head, greedy pick
        case 70:
            if(!needLogits) return true;
            Norm(x,0,finalNorm,0,hv,0,nD);
            st=71; return false;
        case 71: if(MV(embed,hv,logits)) st=72; return false;
        case 72:
            for(int i=0;i<banned.Size();i++) if(banned[i]>=0 && banned[i]<nV) logits[banned[i]]=-1e300;
            nextId=0; nextValue=logits[0];
            for(int i=1;i<nV;i++) if(logits[i]>nextValue) { nextValue=logits[i]; nextId=i; }
            return true;
        }
        return true;
    }

    void ApplyRope(Array<double> v, int at, int rb, int half)
    {
        for(int i=0;i<half;i++)
        {
            double c=rope[rb+i*2], s=rope[rb+i*2+1];
            double a=v[at+i], b=v[at+half+i];
            v[at+i]=a*c-b*s;
            v[at+half+i]=b*c+a*s;
        }
    }
}
