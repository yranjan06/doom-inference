// LFM2.5 tokenizer (text -> token ids), inside Doom.
// Same algorithm as tools/bpe_ref.py, which matches Hugging Face on 2048 test strings:
//   1. split out added tokens (<|im_start|>, <think>, ...)
//   2. pre-tokenize with the model's regex, written out by hand (ZScript has no regex)
//   3. a piece that is a whole vocab entry is one token (ignore_merges); otherwise byte-level BPE
// Nothing is copied into arrays at load: merges, vocab and unicode tables are binary-searched
// straight in the lump strings, so loading costs only the lump reads.

class MoeTok
{
    string mg; int nMg;        // merges sorted by (left, right): left, right, rank, result
    string un; int nUn;        // unicode ranges above 127: lo, hi, class (1 letter, 2 number, 3 space)
    string vb, vi, vs; int nV; // vocab bytes, offsets, ids sorted by bytes
    string bt;                 // id of each single byte
    Array<string> addStr; Array<int> addId;
    Array<int> ids;            // result of Encode
    Array<int> cps, cls, bpos, syms;

    static MoeTok Create()
    {
        int a=Wads.CheckNumForFullName("tok/merges.i32"), u=Wads.CheckNumForFullName("tok/uni.i32");
        int b=Wads.CheckNumForFullName("tok/vocab.bin"), x=Wads.CheckNumForFullName("tok/vocab.idx");
        int s=Wads.CheckNumForFullName("tok/vsort.i32"), y=Wads.CheckNumForFullName("tok/bytes.i32");
        int d=Wads.CheckNumForFullName("tok/added.txt");
        if(a<0||u<0||b<0||x<0||s<0||y<0||d<0) return null;
        let t=new("MoeTok");
        t.mg=Wads.ReadLump(a); t.nMg=Wads.GetLumpLength(a)/16;
        t.un=Wads.ReadLump(u); t.nUn=Wads.GetLumpLength(u)/12;
        t.vb=Wads.ReadLump(b); t.vi=Wads.ReadLump(x); t.vs=Wads.ReadLump(s); t.nV=Wads.GetLumpLength(s)/4;
        t.bt=Wads.ReadLump(y);
        Array<string> lines;
        Wads.ReadLump(d).Split(lines,"\n",TOK_SKIPEMPTY);
        for(int i=0;i<lines.Size();i++)
        {
            int sp=lines[i].IndexOf(" ");
            t.addId.Push(lines[i].Left(sp).ToInt());
            t.addStr.Push(lines[i].Mid(sp+1));
        }
        return t;
    }

    int ClassOf(int cp)
    {
        if(cp<128)
        {
            if((cp>=65 && cp<=90) || (cp>=97 && cp<=122)) return 1;
            if(cp>=48 && cp<=57) return 2;
            if(cp==32 || (cp>=9 && cp<=13)) return 3;
            return 0;
        }
        int lo=0, hi=nUn-1;
        while(lo<=hi)
        {
            int mid=(lo+hi)>>1;
            if(cp<MoeBin.I32(un,mid*3)) hi=mid-1;
            else if(cp>MoeBin.I32(un,mid*3+1)) lo=mid+1;
            else return MoeBin.I32(un,mid*3+2);
        }
        return 0;
    }

    // record index of the merge (left, right), or -1
    int FindMerge(int l, int r)
    {
        int lo=0, hi=nMg-1;
        while(lo<=hi)
        {
            int mid=(lo+hi)>>1;
            int ml=MoeBin.I32(mg,mid*4), mr=MoeBin.I32(mg,mid*4+1);
            if(l<ml || (l==ml && r<mr)) hi=mid-1;
            else if(l>ml || r>mr) lo=mid+1;
            else return mid;
        }
        return -1;
    }

    // compare piece bytes with token id's bytes, as unsigned bytes
    int Cmp(string p, int id)
    {
        int off=MoeBin.I32(vi,id), len=MoeBin.I32(vi,id+1)-off;
        int pl=p.Length(), n=min(pl,len);
        for(int i=0;i<n;i++)
        {
            int c1=p.ByteAt(i), c2=vb.ByteAt(off+i);
            if(c1!=c2) return c1<c2 ? -1 : 1;
        }
        return pl==len ? 0 : (pl<len ? -1 : 1);
    }

    int VocabId(string p)
    {
        int lo=0, hi=nV-1;
        while(lo<=hi)
        {
            int mid=(lo+hi)>>1, id=MoeBin.I32(vs,mid);
            int c=Cmp(p,id);
            if(c==0) return id;
            if(c<0) hi=mid-1; else lo=mid+1;
        }
        return -1;
    }

    void Bpe(string p)
    {
        int whole=VocabId(p);
        if(whole>=0) { ids.Push(whole); return; }
        syms.Clear();
        for(int i=0;i<int(p.Length());i++) syms.Push(MoeBin.I32(bt,p.ByteAt(i)));
        while(syms.Size()>1)
        {
            int best=-1, bestRank=0x7FFFFFFF, at=-1;
            for(int q=0;q<syms.Size()-1;q++)
            {
                int r=FindMerge(syms[q],syms[q+1]);
                if(r<0) continue;
                int rank=MoeBin.I32(mg,r*4+2);
                if(rank<bestRank) { bestRank=rank; best=r; at=q; }
            }
            if(best<0) break;
            syms[at]=MoeBin.I32(mg,best*4+3);
            syms.Delete(at+1);
        }
        for(int i=0;i<syms.Size();i++) ids.Push(syms[i]);
    }

    bool IsNl(int k) { return cps[k]==10 || cps[k]==13; }
    static int Lower(int c) { return (c>=65 && c<=90) ? c+32 : c; }

    // end of the regex match that starts at code point i
    int Match(int i, int n)
    {
        int c=cls[i], k=cps[i];
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if(k==39 && i+1<n)
        {
            int a=Lower(cps[i+1]);
            if(a==115 || a==116 || a==109 || a==100) return i+2;
            if(i+2<n)
            {
                int b=Lower(cps[i+2]);
                if((a==114 && b==101) || (a==118 && b==101) || (a==108 && b==108)) return i+3;
            }
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+
        int j=-1;
        if(c==1) j=i+1;
        else if(c!=2 && !IsNl(i) && i+1<n && cls[i+1]==1) j=i+2;
        if(j>=0) { while(j<n && cls[j]==1) j++; return j; }
        // \p{N}{1,3}
        if(c==2) { j=i+1; while(j<n && j<i+3 && cls[j]==2) j++; return j; }
        // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        int s0=(k==32 && i+1<n && cls[i+1]==0) ? i+1 : i;
        if(cls[s0]==0)
        {
            j=s0+1;
            while(j<n && cls[j]==0) j++;
            while(j<n && IsNl(j)) j++;
            return j;
        }
        // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        int e=i;
        while(e<n && cls[e]==3) e++;
        int lastNl=-1;
        for(int q=i;q<e;q++) if(IsNl(q)) lastNl=q;
        if(lastNl>=0) return lastNl+1;
        if(e==n) return e;
        if(e-1>i) return e-1;
        return e;
    }

    void EncodeSegment(string text, int s, int e)
    {
        cps.Clear(); cls.Clear(); bpos.Clear();
        int p=s;
        while(p<e)
        {
            int cp, np;
            [cp, np]=text.GetNextCodePoint(p);
            if(np<=p) np=p+1;
            cps.Push(cp); cls.Push(ClassOf(cp)); bpos.Push(p);
            p=np;
        }
        bpos.Push(e);
        int n=cps.Size(), i=0;
        while(i<n)
        {
            int j=Match(i,n);
            Bpe(text.Mid(bpos[i],bpos[j]-bpos[i]));
            i=j;
        }
    }

    void Encode(string text)
    {
        ids.Clear();
        int len=text.Length(), seg=0, i=0;
        while(i<=len)
        {
            int hit=-1;
            if(i<len && text.ByteAt(i)==60)
                for(int a=0;a<addStr.Size();a++)
                {
                    int al=addStr[a].Length();
                    if(i+al<=len && text.Mid(i,al)==addStr[a]) { hit=a; break; }
                }
            if(hit>=0 || i==len)
            {
                if(i>seg) EncodeSegment(text,seg,i);
                if(hit<0) break;
                ids.Push(addId[hit]);
                i+=addStr[hit].Length();
                seg=i;
            }
            else i++;
        }
    }

    // same chat template as tools/tok.py
    static string ChatPrompt(string q, bool think)
    {
        string s="<|startoftext|><|im_start|>user\n"..q.."<|im_end|>\n<|im_start|>assistant\n";
        if(!think) s=s.."<think></think>";
        return s;
    }
}
