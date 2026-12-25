version "4.14"

// Phase 0: how fast can ZScript get bytes out of a pk3?
// For each lump: time Wads.ReadLump, time a byte-by-byte copy into Array<uint8>,
// and time a 1 MB dot product read straight from the string vs from the array.

class BenchRunner : StaticEventHandler
{
    ui Array<string> names;
    ui int idx, stage;
    ui bool autoChecked;

    override void ConsoleProcess(ConsoleEvent e)
    {
        if(e.Name ~== "lumpbench") Begin();
    }

    ui void Begin()
    {
        names.Clear();
        names.Push("data/b1.bin");
        names.Push("data/b4.bin");
        names.Push("data/expert.bin");
        names.Push("data/b16.bin");
        names.Push("data/b1.bin");
        names.Push("data/expert.bin");
        names.Push("data/after4g.bin");
        idx=0; stage=1;
        let jit=CVar.FindCVar('vm_jit');
        Console.Printf("BENCH_START jit=%d", jit==null ? -1 : jit.GetInt());
    }

    override void UiTick()
    {
        if(!autoChecked && gamestate==GS_LEVEL)
        {
            autoChecked=true;
            if(CVar.GetCVar('bench_autorun').GetBool()) Begin();
        }
        if(stage==1) RunOne();
    }

    ui void RunOne()
    {
        if(idx>=names.Size()) { stage=0; Console.Printf("BENCH_DONE"); return; }
        string name=names[idx];
        idx++;
        int lump=Wads.CheckNumForFullName(name);
        if(lump<0) { Console.Printf("BENCH_MISSING %s",name); return; }
        int len=Wads.GetLumpLength(lump);
        double mb=len/1048576.0;

        double t0=MSTimeF();
        string blob=Wads.ReadLump(lump);
        double t1=MSTimeF();

        Array<uint8> bytes;
        bytes.Resize(len);
        for(int i=0;i<len;i++) bytes[i]=blob.ByteAt(i);
        double t2=MSTimeF();

        int n=min(len,1048576);
        double a=0,b=0,c=0,d=0;
        for(int i=0;i<n;i+=4)
        {
            a+=blob.ByteAt(i)*0.5; b+=blob.ByteAt(i+1)*0.5;
            c+=blob.ByteAt(i+2)*0.5; d+=blob.ByteAt(i+3)*0.5;
        }
        double t3=MSTimeF();
        double e=0,f=0,g=0,h=0;
        for(int i=0;i<n;i+=4)
        {
            e+=bytes[i]*0.5; f+=bytes[i+1]*0.5;
            g+=bytes[i+2]*0.5; h+=bytes[i+3]*0.5;
        }
        double t4=MSTimeF();

        int sum=0;
        for(int i=0;i<n;i++) sum=(sum+bytes[i])%1000000007;

        double nmb=n/1048576.0;
        Console.Printf("BENCH %s bytes=%d read_ms=%.3f copy_ms=%.3f copy_ms_per_mb=%.3f dot_str_ms_per_mb=%.3f dot_arr_ms_per_mb=%.3f sum1mb=%d chk=%.0f",
            name,len,t1-t0,t2-t1,(t2-t1)/mb,(t3-t2)/nmb,(t4-t3)/nmb,sum,(a+b+c+d)-(e+f+g+h));
    }
}
