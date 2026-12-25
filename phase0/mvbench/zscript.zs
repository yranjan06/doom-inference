version "4.14"

// Matvec variants in ZScript on a 1024 x 2048 uint8 matrix (2 MB), the shape of the real experts.
class MvBench : StaticEventHandler
{
    ui bool autoChecked;
    ui int stage;
    ui string qs;
    ui Array<uint8> qa;
    ui Array<int> qp;
    ui Array<double> qd, x, y;
    const ROWS = 1024;
    const COLS = 2048;

    override void ConsoleProcess(ConsoleEvent e) { if(e.Name ~== "mvbench") stage=1; }

    override void UiTick()
    {
        if(!autoChecked && gamestate==GS_LEVEL)
        {
            autoChecked=true;
            if(CVar.GetCVar('mvbench_autorun').GetBool()) stage=1;
        }
        if(stage==1) { Run(); stage=0; }
    }

    ui double Sum(Array<double> v) { double t=0; for(int i=0;i<v.Size();i++) t+=v[i]; return t; }

    ui void Run()
    {
        int n=ROWS*COLS;
        string b=Wads.ReadLump(Wads.CheckNumForFullName("data/m.bin"));
        qs=b;
        double t0=MSTimeF();
        qa.Resize(n); for(int i=0;i<n;i++) qa[i]=qs.ByteAt(i);
        double t1=MSTimeF();
        qp.Resize(n/4);
        for(int i=0;i<n/4;i++) { int k=i*4; qp[i]=qs.ByteAt(k)|(qs.ByteAt(k+1)<<8)|(qs.ByteAt(k+2)<<16)|(qs.ByteAt(k+3)<<24); }
        double t2=MSTimeF();
        qd.Resize(n); for(int i=0;i<n;i++) qd[i]=qs.ByteAt(i)-128.0;
        x.Resize(COLS); for(int j=0;j<COLS;j++) x[j]=((j*37)%101)/50.0-1.0;
        y.Resize(ROWS);
        double mb=n/1048576.0;
        Console.Printf("MV_CONVERT array_ms_per_mb=%.2f packed_ms_per_mb=%.2f",(t1-t0)/mb,(t2-t1)/mb);
        for(int rep=0;rep<2;rep++)
        {
            Time("A_string_1row",0); Time("B_array_1row",1); Time("C_packed_1row",2);
            Time("D_string_4row",3); Time("E_packed_4row",4); Time("F_packed_2row",5);
            Time("G_double_1row",6); Time("H_string_8unroll",7);
        }
        Console.Printf("MV_DONE");
    }

    ui void Time(string name, int v)
    {
        double t=MSTimeF();
        for(int it=0;it<3;it++) Mv(v);
        double el=(MSTimeF()-t)/3.0;
        Console.Printf("MV %s ms_per_mb=%.3f sum=%.6f",name,el/(ROWS*COLS/1048576.0),Sum(y));
    }

    ui void Mv(int v)
    {
        if(v==0)
            for(int o=0;o<ROWS;o++)
            {
                double a=0,b=0,c=0,d=0; int base=o*COLS;
                for(int j=0;j<COLS;j+=4)
                { a+=qs.ByteAt(base+j)*x[j]; b+=qs.ByteAt(base+j+1)*x[j+1]; c+=qs.ByteAt(base+j+2)*x[j+2]; d+=qs.ByteAt(base+j+3)*x[j+3]; }
                y[o]=(a+b)+(c+d);
            }
        else if(v==1)
            for(int o=0;o<ROWS;o++)
            {
                double a=0,b=0,c=0,d=0; int base=o*COLS;
                for(int j=0;j<COLS;j+=4)
                { a+=qa[base+j]*x[j]; b+=qa[base+j+1]*x[j+1]; c+=qa[base+j+2]*x[j+2]; d+=qa[base+j+3]*x[j+3]; }
                y[o]=(a+b)+(c+d);
            }
        else if(v==2)
            for(int o=0;o<ROWS;o++)
            {
                double a=0,b=0,c=0,d=0; int base=o*(COLS/4);
                for(int k=0;k<COLS/4;k++)
                {
                    int w=qp[base+k]; int j=k*4;
                    a+=(w&255)*x[j]; b+=((w>>8)&255)*x[j+1]; c+=((w>>16)&255)*x[j+2]; d+=((w>>24)&255)*x[j+3];
                }
                y[o]=(a+b)+(c+d);
            }
        else if(v==3)
            for(int o=0;o<ROWS;o+=4)
            {
                double a=0,b=0,c=0,d=0; int b0=o*COLS, b1=b0+COLS, b2=b1+COLS, b3=b2+COLS;
                for(int j=0;j<COLS;j++)
                { double xj=x[j]; a+=qs.ByteAt(b0+j)*xj; b+=qs.ByteAt(b1+j)*xj; c+=qs.ByteAt(b2+j)*xj; d+=qs.ByteAt(b3+j)*xj; }
                y[o]=a; y[o+1]=b; y[o+2]=c; y[o+3]=d;
            }
        else if(v==4)
            for(int o=0;o<ROWS;o+=4)
            {
                double a0=0,a1=0,a2=0,a3=0; int s=COLS/4; int b0=o*s, b1=b0+s, b2=b1+s, b3=b2+s;
                for(int k=0;k<s;k++)
                {
                    int j=k*4; double x0=x[j], x1=x[j+1], x2=x[j+2], x3=x[j+3];
                    int w=qp[b0+k]; a0+=(w&255)*x0+((w>>8)&255)*x1+((w>>16)&255)*x2+((w>>24)&255)*x3;
                    w=qp[b1+k]; a1+=(w&255)*x0+((w>>8)&255)*x1+((w>>16)&255)*x2+((w>>24)&255)*x3;
                    w=qp[b2+k]; a2+=(w&255)*x0+((w>>8)&255)*x1+((w>>16)&255)*x2+((w>>24)&255)*x3;
                    w=qp[b3+k]; a3+=(w&255)*x0+((w>>8)&255)*x1+((w>>16)&255)*x2+((w>>24)&255)*x3;
                }
                y[o]=a0; y[o+1]=a1; y[o+2]=a2; y[o+3]=a3;
            }
        else if(v==5)
            for(int o=0;o<ROWS;o+=2)
            {
                double a0=0,a1=0; int s=COLS/4; int b0=o*s, b1=b0+s;
                for(int k=0;k<s;k++)
                {
                    int j=k*4; double x0=x[j], x1=x[j+1], x2=x[j+2], x3=x[j+3];
                    int w=qp[b0+k]; a0+=(w&255)*x0+((w>>8)&255)*x1+((w>>16)&255)*x2+((w>>24)&255)*x3;
                    w=qp[b1+k]; a1+=(w&255)*x0+((w>>8)&255)*x1+((w>>16)&255)*x2+((w>>24)&255)*x3;
                }
                y[o]=a0; y[o+1]=a1;
            }
        else if(v==6)
            for(int o=0;o<ROWS;o++)
            {
                double a=0,b=0,c=0,d=0; int base=o*COLS;
                for(int j=0;j<COLS;j+=4)
                { a+=qd[base+j]*x[j]; b+=qd[base+j+1]*x[j+1]; c+=qd[base+j+2]*x[j+2]; d+=qd[base+j+3]*x[j+3]; }
                y[o]=(a+b)+(c+d);
            }
        else if(v==7)
            for(int o=0;o<ROWS;o++)
            {
                double a=0,b=0,c=0,d=0; int base=o*COLS;
                for(int j=0;j<COLS;j+=8)
                {
                    int p=base+j;
                    a+=qs.ByteAt(p)*x[j]+qs.ByteAt(p+4)*x[j+4]; b+=qs.ByteAt(p+1)*x[j+1]+qs.ByteAt(p+5)*x[j+5];
                    c+=qs.ByteAt(p+2)*x[j+2]+qs.ByteAt(p+6)*x[j+6]; d+=qs.ByteAt(p+3)*x[j+3]+qs.ByteAt(p+7)*x[j+7];
                }
                y[o]=(a+b)+(c+d);
            }
    }
}
