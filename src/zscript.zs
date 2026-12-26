version "4.14"
#include "engine.zs"
#include "tok.zs"

// Console front end and scheduler. Inference runs in short slices on UI ticks and
// rendered frames, so the game keeps playing while the model thinks.
//   moe_prompt "text"      (byte tokenizer, tiny test model only)
//   moe_prompt_ids "1 2 3"  (token ids, any model)
//   moe                     start,  moe_cancel  stop

class MoeRunner : StaticEventHandler
{
    ui MoeEngine model;
    ui Array<int> pids;
    ui MoeTok tok;
    ui Array<int> outIds;
    ui int mode, position, generated, maxTokens;
    ui bool autoChecked, debug;
    ui double started, prefillStarted, lastReport, maxSlice, firstTokenAt, maxInferSlice;
    ui string reply, promptText;
    ui double doneAt;

    override void ConsoleProcess(ConsoleEvent e)
    {
        if(e.Name ~== "moe") Start();
        else if(e.Name ~== "moe_toktest") TokTest();
        else if(e.Name ~== "moe_stoptest") StopTest();
        else if(e.Name ~== "moe_cancel" && mode!=0) { mode=0; Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_CANCELLED"); }
    }

    // encode every test string from tok/tests.txt and print the ids, to compare with Hugging Face
    ui void TokTest()
    {
        if(tok==null) tok=MoeTok.Create();
        int lump=Wads.CheckNumForFullName("tok/tests.txt");
        if(tok==null || lump<0) { Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR tokenizer test lumps missing"); return; }
        Array<string> cases;
        Wads.ReadLump(lump).Split(cases,String.Format("%c",1),TOK_KEEPEMPTY);
        double t0=MSTimeF();
        for(int c=0;c<cases.Size();c++)
        {
            tok.Encode(cases[c]);
            string line=String.Format("MOE_TOKTEST %d",c);
            for(int i=0;i<tok.ids.Size();i++) line.AppendFormat(" %d",tok.ids[i]);
            Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"%s",line);
        }
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_TOKTEST_DONE %d strings in %.0f ms",cases.Size(),MSTimeF()-t0);
    }

    ui void StopTest()
    {
        reply="\nDoom is a 1993 game.  \n\n**Answer:** Doom is";
        bool cut=EndParagraph();
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_STOPTEST cut=%d reply=[%s]",cut,reply);
        reply="\n\nstill going";
        cut=EndParagraph();
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_STOPTEST2 cut=%d reply=[%s]",cut,reply);
        reply="";
    }

    ui bool ReadPrompt()
    {
        pids.Clear();
        string ids=CVar.GetCVar('moe_prompt_ids').GetString();
        if(ids.Length()>0)
        {
            Array<string> parts;
            ids.Split(parts," ",TOK_SKIPEMPTY);
            for(int i=0;i<parts.Size();i++) pids.Push(parts[i].ToInt());
        }
        else
        {
            string text=CVar.GetCVar('moe_prompt').GetString();
            if(model.nV==256)
            {
                // tiny test model: byte vocab
                pids.Push(model.nBOS);
                for(int i=0;i<int(text.Length());i++) pids.Push(text.ByteAt(i));
                return pids.Size()>0;
            }
            if(tok==null) tok=MoeTok.Create();
            if(tok==null) { Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR no tokenizer lumps (tok/*): load the -tok.pk3 or set moe_prompt_ids"); return false; }
            double t0=MSTimeF();
            tok.Encode(MoeTok.ChatPrompt(text,CVar.GetCVar('moe_think').GetBool()));
            string line="";
            for(int i=0;i<tok.ids.Size();i++) { pids.Push(tok.ids[i]); line.AppendFormat(" %d",tok.ids[i]); }
            Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_PROMPT_IDS%s",line);
            Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_TOKENIZE %d tokens in %.1f ms (inside Doom)",tok.ids.Size(),MSTimeF()-t0);
        }
        return pids.Size()>0;
    }

    ui void Start()
    {
        if(mode!=0) { Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE: busy, use moe_cancel first"); return; }
        debug=CVar.GetCVar('moe_debug').GetBool();
        started=MSTimeF();
        if(model==null)
        {
            model=new("MoeEngine");
            if(!model.Configure()) { model=null; Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR configure failed"); return; }
        }
        model.debug=debug;
        if(!ReadPrompt()) return;
        maxTokens=max(1,CVar.GetCVar('moe_max_tokens').GetInt());
        model.banned.Clear();
        Array<string> bans;
        CVar.GetCVar('moe_ban_ids').GetString().Split(bans," ",TOK_SKIPEMPTY);
        for(int i=0;i<bans.Size();i++) model.banned.Push(bans[i].ToInt());
        if(model.banned.Size()>0) Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_BAN %s",CVar.GetCVar('moe_ban_ids').GetString());
        reply=""; doneAt=0;
        promptText=CVar.GetCVar('moe_prompt_text').GetString();
        if(promptText.Length()==0) promptText=CVar.GetCVar('moe_prompt').GetString();
        generated=0; position=0; maxSlice=0; maxInferSlice=0; firstTokenAt=0; outIds.Clear();
        model.hits=0; model.misses=0; model.loadCalls=0; model.bytesRead=0; model.loadMs=0;
        lastReport=started;
        mode=1;
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE: %d prompt tokens, up to %d new tokens",pids.Size(),maxTokens);
    }

    override void UiTick()
    {
        if(!autoChecked && gamestate==GS_LEVEL)
        {
            autoChecked=true;
            Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"Doom MoE: moe_prompt \"your question\"; ask");
            if(CVar.GetCVar('moe_autotoktest').GetBool()) { TokTest(); StopTest(); }
            if(CVar.GetCVar('moe_autorun').GetBool()) Start();
        }
        RunSlice(clamp(CVar.GetCVar('moe_budget_ms').GetFloat(),0.5,1000.0));
    }

    override void RenderOverlay(RenderEvent e)
    {
        RunSlice(clamp(CVar.GetCVar('moe_budget_ms').GetFloat(),0.5,1000.0));
        if(model!=null && model.ready && CVar.GetCVar('moe_hud').GetBool()) DrawHud();
    }

    // ---- HUD: everything is laid out on a 640 x 480 virtual screen (record at 4:3) ----
    const VH = 480;
    // virtual width follows the window's shape: 640 for 4:3, 853 for 16:9, so the HUD sits at the real edges
    ui int ScreenVW() { return int(VH*Screen.GetWidth()/double(max(1,Screen.GetHeight()))+0.5); }

    const TS = 1.35;   // text is drawn on a 1.35x larger virtual screen, so it comes out smaller

    // prompt line: drawn on the plain 640x480 screen, so it is ~35% bigger than the rest
    ui void TxtBig(Font f, int col, double x, double y, string t)
    {
        Screen.DrawText(f,col,x,y,t,DTA_VirtualWidth,ScreenVW(),DTA_VirtualHeight,VH,DTA_KeepRatio,true);
    }

    ui void Txt(Font f, int col, double x, double y, string t)
    {
        Screen.DrawText(f,col,x*TS,y*TS,t,DTA_VirtualWidth,int(ScreenVW()*TS),DTA_VirtualHeight,int(VH*TS),DTA_KeepRatio,true);
    }

    ui void Box(double x, double y, double w, double h, Color c)
    {
        double sx=Screen.GetWidth()/double(ScreenVW()), sy=Screen.GetHeight()/double(VH);
        Screen.Clear(int(x*sx),int(y*sy),int((x+w)*sx),int((y+h)*sy),c);
    }

    ui void Shade(double x, double y, double w, double h, double amount)
    {
        double sx=Screen.GetWidth()/double(ScreenVW()), sy=Screen.GetHeight()/double(VH);
        Screen.Dim(Color(0,0,0),amount,int(x*sx),int(y*sy),int(w*sx),int(h*sy));
    }

    ui void DrawHud()
    {
        Font f=NewSmallFont;
        let m=model;
        double lh=f.GetHeight()/TS+1;
        double px=ScreenVW()-268, py=6, pw=262;
        Shade(px-6,py-2,pw+10,py+3*lh+4+lh+1+(m.nL-m.nDENSE)*min(7.0,160.0/(m.nL-m.nDENSE))+4+lh+6+6*lh+4,0.78);
        Txt(f,Font.CR_GOLD,px,py,"LFM2.5-8B-A1B in ZScript");
        double totalGb=(m.residentBytes+double(m.expertBytes)*(m.nL-m.nDENSE)*m.nE)/1073741824.0;
        Txt(f,Font.CR_GRAY,px,py+lh,String.Format("%.1f GB weights, experts streamed",totalGb));
        Txt(f,Font.CR_GRAY,px,py+2*lh,String.Format("from the pk3 into a %.1f GB cache",m.slots.Size()*m.expertBytes/1073741824.0));

        // expert grid: one row per MoE layer, one cell per expert
        int rows=m.nL-m.nDENSE;
        double gx=px, gy=py+3*lh+4, cw=pw/double(m.nE), ch=min(7.0,160.0/rows);
        Txt(f,Font.CR_WHITE,gx,gy,String.Format("%d layers x %d experts, top %d",rows,m.nE,m.nK));
        gy+=lh+1;
        for(int r=0;r<rows;r++)
        {
            int l=r+m.nDENSE;
            for(int e=0;e<m.nE;e++)
            {
                int k=l*m.nE+e;
                Color c=Color(255,38,38,38);
                if(m.slotOf[k]>=0) c=Color(255,95,95,95);
                if(m.mark[k]==2) c=Color(255,29,190,120);
                else if(m.mark[k]==3) c=Color(255,235,95,50);
                Box(gx+e*cw,gy+r*ch,cw-1,ch-1,c);
            }
        }
        gy+=rows*ch+4;
        Box(gx,gy+2,6,6,Color(255,29,190,120)); Txt(f,Font.CR_GRAY,gx+9,gy,"hit (RAM)");
        Box(gx+80,gy+2,6,6,Color(255,235,95,50)); Txt(f,Font.CR_GRAY,gx+89,gy,"miss (pk3)");
        Box(gx+164,gy+2,6,6,Color(255,95,95,95)); Txt(f,Font.CR_GRAY,gx+173,gy,"cached");

        // stats
        double sy=gy+lh+6;
        int total=m.hits+m.misses;
        string phase=mode==1 ? "loading weights" : (mode==2 ? (position<pids.Size()-1 ? String.Format("reading prompt %d/%d",position+1,pids.Size()) : String.Format("writing token %d",generated+1)) : "done");
        Txt(f,Font.CR_WHITE,px,sy,String.Format("%s, layer %d/%d",phase,min(m.layer+1,m.nL),m.nL));
        Txt(f,Font.CR_GREEN,px,sy+lh,String.Format("hit rate %.0f%%  (%d hits, %d misses)",total>0 ? 100.0*m.hits/total : 0.0,m.hits,m.misses));
        Txt(f,Font.CR_ORANGE,px,sy+2*lh,String.Format("read from pk3: %.2f GB",m.bytesRead/1073741824.0));
        Txt(f,Font.CR_GRAY,px,sy+3*lh,String.Format("cache: %d of %d experts",m.CachedCount(),m.slots.Size()));
        double el=((doneAt>0 ? doneAt : MSTimeF())-started)/1000.0;
        Txt(f,Font.CR_GRAY,px,sy+5*lh,String.Format("real time %d:%02d (video may be sped up)",int(el)/60,int(el)%60));
        double now=doneAt>0 ? doneAt : MSTimeF();
        if(generated>1) Txt(f,Font.CR_WHITE,px,sy+4*lh,String.Format("speed: %.1f tokens/min",(generated-1)*60000.0/max(1.0,now-firstTokenAt)));
        else if(mode==2 && position>0) Txt(f,Font.CR_WHITE,px,sy+4*lh,String.Format("prompt: %.1f s/token",(now-prefillStarted)/1000.0/position));

        // prompt and answer, bottom left over the game
        // full width under the panel; kept above Doom's status bar when it is shown
        double tx=8, tw=ScreenVW()-16;
        double bottom=VH-6;
        if(CVar.GetCVar('screenblocks').GetInt()<=10) bottom=VH-80;
        string body=reply.Length()>0 ? reply : (mode==2 ? "..." : "");
        let lines=f.BreakLines(body,int(tw*TS));
        int n=min(lines.Count(),5);
        double big=f.GetHeight()+2;
        double th=big+6+n*lh;
        Shade(tx-4,bottom-th,tw+8,th+2,0.78);
        TxtBig(f,Font.CR_GOLD,tx,bottom-th+3,"Prompt: "..promptText);
        for(int i=0;i<n;i++) Txt(f,Font.CR_WHITE,tx,bottom-th+3+big+i*lh,lines.StringAt(lines.Count()-n+i));
    }

    ui void RunSlice(double budget)
    {
        if(mode==0) return;
        int startMode=mode;
        double t=MSTimeF();
        while(mode!=0 && MSTimeF()-t<budget)
        {
            if(model.error) { mode=0; Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ERROR stopped"); break; }
            if(mode==1)
            {
                if(model.LoadStep())
                {
                    Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_LOADED resident weights in %.0f ms",MSTimeF()-started);
                    prefillStarted=MSTimeF();
                    model.Reset();
                    model.StartToken(pids[0],0,pids.Size()==1);
                    mode=2;
                }
            }
            else if(model.Step())
            {
                if(debug && model.traceLine.Length()>0) Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_ROUTE %d%s",model.pos,model.traceLine);
                if(position<pids.Size()-1)
                {
                    position++;
                    model.StartToken(pids[position],position,position==pids.Size()-1);
                }
                else
                {
                    int id=model.nextId;
                    if(generated==0) firstTokenAt=MSTimeF();
                    Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_TOK %d %d %.17g",generated,id,model.nextValue);
                    outIds.Push(id);
                    bool endNow=IsStopId(id);
                    if(!endNow) reply=reply..model.Decode(id);
                    generated++;
                    if(!endNow && CVar.GetCVar('moe_stop_para').GetBool() && EndParagraph()) endNow=true;
                    if(endNow || generated>=maxTokens) Finish();
                    else { position++; model.StartToken(id,position,true); }
                }
            }
        }
        double el=MSTimeF()-t;
        maxSlice=max(maxSlice,el);
        if(startMode==2) maxInferSlice=max(maxInferSlice,el);
        if(mode!=0 && MSTimeF()-lastReport>=5000)
        {
            Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE: token %d/%d, layer %d, hits %d misses %d",position+1,pids.Size()+maxTokens,model.layer,model.hits,model.misses);
            lastReport=MSTimeF();
        }
    }

    // end-of-turn tokens: the model's EOS plus moe_stop_ids (default <|endoftext|> <|im_end|>)
    ui bool IsStopId(int id)
    {
        if(id==model.nEOS) return true;
        Array<string> ss;
        CVar.GetCVar('moe_stop_ids').GetString().Split(ss," ",TOK_SKIPEMPTY);
        for(int i=0;i<ss.Size();i++) if(ss[i].ToInt()==id) return true;
        return false;
    }

    // LFM2.5 often skips <|im_end|> and starts a new block ("**Answer:** ...") after its answer.
    // A blank line after some text ends the reply; the text after it is dropped.
    ui bool EndParagraph()
    {
        int n=reply.Length(), start=0;
        while(start<n)
        {
            int c=reply.ByteAt(start);
            if(c!=10 && c!=13 && c!=32 && c!=9) break;
            start++;
        }
        if(start>=n) return false;
        int at=reply.IndexOf("\n\n",start);
        if(at<0) return false;
        while(at>start && (reply.ByteAt(at-1)==32 || reply.ByteAt(at-1)==9)) at--;
        reply=reply.Mid(start,at-start);
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_STOP blank line after the answer");
        return true;
    }

    ui void Finish()
    {
        mode=0;
        doneAt=MSTimeF();
        if(model.HasVocab()) Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_TEXT %s",reply);
        double now=MSTimeF();
        string ids="";
        for(int i=0;i<outIds.Size();i++) ids=ids..String.Format("%d ",outIds[i]);
        int total=model.hits+model.misses;
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_DONE ids=%s",ids);
        if(model.prof.Size()==8)
            Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_PROFILE_MS misc=%.0f conv=%.0f attn=%.0f dense=%.0f router=%.0f expert_load=%.0f expert_mv=%.0f logits=%.0f",
                model.prof[0],model.prof[1],model.prof[2],model.prof[3],model.prof[4],model.prof[5],model.prof[6],model.prof[7]);
        Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE_STATS tokens=%d prompt=%d total_ms=%.0f prefill_ms=%.0f decode_ms=%.0f hits=%d misses=%d hit_rate=%.3f expert_loads=%d read_mb=%.1f load_ms=%.0f max_slice_ms=%.2f max_infer_slice_ms=%.2f",
            generated,pids.Size(),now-started,firstTokenAt-prefillStarted,now-firstTokenAt,model.hits,model.misses,
            total>0 ? double(model.hits)/total : 0.0,model.loadCalls,model.bytesRead/1048576.0,model.loadMs,maxSlice,maxInferSlice);
        if(model.nV==256)
        {
            string text="";
            for(int i=0;i<outIds.Size();i++) if(outIds[i]>=32 && outIds[i]<127) text=text..String.Format("%c",outIds[i]); else text=text.."?";
            Console.PrintfEx(PRINT_HIGH|PRINT_NONOTIFY,"MOE: %s",text);
        }
    }
}


// Walks the player around the map while the model runs, so the video shows a live game.
// Simple wall-avoiding wander: look ahead, and when a wall is close (or we are stuck) turn
// toward the direction with the most free space.
class MoeWalker : EventHandler
{
    double targetAngle;
    bool turning;
    vector2 lastPos;
    int stuckTics, wanderTics;

    double FreeDist(Actor pl, double ang)
    {
        FLineTraceData d;
        if(pl.LineTrace(ang,1024,0,TRF_THRUACTORS,pl.height*0.5,data:d)) return d.Distance;
        return 1024;
    }

    void PickDirection(Actor pl, bool avoidBack)
    {
        double best=-1, bestAng=pl.angle;
        for(int i=0;i<12;i++)
        {
            double a=pl.angle+i*30;
            if(avoidBack && i>=5 && i<=7) continue;
            double dist=FreeDist(pl,a)+Random(0,96);
            if(dist>best){ best=dist; bestAng=a; }
        }
        targetAngle=bestAng;
        turning=true;
    }

    override void WorldTick()
    {
        if(!CVar.GetCVar('moe_walk').GetBool()) return;
        let p=players[consoleplayer];
        let pl=p.mo;
        if(pl==null || pl.health<=0) return;
        p.cheats|=CF_GODMODE|CF_NOTARGET;

        if(turning)
        {
            double diff=Actor.DeltaAngle(pl.angle,targetAngle);
            if(abs(diff)<=1.5){ pl.A_SetAngle(targetAngle); turning=false; }
            else pl.A_SetAngle(pl.angle+clamp(diff,-1.5,1.5));
            pl.A_ChangeVelocity(1.5,0,pl.vel.z,CVF_RELATIVE|CVF_REPLACE);
            return;
        }

        if(FreeDist(pl,pl.angle)<96) PickDirection(pl,true);

        // stuck on a ledge or a thing: turn away
        if((pl.pos.xy-lastPos).Length()<0.5) stuckTics++; else stuckTics=0;
        lastPos=pl.pos.xy;
        if(stuckTics>20){ stuckTics=0; PickDirection(pl,false); }

        // now and then pick a new heading, so it explores instead of pacing one corridor
        if(++wanderTics>35*10){ wanderTics=0; PickDirection(pl,false); }

        pl.A_ChangeVelocity(CVar.GetCVar('moe_walk_speed').GetFloat(),0,pl.vel.z,CVF_RELATIVE|CVF_REPLACE);
    }
}
