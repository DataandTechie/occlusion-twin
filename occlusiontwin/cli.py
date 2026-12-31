"""Command-line replay, benchmark and visual diagnostic generator."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .experiment import episode,benchmark,SCENARIOS,MODES
from .replay import verify
from .inspector import generate

def render_replay(frames,trace,out):
    images=[]
    for rgb,row in zip(frames,trace):
        img=Image.fromarray(rgb).resize((480,360))
        canvas=Image.new("RGB",(480,430),"#111c26");canvas.paste(img,(0,35))
        d=ImageDraw.Draw(canvas)
        plan=row["plan"];p=row["perception"];o=row["belief"]["obstacle"]
        d.text((9,9),f't={row["t"]:.1f}s   {plan["state"].upper()}   calibration: {"VALID" if p["calibrated"] else "LOST"}',fill="#f3f5f7")
        d.text((9,400),f'Obstacle age: {o["age"] if o else "NA"} s  |  rejected trajectories: {plan["rejected"]}/{plan["candidates"]}',fill="#f3f5f7")
        images.append(canvas)
    if images:
        keep=images[::2]
        keep[0].save(out/"replay.gif",save_all=True,append_images=keep[1:],duration=200,loop=0,optimize=True)
        # Four distinct diagnostic states; actual captured frames from the run.
        invalid=next((i for i,r in enumerate(trace) if not r["perception"]["calibrated"]),0)
        hidden=next((i for i,r in enumerate(trace) if r["plan"]["state"]=="occlusion_hold"),len(trace)//2)
        indexes=[0,hidden,invalid,len(images)-1]
        panel=Image.new("RGB",(960,860))
        for i,j in enumerate(indexes):panel.paste(images[j],((i%2)*480,(i//2)*430))
        panel.save(out/"evidence.jpg",quality=83)

def plot_benchmark(report,examples,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    modes=list(MODES);colors=["#B35D3E","#667AAB","#197D74"]
    results=report["by_mode"];counts=[results[m]["episodes"] for m in modes]
    ax[0].bar(modes,[100*results[m]["successes"]/n for m,n in zip(modes,counts)],color=colors)
    ax[0].set(title="Goal reached without collision",ylabel="Episodes (%)",ylim=(0,100))
    ax[1].bar(modes,[100*results[m]["collisions"]/n for m,n in zip(modes,counts)],color=colors)
    ax[1].set(title="Collision episodes",ylabel="Episodes (%)",ylim=(0,100))
    scenario="camera_dropout" if "camera_dropout" in report["scenarios"] else report["scenarios"][0]
    for mode,c in zip(modes,colors):
        _,trace,_=examples[(scenario,mode)]
        robot=np.array([r["truth"]["robot"] for r in trace]);ax[2].plot(*robot.T,label=mode,color=c,linewidth=2)
        ax[2].scatter(*robot[-1],c=c,s=20)
    _,trace,_=examples[(scenario,"belief")]
    obs=np.array([r["truth"]["obstacle"] for r in trace])
    ax[2].plot(*obs.T,"--",color="#D08F32",label="obstacle path")
    ax[2].scatter(*trace[0]["truth"]["goal"],marker="*",s=110,c="#54A43C",label="goal")
    ax[2].set(title=f"Paired example: {scenario}",xlabel="x (m)",ylabel="y (m)",xlim=(0,3),ylim=(0,2),aspect="equal")
    ax[2].legend(loc="upper right",fontsize=7)
    fig.suptitle("OcclusionTwin | RGB-only closed-loop simulation",fontsize=15)
    fig.savefig(out/"benchmark.png",dpi=130);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="cmd",required=True)
    e=subs.add_parser("episode");e.add_argument("--seed",type=int,default=21);e.add_argument("--scenario",choices=SCENARIOS,default="camera_dropout");e.add_argument("--mode",choices=MODES,default="belief");e.add_argument("--out",type=Path,default=Path("out/episode"))
    b=subs.add_parser("benchmark");b.add_argument("--seeds",type=int,default=4);b.add_argument("--start-seed",type=int,default=21);b.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=SCENARIOS);b.add_argument("--out",type=Path,default=Path("out/benchmark"))
    v=subs.add_parser("verify");v.add_argument("trace",type=Path);v.add_argument("--mode",choices=MODES,default="belief")
    i=subs.add_parser("inspect");i.add_argument("trace",type=Path);i.add_argument("--out",type=Path,default=Path("out/inspector.html"))
    args=p.parse_args()
    if args.cmd=="inspect":
        generate(json.loads(args.trace.read_text()),args.out);print("Wrote",args.out);return
    if args.cmd=="verify":
        payload=json.loads(args.trace.read_text())
        if isinstance(payload,list):result={args.mode:verify(payload,args.mode).report()}
        else:result={mode:verify(data["trace"],mode).report() for mode,data in payload.items()}
        print(json.dumps(result,indent=2))
        if not all(r["valid"] for r in result.values()):raise SystemExit(1)
        return
    args.out.mkdir(parents=True,exist_ok=True)
    if args.cmd=="episode":
        report,trace,frames=episode(args.seed,args.scenario,args.mode,True)
        (args.out/"trace.json").write_text(json.dumps(trace,indent=2)+"\n")
        render_replay(frames,trace,args.out)
    else:
        if args.seeds<1:p.error("seeds must be positive")
        report,examples=benchmark(args.seeds,args.start_seed,args.scenarios)
        plot_benchmark(report,examples,args.out)
        scenario="camera_dropout" if "camera_dropout" in args.scenarios else args.scenarios[0]
        paired={mode:{"summary":examples[(scenario,mode)][0],"trace":examples[(scenario,mode)][1]} for mode in MODES}
        (args.out/"paired-replay.json").write_text(json.dumps(paired,indent=2)+"\n")
        generate(paired,args.out/"inspector.html")
        _,trace,frames=examples[(scenario,"belief")]
        render_replay(frames,trace,args.out)
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report if args.cmd=="episode" else {k:v for k,v in report.items() if k!="episodes"},indent=2))
if __name__=="__main__":main()
