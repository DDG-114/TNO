"""用全片剪辑谱及 GM 音源渲染，不复用短片成品音轨。"""
import json, sys, subprocess, tempfile
from pathlib import Path
import imageio_ffmpeg
from tinysoundfont import Synth

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'突出部战局修订稿/制作工程'))
import 剪辑配乐 as score

def main(sf,out):
    clock=score.bulletin_times(score.HERE/'剪辑表.tsv')
    music=score.reorchestrate(json.loads(score.NOTES.read_text()),score.score_phrases(clock))
    rate=44100; sy=Synth(gain=-5,samplerate=rate);bank=sy.sfload(str(sf))
    for ch,ins in enumerate(music['instruments']):
        perc=ins.get('percussion',False)
        sy.program_select(ch,bank,128 if perc else 0,0 if perc else ins['program'],is_drums=perc)
        sy.control_change(ch,10,round(64+60*ins['pan']))
        sy.control_change(ch,7,min(127,round(112*ins['gain']**.5)))
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        dest=Path(t)/'score.m4a';cmd=[ff,'-v','error','-f','f32le','-ar',str(rate),'-ac','2','-i','pipe:0','-af','highpass=f=28,loudnorm=I=-19:TP=-1.8:LRA=14,afade=t=in:d=0.35,afade=t=out:st=897.6:d=2.4','-ar','48000','-c:a','aac','-b:a','160k',str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
            pos=0
            def emit(end):
                nonlocal pos
                while pos<end:
                    n=min(8192,end-pos);p.stdin.write(sy.generate_simple(n));pos+=n
            for ev in music['events']:
                emit(min(rate*900,round(ev['time']*rate)));ch,key,vel=ev['track'],ev['key'],ev['velocity']
                if vel:sy.noteon(ch,key,vel)
                else:sy.noteoff(ch,key)
            emit(900*rate);p.stdin.close()
            if p.wait():raise RuntimeError('配乐合成失败')
        dest.rename(out)
    print('15-minute score:',out,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]).resolve())
