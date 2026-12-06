"""Apply the EVENTS editorial header without rebuilding the film."""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont

X,Y,W,H=1498,26,168,50
INK=(185,238,221)
FF=imageio_ffmpeg.get_ffmpeg_exe()

@lru_cache(maxsize=8)
def heading_patch(font, background):
    image = Image.new('RGB', (W,H), background)
    face = ImageFont.truetype(str(font),36)
    ImageDraw.Draw(image).text((1501-X,32-Y),'EVENTS',font=face,fill=INK,anchor='lt')
    return image

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('font',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    # Recover the actual background sample from the encoded header. The
    # accent tick and panel frame sit outside the replacement rectangle.
    sample=subprocess.check_output([FF,'-v','error','-ss','85','-i',str(a.source),'-map','0:v','-frames:v','1',
        '-vf','crop=2:2:1730:46,scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24',
        '-f','rawvideo','pipe:1'])
    background=tuple(sample[:3])
    patch=heading_patch(a.font,background)
    with TemporaryDirectory(dir=a.output.resolve().parent) as tmp:
        icon=Path(tmp)/'heading.png';video=Path(tmp)/'events.mp4'
        patch.save(icon)
        graph=(f'[1:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[heading];'
               f'[0:v][heading]overlay={X}:{Y}:eof_action=repeat[v]')
        subprocess.run([FF,'-hide_banner','-loglevel','error','-nostdin','-stats','-i',str(a.source),'-i',str(icon),
                        '-filter_complex',graph,'-map','[v]','-map','0:a:0','-map_chapters','0',
                        '-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','16','-b:v','0',
                        '-g','120','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',
                        '-c:a','copy','-movflags','+faststart',str(video)],check=True)
        video.rename(a.output)
    print(a.output.resolve(),flush=True)

if __name__=='__main__':main()
