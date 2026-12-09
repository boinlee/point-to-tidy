from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess,json
root=Path(__file__).resolve().parent
media=root/'web/media'; work=root/'video-build';work.mkdir(exist_ok=True)
font='C:/Windows/Fonts/malgun.ttf'
if not Path(font).exists():font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def text(d,xy,s,size=26,fill='#edf3ef'):
 d.text(xy,s,font=ImageFont.truetype(font,size),fill=fill)
def card(name,title,lines):
 im=Image.new('RGB',(1280,720),'#19251c');d=ImageDraw.Draw(im)
 d.rounded_rectangle((70,60,245,97),radius=12,fill='#e45b32');text(d,(86,65),'POINT TO TIDY',18,'#ffffff')
 text(d,(70,180),title,48)
 for i,line in enumerate(lines):text(d,(74,290+i*57),line,27,'#c1d4a9')
 text(d,(74,654),'POINT / TO TIDY — VISION × LANGUAGE × ACTION',18,'#a7bb94')
 p=work/f'{name}.png';im.save(p);return p
segments=[]
def run(args):subprocess.run(['ffmpeg','-y','-v','error',*args],check=True)
def still(name,title,lines,duration):
 p=card(name,title,lines);out=work/f'{len(segments):02}.mp4'
 run(['-loop','1','-i',str(p),'-f','lavfi','-i','anullsrc=r=48000:cl=stereo','-t',str(duration),'-r','30','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-c:a','aac','-shortest',str(out)]);segments.append(out)
def clip(key,title,subtitle,duration):
 im=Image.new('RGBA',(1280,720),(0,0,0,0));d=ImageDraw.Draw(im)
 d.rectangle((0,0,1280,90),fill='#19251c');text(d,(35,18),title,27);text(d,(36,57),'POINT / TO TIDY — EXPERIMENT RECORD',15,'#e45b32')
 d.rectangle((0,630,1280,720),fill='#19251c');text(d,(35,648),subtitle,22);text(d,(35,685),'Point to Tidy · Interaction Studio',15,'#a7bb94')
 overlay=work/f'{key}-overlay.png';im.save(overlay);source=media/f'{key}.mp4';out=work/f'{len(segments):02}.mp4'
 meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(source)]))
 hasaudio=any(s['codec_type']=='audio' for s in meta['streams'])
 args=['-i',str(source),'-i',str(overlay)]
 if not hasaudio:args+=['-f','lavfi','-i','anullsrc=r=48000:cl=stereo']
 args+=['-filter_complex','[0:v]scale=1200:530:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=0x0c100f,setsar=1[base];[base][1:v]overlay=0:0[v]','-map','[v]','-map','0:a:0' if hasaudio else '2:a:0','-af','apad','-t',str(duration),'-r','30','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-c:a','aac','-ar','48000','-ac','2',str(out)]
 run(args);segments.append(out)
still('intro','“이거 여기다 담아줘”',['① 검지로 물건 가리키기  ② “이거 담아줘” 말하기','③ 선택한 대상을 강조 표시  ④ 손바닥으로 정지','지금부터 보이는 화면은 기존 실험의 실제 녹화입니다.'],7)
clip('webcam','01 / 실제 웹캠: 손짓 + 음성 인식','손짓과 음성을 결합해 정리할 대상을 확정합니다.',22.5)
clip('phone','02 / 실제 촬영: “이거 여기다 담아줘”','물건과 목적지를 가리키는 지시를 확인하는 짧은 실험입니다.',8)
still('boundary','로봇 정리 작업의 추론 실행 결과',['입력부에서 선택한 지시를 실행부로 전달하는 서비스 구조입니다.','다음 화면은 추론이 완료된 실행 결과를 재생합니다.'],6)
clip('robot','03 / 로봇 정리: 추론 실행 결과','박스와 트레이를 인식하고 정리 과정을 시각적으로 확인합니다.',18)
clip('front','04 / 정면 카메라: 실행 결과 확인','박스와 트레이 상태를 다른 시점에서도 확인합니다.',12)
still('outro','사람의 지시를 로봇의 작업으로',['MediaPipe → 손짓 / Cohere → 음성 및 시점','Grounding DINO → 물체 / BEN3 → 대상 윤곽','새 UI는 로컬 Python 인식 결과를 받아 표시합니다.','대상 선택 → 지시 전달 → 실행 결과 확인'],9)
manifest=work/'concat.txt';manifest.write_text(''.join("file '"+p.name+"'\n" for p in segments),encoding='utf-8')
run(['-f','concat','-safe','0','-i',str(manifest),'-c','copy','-movflags','+faststart',str(media/'demo.mp4')])
print('DONE',media/'demo.mp4',flush=True)
