"""A continuous instrumental score for the 480 second film, with its own orchestration."""
import collections
import json
import math
from pathlib import Path
import random

here = Path(__file__).resolve().parent
randomizer = random.Random(197508)
source = json.loads((here / 'instruments-and-themes.json').read_text())
melodies = source['melodies']
voices = source['voices']
notes = collections.defaultdict(list)

def note(tr, p, when, length, vel):
    if p is None:
        return
    t = max(0, when + randomizer.uniform(-.008,.008))
    finish = min(479.68, t + length)
    if finish > t:
        notes[tr,int(p)].append((round(t,5),round(finish,5),max(18,min(108,round(vel+randomizer.randint(-2,2))))))

def line(track, tune, t, q, vel, trans=0, tail=.90):
    for i,(p,beats) in enumerate(tune):
        if p is not None:
            note(track,p+trans,t,beats*q*tail,vel+2.5*math.sin(i*.77))
        t+=beats*q
    return t

boat_call = [(53,.5),(50,.5),(55,1),(50,1),(None,1)]
boat_reply = [(53,1),(58,1),(57,.75),(58,.125),(57,.125),(55,1)]
boat = boat_call*2 + boat_reply + boat_call
march = [(p-7 if p is not None else None,l) for p,l in melodies['pokrass']]
hymn = [(p+2 if p is not None else None,l) for p,l in melodies['refrain']]
verse = [(p+2 if p is not None else None,l) for p,l in melodies['verse_open']]
closing = [(p+2 if p is not None else None,l) for p,l in melodies['closing']]
# Separate motifs for dispatches, interruptions in communication and the settlement.
wire = [(62,1.5),(65,.5),(64,1),(57,1),(60,1.5),(58,.5),(57,1),(None,1)]
signal = [(57,.75),(62,.25),(65,1),(64,.5),(62,.5),(57,1),(58,1),(62,1),(57,1.5),(None,.5)]
descent = [(69,2),(67,1),(65,1),(64,1.5),(62,.5),(60,1),(57,1)]
parley = [(62,2),(64,.5),(66,1.5),(69,2),(67,1),(66,1),(64,2),(62,2),(57,3),(None,1)]
fanfare = [(62,1.5),(69,.5),(74,1),(73,1),(71,1),(69,1),(66,1),(None,1)]
chords = {
    'd':(38,(50,57,65)), 'D':(38,(50,57,66)), 'V':(33,(49,55,64)),
    'g':(43,(50,55,58)), 'G':(43,(50,59,67)), 'B':(34,(50,58,65)),
    'F':(41,(53,57,65)), 'C':(36,(52,55,60)), 'b':(35,(50,54,59)), 
    'e':(40,(52,59,67)), 'E':(40,(52,56,62)), 's':(33,(50,57,65)), 
    'a':(33,(52,57,60)), 'u':(38,(50,57,64)), 'o':(34,(53,58,64)),
}
# Each row has a separate meter speed and texture; rests remain in the melody.
sections = [
    (0,24,6,'night','ddBgsV',49,52),
    (24,52,9,'wire','ddgVdBgVV',51,65),
    (52,86,14,'march','dVgsdVdsBFCgVV',62,72),
    (86,108,8,'train','BgdVBgsV',59,67),
    (108,130,9,'drive','ddgVdBCVV',64,75),
    (130,154,10,'march','dVgsdVdsVV',72,79),
    (154,178,8,'bell','DGGVDbeV',60,62),
    (178,200,8,'wire','DbGVDgBV',54,63),
    (200,226,8,'river','ddBgddgV',63,57),
    (226,246,7,'train','dBoVgsV',58,66),
    (246,263,5,'river','BgsVu',62,49),
    (263,282,5,'pocket','uuBsu',49,43),
    (282,312,8,'answer','dBgVdBsV',48,63),
    (312,324,4,'wire','dgBV',55,65),
    (324,340,6,'drive','dBgVeV',64,80),
    (340,386,16,'anthem','DDGGVVDDDVDbEVVVD DGGVVDDGGDeVVDD'.replace(' ',''),71,81),
    (386,402,6,'arrival','DGDbGV',70,74),
    (402,414,4,'bell','DbGV',61,54),
    (414,432,5,'table','uGbeV',52,46),
    (432,455,6,'peace','DGbGeD',52,58),
    (455,480,6,'close','DGbuDD',52,39),
]

def bed(t,q,token,style,i,count,level):
    bass, chord = chords[token]
    pace = style in ('march','drive','train','anthem','arrival')
    interior = style in ('table','pocket','night','close')
    # Slow bows and occasional contrary-moving arpeggios underpin both halves.
    note(0,bass,t, q*(2.65 if pace else 3.82),level+1)
    if pace:
        note(0,bass+7,t+2*q,1.15*q,level-1)
    for n,p in enumerate(chord):
        if style in ('pocket','table') and n==1: continue
        note(2,p,t+.043+n*.015, q*(3.48 if pace else 3.95),level-11-(n==2)*2)
    if interior:
        note(5,chord[(i+1)%3]+12,t+q*(1.50 if i%2 else .50),q*1.37,level-3)
        if style not in ('pocket','table') and i%3!=0:
            note(10,chord[0]+12,t+q*2.75,q*1.06,level-3)
    elif pace:
        pattern = [0,2,1,2] if i%2==0 else [1,2,0,1]
        subdivisions = 8 if style in ('train','drive') else 4
        for j in range(subdivisions):
            note(1,chord[pattern[j%4] % 3]+(12 if style=='drive' and j%4==3 else 0),
                 t+(j*4/subdivisions)*q,q*(.26 if subdivisions==8 else .50),
                 level-3-(j%2)*6)
        note(7,bass+12,t+.034,q*1.2,level-1)
        if i%2==1: note(7,bass+19,t+3*q,.6*q,level-8)
        for beat in (1,3):
            note(11,38,t+q*beat,.14,level-13+(style in ('drive','march'))*4)
        if i%4 in (2,3) and style in ('train','drive','march'):
            for beat in (3.50,3.75):
                note(11,38,t+q*beat,.07,level-23)
        if style in ('drive','arrival','anthem'):
            note(9,chord[1],t+.028, q*(2.76 if i%2==0 else 1.73),level-12)
        if style in ('arrival','march') and i in (0,count-2):
            note(11,49,t+.033,.83,level-20)
    else:
        if style in ('wire','bell'):
            for j,p in enumerate((chord[0],chord[2],chord[1])):
                note(5,p+12,t+q*(.2+j*1.2),q*1.20,level-6+j)
        if style in ('river','answer','peace'):
            note(5,chord[(i+1)%3]+12,t+q*.47,1.03*q,level-7)
            note(4,bass+12,t+q*2.55,q*1.22,level-8)
        if style in ('wire','answer') and i>count//2:
            note(1,chord[1],t+q, .51*q,level-10)
            note(1,chord[0],t+3*q, .58*q,level-12)
        if style=='bell' and i in (0,3,6):
            note(10,chord[1]+12,t+.024,2.5*q,level+4)

def score_section(start,stop,count,style,palette,lvl,end_lvl):
    q=(stop-start)/(4*count)
    if style=='anthem':
        # The printed tune has a one-beat pickup, then two-beat harmonic changes.
        q=(stop-start)/sum(x[1] for x in hymn)
        line(3,hymn,start,q,88,0,.98)
        line(1,hymn,start+.022,q,74,0,.94)
        line(4,hymn,start+.018,q,59,-12,.89)
        second = next(i for i in range(8,len(hymn)) if hymn[i][0]==78 and hymn[i][1]==.75)
        line(8,hymn[second:],start+sum(x[1] for x in hymn[:second])*q+.026,q,71,0,.91)
        for i,token in enumerate(palette):
            when=start+(1+2*i)*q
            if when>stop-.2: break
            bass,chord=chords[token]
            scale=64+6*math.sin(math.pi*i/32)+i/9
            note(0,bass,when,1.93*q,scale+6)
            for j,p in enumerate(chord): note(2,p,when+j*.014,1.88*q,scale-6)
            note(5,chord[0]+12,when,.78*q,scale-5)
            note(9,chord[1],when+.026,1.73*q,scale-9)
            note(7,bass+12,when,.91*q,scale-4+(i%4==0)*7)
            note(11,38,when+q,.12,scale-15)
            if i in (0,8,16,24,30): note(11,49,when+.014,.85,scale-17)
        return
    for i in range(count):
        level=lvl+(end_lvl-lvl)*(i/(max(1,count-1)))+2.3*math.sin(math.pi*i/3)
        bed(start+i*4*q,q,palette[i],style,i,count,level)
    def tell(track,melody,bar,velocity,trans=0,speed=1,tail=.90):
        at=start+bar*4*q
        elapsed=sum(l for _,l in melody)*q*speed
        if at+elapsed>stop+q*.05:
            raise ValueError((start,bar,elapsed,stop))
        line(track,melody,at,q*speed,velocity,trans,tail)
    if start==0:
        tell(13,wire,.25,58); tell(12,wire,2.65,62,-12)
        tell(6,march[:5],5.0,59,0,.9)
    elif start==24:
        tell(6,march[:21],0,69); tell(4,wire,4,60,-12); tell(3,signal,6.15,68)
    elif start==52:
        tell(3,march,0,78); tell(4,march[:21],0,63,-12)
        tell(8,march[21:],4,70); tell(6,signal,8.4,76,0,.95)
        tell(3,descent,11,73)
    elif start==86:
        tell(4,signal,0,73,-12); tell(13,wire,2,66); tell(12,descent,4.20,69,-12)
        tell(6,signal,6,73,0,.92)
    elif start==108:
        tell(3,march[:21],0,78); tell(1,signal,4,72,12)
        tell(8,march[21:27],6,74); tell(4,wire,7.15,70,-12,.88)
    elif start==130:
        tell(3,march,0,85); tell(1,march[:21],0,73,12); tell(8,march[21:],4,77)
        tell(3,fanfare,8,77)
    elif start==154:
        tell(13,verse,.15,72); tell(12,closing,4.2,68,-12)
        tell(15,closing,5.85,64,0,.79)
    elif start==178:
        tell(6,parley,0,64); tell(12,descent,4,68,-12); tell(13,wire,6,64)
    elif start==200:
        tell(12,boat,0,79); tell(13,boat,4,72,12)
    elif start==226:
        tell(4,boat_call+boat_reply,0,72); tell(12,descent,2.1,75,-12)
        tell(13,boat_reply+boat_call,4.15,73,12)
    elif start==246:
        tell(12,boat_reply+boat_call,.15,74); tell(13,boat_call,2.65,66,12)
        tell(4,boat_call,4,59)
    elif start==263:
        tell(12,boat_call,0,73); tell(13,boat_call,1.75,60,12)
        tell(12,boat_reply,3.25,61)
    elif start==282:
        tell(14,boat,0,70,12); tell(12,boat_call+boat_reply,4,73)
        tell(6,signal,6,67)
    elif start==312:
        tell(6,wire,.05,67); tell(3,signal,2,72)
    elif start==324:
        tell(3,signal,0,75); tell(13,descent,2,71); tell(8,fanfare,4,79)
    elif start==386:
        tell(3,fanfare,0,83); tell(8,closing,2,75); tell(6,fanfare,4,67,0,.94)
    elif start==402:
        tell(13,verse,0,69,0,.96)
    elif start==414:
        tell(12,parley,0,62,-12); tell(6,boat_call,4,56,12)
    elif start==432:
        tell(13,parley,.1,68); tell(12,closing,4.10,60,-12,.72)
    elif start==455:
        tell(13,boat_call+boat_reply,0,65,12); tell(12,boat_call,2,66)
        tell(15,[(69,1.5),(67,.5),(66,1),(64,1),(62,3),(None,1)],3.15,57)
        # Final low D and an open fifth; the third resolves quietly above them.
        for tr,key,offset,vel in [(12,50,0,54),(13,62,.11,50),(5,69,.20,53),(10,66,.31,48)]:
            note(tr,key,stop-3.78+offset,2.45,vel)
for section in sections:
    score_section(*section)
events=[]
for (track,key),positions in notes.items():
    positions.sort()
    for i,(begin,end,velocity) in enumerate(positions):
        if i+1<len(positions):
            end=min(end,positions[i+1][0]-.001)
        if end>begin:
            events.extend([dict(time=begin,track=track,key=key,velocity=velocity),
                           dict(time=end,track=track,key=key,velocity=0)])
events.sort(key=lambda e:(e['time'],e['velocity']))
(here/'performance.json').write_text(json.dumps(dict(duration=480,instruments=voices,events=events)))
print(f'{len(events)//2:,} instrumental notes across {len(sections)} continuous tempo/texture sections')
