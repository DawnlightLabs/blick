"""After the Quiet — original stereo score for the 64.37 s Blick film.
Run after render.py to remix the cached picture and narration without re-encoding video.
"""
from pathlib import Path
import subprocess
import numpy as np
from scipy import signal
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
TMP = HERE / "tmp"
SR = 48000
PI = np.pi
rng = np.random.default_rng(25155962)


def score(seconds, out):
    bus = np.zeros((round(seconds * SR), 2))
    def lay(at, mono, pan=0):
        i = round(at * SR)
        if i >= len(bus):
            return
        dst = bus[i:i+len(mono)]
        dst += mono[:len(dst), None] * np.sqrt([1-pan,1+pan])

    def note(at, key, length, gain, pan, kind="felt"):
        t = np.arange(round(length*SR))/SR
        hz = 440 * 2**((key-69)/12)
        phase = 2*PI*hz*t
        fade = np.minimum(1,(length-t)/min(.35,length*.4))**2
        if kind == "bow":
            # Three drifting voices with independent vibrato and a slow swell.
            env = np.sin(PI*t/length)**1.4
            for detune in [-.003,0,.003]:
                p = phase*(1+detune) + .14*np.sin(2*PI*(4.2+detune*120)*t+rng.random()*6)
                tone = sum(np.sin(h*p+rng.random()*6)/h**1.85 for h in range(1,7))
                lay(at, gain*.58*env*tone,pan+detune*110)
            return
        if kind == "bass":
            voice = np.sin(phase)+.32*np.sin(phase*2)+.09*np.sin(phase*3)
            env = (1-np.exp(-t/.045))*np.exp(-t/2)
        else:
            glass = kind == "bell"
            ratios = [1,2.003,3.008,5.016] if not glass else [1,2.01,2.997,4.23]
            env = (1-np.exp(-t/.006))*np.exp(-t/(length*.34))
            voice = sum(g*np.sin(phase*r)*np.exp(-j*t*2.7) for j,(g,r) in
                        enumerate(zip([1,.34,.19,.07],ratios)))
            voice += .24*np.sin(phase*1.002)
            voice += .08*rng.normal(size=len(t))*np.exp(-t/.012)
        lay(at,gain*fade*env*voice,pan)

    def air(at, length, gain):
        t = np.arange(round(length*SR))/SR
        for pan in [-.85,.85]:
            hiss = signal.sosfilt(signal.butter(2,[450,4200],fs=SR,btype="band",output="sos"),
                                  rng.normal(size=len(t)))
            lay(at,gain*hiss*np.sin(PI*t/length)**3,pan)

    def pulse(at, gain):
        t = np.arange(18000)/SR
        lay(at,gain*np.sin(2*PI*(52*t+2.3*(1-np.exp(-t*35))))*np.exp(-t*12),0)

    # G minor, opening up to Bb and finally G major. Bars stretch to the edits.
    bars = [
        (0, 31, [50,58,62,69]), (4.24,27,[51,58,65,67]),
        (8.28,34,[53,58,62,69]), (10.74,29,[48,57,60,67]),
        (14.87,24,[48,55,63,70]), (18.02,26,[50,57,60,65]),
        (21.16,31,[50,58,62,69]), (25.18,31,[50,58,62,69]),
        (28.48,27,[51,58,62,67]), (31.78,34,[53,58,62,72]),
        (34.60,29,[53,57,60,67]), (37.43,24,[48,55,63,70]),
        (40.35,27,[51,58,62,67]), (44.44,31,[50,58,62,69]),
        (47.52,29,[53,57,60,67]), (50.50,27,[51,58,62,67]),
        (53.42,26,[50,57,62,66]), (56.70,31,[50,59,62,69]),
        (60.86,31,[50,59,62,67]), (64.36,31,[])]
    for i,(at,bass,chord) in enumerate(bars[:-1]):
        dur = bars[i+1][0]-at
        if i==6:
            continue
        lift = 7 <= i <= 16
        note(at,bass,dur+.28,.25 if lift else .17,0,"bass")
        for j,k in enumerate(chord):
            note(max(0,at-.46)+.035*j,k,dur+1.25,.082 if lift else .06,
                 [-.32,.38,-.54,.51][j],"bow")
        if lift or i in (4,5):
            for j,c in enumerate([0,2,1,3,2,1,0,2]):
                note(at+j*dur/8,chord[c]+(12 if j==3 else 0),1.3,
                     [.135,.06,.08,.09][j%4],(-1)**j*.42)
            for beat in ([0,1.5,2,3.5] if i in [9,10,11,12,15,16] else [0,2]):
                pulse(at+beat*dur/4,.34 if beat==0 else .16)
            for j in range(4):
                air(at+(j+.38)*dur/4,.12,.043)
    # Recurring D–A–G cell; leave air for the "asleep" line.
    for at,keys,spacing in [
        (.22,[74,81,79],1),(4.24,[70,77,74,67],1),(8.28,[74,81,79],.5),
        (11.12,[72,69,65],.65),(14.87,[67,74,75,79],.72),(19.39,[69,74],.55),
        (25.18,[74,81,79,82],.55),(28.48,[79,77,74],.55),
        (31.78,[86,81,77,74],.7),(35.2,[72,77,81],.55),
        (37.43,[79,75,74],.73),(40.35,[70,74,77,79,82],.68),
        (44.44,[81,79,74],.77),(47.52,[72,69,65],.75),
        (50.5,[67,70,74,79],.73),(53.42,[81,78,74],.82),
        (56.7,[74,81,79],.78),(60.86,[67,71,74,79],.29)]:
        for j,k in enumerate(keys):
            note(at+j*spacing,k,3.1,.165 if k<80 else .118,(-1)**j*.19,"bell")
    for t in [10.74,14.87,25.18,31.78,37.43,50.5,56.7]:
        air(t-1.3,1.66,.086)
    # Stereo early reflections and exponentially decaying diffuse tails.
    for channel in range(2):
        t = np.arange(2*SR)/SR
        ir = rng.normal(size=len(t))*np.exp(-t*3.3)*(t>.03)
        ir = signal.sosfilt(signal.butter(2,4500,fs=SR,output="sos"),ir)
        ir *= .29/np.linalg.norm(ir)
        ir[int(SR*(.33+.09*channel))] += .16
        bus[:,channel] += signal.oaconvolve(bus[:,channel],ir)[:len(bus)]
    time = np.arange(len(bus))/SR
    bus *= np.interp(time,[0,.2,20.75,21.7,23.8,25.18,62,seconds],[0,1,1,.05,.05,1,1,0])[:,None]
    wavfile.write(out, SR, (bus * (.88/np.max(np.abs(bus)))).astype("float32"))


def mix(picture, video, seconds, reuse=False):
    """Duck only the music, preserving the voice and the original edit."""
    stem = TMP/"after-the-quiet.wav"
    if not reuse:
        score(seconds,stem)
    graph = ("[1:a]aformat=channel_layouts=stereo,asplit[voice][key];"
             "[2:a][key]sidechaincompress=threshold=0.023:ratio=3:attack=14:release=420:mix=0.8[bed];"
             "[voice][bed]amix=inputs=2:weights='1 0.20':normalize=0:duration=first,"
             "volume=7.2dB,alimiter=limit=0.82:level=false:latency=1,apad[mix]")
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(picture),"-i",str(TMP/"mix.wav"),
                    "-i",str(stem),"-filter_complex",graph,"-map","0:v","-map","[mix]",
                    "-c:v","copy","-c:a","aac","-ar","48000","-b:a","224k","-shortest",
                    "-movflags","+faststart",str(video)],check=True)


if __name__ == "__main__":
    mix(TMP/"picture.mp4",HERE.parents[1]/"site/public/demos/blick_teaser.mp4",64.37)
