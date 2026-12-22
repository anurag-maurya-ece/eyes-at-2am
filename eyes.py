"""Terminal ASCII animation (16:9). Run: python eyes.py   |  R replay, Esc/Q band."""
import os, shutil, sys, time
from pathlib import Path
import cv2 as cv
import numpy as np

# ---- yahan se speed control karo (seconds) ----
FLY = 8.0        # pattiyan udti rahein
SWEEP = 9.0      # toot kar left se right aankhein banein
SETTLE = 6.0     # ek tukda kitni dheere jagah par aaye
TOTAL = 36.0     # poori animation ki lambai
FPS = 24

CHARS = np.array(list(' .:-=+*ixnoaw#%8&WM@'))
# pattiyan: start, end (screen 16 x 9 units), aadhi lambai, jhukav
LEAVES = [((-11, -2.6), (-3.8, -1.8), 2.6, -.45),
          ((-17, .4), (3.6, -.3), 2.9, .30),
          ((-13, 2.8), (-1.2, 2.3), 2.4, -.20)]

photo = cv.imread(str(Path(__file__).resolve().parent / 'eyes.png'), 0)
if photo is None:
    raise SystemExit("Keep eyes.png beside eyes.py")
photo = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(photo)
photo = cv.GaussianBlur(photo, (5, 5), 1.0)

def ease(x):
    u = np.clip(x, 0, 1)
    return u*u*(3 - 2*u)

class Scene:
    def __init__(self):
        tw, th = shutil.get_terminal_size((160, 45))
        # terminal ka character ~1:2 hota hai, isliye 16:9 = 32:9 cols:rows
        self.rows = max(9, min(th - 1, tw*9//32))
        self.cols = min(tw - 1, self.rows*32//9)
        self.left, self.top = (tw - self.cols)//2, (th - self.rows)//2
        x = ((np.arange(self.cols) + .5)/self.cols - .5)*16
        y = ((np.arange(self.rows) + .5)/self.rows - .5)*9
        X, Y = np.meshgrid(x, y)
        u, v = X*25, Y*25 - 11                       # photo ke andar aankhon ka hissa
        inside = (np.abs(u) <= 180) & (v >= -83) & (v <= 61)
        self.tx, self.ty = X[inside], Y[inside]
        self.u, self.v = (a[inside].astype('f')[None] for a in (u, v))
        n = self.tx.size
        rng = np.random.default_rng(32)
        self.delay = FLY + SWEEP*(self.tx + 7.2)/14.4 + 1.5*rng.random(n)
        self.end = float(self.delay.max()) + SETTLE
        self.leaf = rng.integers(0, len(LEAVES), n)
        along, across = np.empty(n), np.empty(n)
        for k in range(len(LEAVES)):                 # barabar doori par tukde
            m = self.leaf == k
            i = rng.permutation(int(m.sum()))
            along[m] = ((i + .5)/len(i))*2 - 1
            across[m] = ((i*.618034) % 1)*2 - 1
        self.lx = along
        self.ly = across*.46*(1 - along**2)*(1 - .25*along)
        vein = (np.abs(across) < .08) | (np.abs(((along - np.abs(across)*.5)*4) % 1 - .5) < .09)
        edge = np.abs(across) > .82
        self.leaf_light = np.where(edge, 1.0, np.where(vein, .8, .35))
        self.leaf_char = np.where(edge, '#', np.where(vein, '=', ':'))
        self.ang = rng.random(n)*6.283
        self.dist = .4 + 1.6*rng.random(n)

    def picture(self, t):
        blink = max(ease((t - b)/.25)*(1 - ease((t - b - .35)/.4))
                    for b in (self.end + 1.5, self.end + 6))
        u, v = self.u, self.v
        x = (223 + .986*u + .168*v).astype('f')
        y = (189 - .168*u + .986*v).astype('f')
        base = cv.remap(photo, x, y, cv.INTER_LINEAR).astype('f')
        for center in (-102, 102):
            d = (u - center)/57
            shape = np.maximum(0, 1 - d*d)
            lid = 4 + 16*shape - 42*shape*(1 - blink)
            mask = ease((lid - v + 5)/6)*ease((v + 39)/14)*ease(shape*6)
            skin = cv.remap(photo, x, y - 47, cv.INTER_LINEAR)
            base = base*(1 - mask*blink) + skin*mask*blink*.84
            base *= 1 - .95*blink*np.exp(-((v - lid)/4)**2)*ease(shape*8)
        return np.clip((base[0] - 20)*1.15/255, 0, 1)

    def frame(self, t):
        """(characters, brightness 0-23) har terminal cell ke liye."""
        wx, wy = np.empty_like(self.tx), np.empty_like(self.ty)
        fly = ease(t/FLY)
        for k, ((x0, y0), (x1, y1), length, tilt) in enumerate(LEAVES):
            cx = x0 + (x1 - x0)*fly + .4*np.sin(t*.7 + k*2) + .12*max(t - FLY, 0)
            cy = y0 + (y1 - y0)*fly + .7*np.sin(t*.9 + k*2.4)
            a = tilt + .3*np.sin(t*.8 + k*1.7) + 1.4*(1 - fly)
            m = self.leaf == k
            u = self.lx[m]*length
            v = self.ly[m]*length*(.75 + .25*np.cos(t*1.1 + k))
            wx[m] = cx + u*np.cos(a) - v*np.sin(a)
            wy[m] = cy + u*np.sin(a) + v*np.cos(a)
        land = ease((t - self.delay)/SETTLE)
        burst = np.sin(np.pi*land)*self.dist
        px = wx + (self.tx - wx)*land + burst*np.cos(self.ang + land*3)
        py = wy + (self.ty - wy)*land + burst*np.sin(self.ang + land*3)
        value = self.picture(t)
        light = self.leaf_light*(1 - land) + np.where(value > 0, .3 + .7*value, 0)*land
        final = (value*(len(CHARS) - 1)).astype(int)
        glyphs = np.where(land < .4, self.leaf_char,
                          np.where(land < .85, '+', CHARS[final]))
        index = np.where(land < .85, 1, final)
        col = np.floor((px/16 + .5)*self.cols).astype(int)
        row = np.floor((py/9 + .5)*self.rows).astype(int)
        show = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows) & (index > 0)
        order = np.flatnonzero(show)[np.argsort(light[show])]    # chamakdaar upar
        chars = np.full((self.rows, self.cols), ' ')
        shade = np.zeros((self.rows, self.cols), int)
        chars[row[order], col[order]] = glyphs[order]
        shade[row[order], col[order]] = (light[order]*23).astype(int)
        return chars, shade

    def draw(self, t):
        chars, shade = self.frame(t)
        out = []
        for r, (line, tone) in enumerate(zip(chars.tolist(), shade.tolist())):
            out.append(f'\x1b[{self.top + r + 1};{self.left + 1}H')
            last = None
            for ch, g in zip(line, tone):
                if ch != ' ' and g != last:
                    out.append(f'\x1b[38;5;{232 + g}m')
                    last = g
                out.append(ch)
        sys.stdout.write(''.join(out))
        sys.stdout.flush()

def key():
    if os.name == 'nt':
        import msvcrt
        if msvcrt.kbhit():
            return msvcrt.getwch().lower()
    return ''

def enable_ansi():
    if os.name != 'nt':
        return True
    import ctypes
    k = ctypes.windll.kernel32
    handle, mode = k.GetStdHandle(-11), ctypes.c_uint32()
    if not k.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(k.SetConsoleMode(handle, mode.value | 4))

def main():
    if os.name == 'nt' and not sys.stdout.isatty() and '--window' not in sys.argv:
        import subprocess                       # Run button: nayi window kholo
        info = subprocess.STARTUPINFO()
        info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        info.wShowWindow = 3                    # maximized
        exe = sys.executable.replace('pythonw.exe', 'python.exe')
        subprocess.Popen([exe, str(Path(__file__).resolve()), '--window'],
                         creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=info)
        print("Animation nayi window mein khul gayi hai.")
        return
    if 'idlelib' in sys.modules or not sys.stdout.isatty() or not enable_ansi():
        raise SystemExit("Ise Windows Terminal / PowerShell mein chalao: python eyes.py")
    sys.stdout.write('\x1b[?1049h\x1b[?25l\x1b[?7l')      # ?7l: line wrap band
    try:
        replay = True
        while replay:
            replay = False
            sys.stdout.write('\x1b[0m\x1b[2J')
            size = shutil.get_terminal_size()
            scene, start = Scene(), time.perf_counter()
            while True:
                if shutil.get_terminal_size() != size:     # resize/zoom: naye size par
                    size, scene = shutil.get_terminal_size(), Scene()
                    sys.stdout.write('\x1b[0m\x1b[2J')
                t = time.perf_counter() - start
                scene.draw(min(t, max(TOTAL, scene.end + 8)))
                k = key()
                if k in ('q', '\x1b'):
                    break
                if k == 'r':
                    replay = True
                    break
                time.sleep(max(0, 1/FPS - (time.perf_counter() - start - t)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write('\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l')

if __name__ == '__main__':
    main()