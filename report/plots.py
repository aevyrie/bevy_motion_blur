"""Draws how close each filter gets to the ground truth for its GPU time, from the measurements in
cost_accuracy.json, into report/plots/.

A score is 1 - error / error without blur, where the errors are the RMS difference from the ground
truth over the whole frame. Error alone hides how far apart the filters are: most of a frame barely
moves, so even no blur at all has a low error.
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'cost_accuracy.json').read_text())
OUT = HERE / 'plots'
X = 2  # Pixels per unit, for sharp text on high density screens.
INK, GRAY, GRID, AXIS = '#191919', '#666666', '#e6e6e6', '#8a8a8a'
# The same colors as the report's other charts.
OLD, NEW = '#338ced', '#0aac23'
SCALE_NOTE = '0% is no better than motion blur turned off, 100% matches the ground truth.'
OLD_POINTS = ['old 1', 'old 2', 'old 4', 'old 8', 'old 16', 'old 32']
NEW_POINTS = ['quarter, no history', 'quarter', 'half', 'full']
SCENES = {
    'pan': 'Fast camera pan', 'tracers': 'Tracers', 'forest_fly': 'Flying through a forest',
    'motion': 'Motion graphics', 'run': 'Runner, close up', 'test': 'Test scene',
    'car_turn': 'Car turning', 'night_street': 'Car at night', 'jet_track': 'Camera tracking a jet',
    'projectiles': 'Projectiles', 'wheel': 'Spinning wheels *',
}


class Plot:
    def __init__(self, width, height, title, note):
        self.image = Image.new('RGB', (width * X, height * X), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.text(40, 24, title, 24, bold=True)
        self.text(40, 58, note, 14, GRAY)
        for x, color, label in ((40, OLD, 'Bevy main'), (170, NEW, 'New filter')):
            self.dot(x + 6, 101, color, 6)
            self.text(x + 18, 101, label, 15, bold=True, anchor='lm')

    def text(self, x, y, text, size, color=INK, bold=False, anchor='la'):
        font = ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc', size * X, index=int(bold))
        self.draw.text((x * X, y * X), text, font=font, fill=color, anchor=anchor)

    def line(self, points, color, width=1):
        self.draw.line([(x * X, y * X) for x, y in points], fill=color, width=width * X, joint='curve')

    def dot(self, x, y, color, r=5, ring=0):
        for radius, fill in ((r + ring, 'white'), (r, color)):
            self.draw.ellipse([(x - radius) * X, (y - radius) * X, (x + radius) * X, (y + radius) * X], fill=fill)

    def save(self, name):
        self.image.save(OUT / name, optimize=True)


def cost_panel(plot, box, points, xmax, xstep, ymin=0, labels={}, size=14):
    """Plots `points`, of (GPU milliseconds, score) by configuration, in `box`."""
    x0, y0, x1, y1 = box
    px = lambda v: x0 + (x1 - x0) * v / xmax
    py = lambda v: y1 - (y1 - y0) * (v - ymin) / (100 - ymin)
    for v in range(0, 101, 25):
        plot.line([(x0, py(v)), (x1, py(v))], GRID if v else AXIS)
        plot.text(x0 - 8, py(v), f'{v}%', size, GRAY, anchor='rm')
    for i in range(int(xmax / xstep) + 1):
        plot.text(px(i * xstep), y1 + 8, f'{i * xstep:g}', size, GRAY, anchor='ma')
    for color, names in ((OLD, OLD_POINTS), (NEW, NEW_POINTS)):
        line = [(name, px(points[name][0]), py(points[name][1])) for name in names if name in points]
        plot.line([(x, y) for _, x, y in line], color, 2)
        for name, x, y in line:
            plot.dot(x, y, color, ring=2)
            if name in labels:
                text, dx, dy, anchor = labels[name]
                plot.text(x + dx, y + dy, text, size + 1, anchor=anchor)


def average():
    scenes = DATA['scenes'].values()
    points = {name: [sum(s[name][i] for s in scenes) / len(scenes) for i in (0, 1)] for name in next(iter(scenes))}
    plot = Plot(1100, 690, 'How much of the motion blur is right, for the GPU time', SCALE_NOTE)
    cost_panel(plot, (90, 140, 1050, 590), points, 2.5, 0.5, labels={
        'old 1': ('1 sample (default)', 14, 0, 'lm'), 'old 2': ('2', 0, 12, 'mt'), 'old 4': ('4', 0, 12, 'mt'),
        'old 8': ('8 samples', 0, 12, 'mt'), 'quarter, no history': ('quarter res, no history', 4, 14, 'mt'),
        'quarter': ('quarter res', 0, -13, 'mb'), 'half': ('half res (default)', 12, -13, 'lb'),
        'full': ('full res', 0, -13, 'mb')})
    plot.text(570, 624, 'GPU time per frame (ms)', 14, GRAY, anchor='mm')
    plot.text(40, 650, 'Average of 4 scenes, 2560x1440, Apple M5. Quarter res takes 4 samples a pixel, half and full res up to 16.', 13, GRAY)
    plot.save('cost_average.png')


def per_scene():
    plot = Plot(1100, 880, 'How much of the motion blur is right, for the GPU time', SCALE_NOTE)
    for i, (scene, points) in enumerate(DATA['scenes'].items()):
        x, y = 90 + i % 2 * 520, 160 + i // 2 * 350
        plot.text(x, y - 28, SCENES[scene], 16, bold=True)
        cost_panel(plot, (x, y, x + 440, y + 265), points, 2.5, 0.5, ymin=-10, size=12)
    plot.text(40, 838, 'Across: GPU milliseconds per frame, 2560x1440, Apple M5. Blue, left to right: 1 (default), 2, 4 and 8 samples.', 12, GRAY)
    plot.text(40, 856, 'Green: quarter res without velocity history, quarter res, half res (default), full res.', 12, GRAY)
    plot.save('cost_scenes.png')


def pan():
    plot = Plot(1100, 690, 'Fast camera pan: how much of the blur is right, for the GPU time', SCALE_NOTE)
    cost_panel(plot, (90, 140, 1050, 590), DATA['pan'], 11, 1, labels={
        'old 1': ('1 sample (default)', 13, 0, 'lm'), 'old 2': ('2', 13, 0, 'lm'), 'old 4': ('4', 12, 6, 'lm'),
        'old 8': ('8', 4, 12, 'mt'), 'old 16': ('16', 0, 12, 'mt'), 'old 32': ('32 samples', 0, 12, 'mt'),
        'quarter, no history': ('quarter res, no history', -8, -13, 'mb'), 'quarter': ('quarter res', -8, 12, 'mt'),
        'half': ('half res (default)', 8, -13, 'lb'), 'full': ('full res', 0, -13, 'mb')})
    plot.text(570, 624, 'GPU time per frame (ms)', 14, GRAY, anchor='mm')
    plot.text(40, 650, 'The whole screen moves far, with a 360° shutter. 2560x1440, Apple M5. Times are medians over the pan.', 13, GRAY)
    plot.save('cost_pan.png')


def defaults():
    rows = [(SCENES[s], *v) for s, v in sorted(DATA['defaults'].items(), key=lambda r: -r[1][1])]
    rows.append(('Average', *(sum(r[i] for r in rows) / len(rows) for i in (1, 2))))
    top, step = 178, 40
    bottom = top + step * len(rows)
    plot = Plot(1100, bottom + 122, 'How much of the motion blur is right?', 'Default quality settings. ' + SCALE_NOTE)
    px = lambda v: 265 + (v + 50) / 150 * 775
    for v in range(-50, 101, 25):
        plot.line([(px(v), top - 8), (px(v), bottom + 4)], GRID if v else AXIS, 1 if v else 2)
        plot.text(px(v), bottom + 18, f'{v}%'.replace('-', '−'), 13, GRAY, anchor='mm')
    plot.text(px(0), top - 22, 'motion blur off', 13, GRAY, anchor='mm')
    plot.text(px(100), top - 22, 'ground truth', 13, GRAY, anchor='mm')
    for i, (name, old, new) in enumerate(rows):
        last = i == len(rows) - 1
        y = top + step * (i + 0.5) + 4 * last
        if last:
            plot.line([(40, y - step / 2 - 2), (1040, y - step / 2 - 2)], '#b0b0b0')
        plot.text(40, y, name, 15, bold=last, anchor='lm')
        plot.line([(px(old), y), (px(new), y)], '#cfcfcf', 3)
        plot.dot(px(old), y, OLD, 7)
        plot.dot(px(new), y, NEW, 7)
        plot.text(px(old) - 13, y, f'{old:.0f}%'.replace('-', '−'), 14, bold=last, anchor='rm')
        plot.text(px(new) + 13, y, f'{new:.0f}%', 14, bold=last, anchor='lm')
    cost = [sum(s[name][0] for s in DATA['scenes'].values()) / 4 for name in ('old 1', 'half')]
    plot.text(40, bottom + 44, 'Score: 1 − error / error with motion blur off. Error is the RMS difference from the ground truth over a whole 2560x1440 frame.', 12, GRAY)
    plot.text(40, bottom + 64, f'Below 0% is further from it than no blur at all. GPU time on an Apple M5, average of 4 of these scenes: main {cost[0]:.2f} ms, new {cost[1]:.2f} ms.', 12, GRAY)
    plot.text(40, bottom + 84, '* The car\'s shadow and the highlights on its wheels stay still while the surfaces under them move. Both filters blur them, which costs both points.', 12, GRAY)
    plot.save('defaults.png')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for draw in (average, per_scene, pan, defaults):
        draw()
