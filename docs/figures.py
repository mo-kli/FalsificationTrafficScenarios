"""Regenerate the two README figures from the specification and replay data."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RED, BLUE, GOLD = "#df0909", "#004595", "#dc9300"


def save(name, title, size, body):
    w, h = size
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
 width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">
<title>{title}</title>
<rect width="{w}" height="{h}" fill="white"/>
<g font-family="Times New Roman, Liberation Serif, serif" font-size="21" fill="black">
{body}
</g>
</svg>
'''
    (HERE / name).write_text(svg)


def scenario():
    path, = (ROOT / 'scripts/scenario_sampling/specifications').glob('*/cutting_into_ego_lane.json')
    scenes = json.loads(path.read_text())['specification']['scenes']
    body = '''<defs>
<g id="road">
  <path d="M25 -30H825V30H25" fill="#ccc"/>
  <path d="M25 -30H825M25 30H825" stroke="#969696" stroke-width="2"/>
  <path d="M25 0H825" stroke="white" stroke-width="2" stroke-dasharray="31 19"/>
</g>
<g id="car" stroke="#282828">
  <rect x="-24" y="-9" width="48" height="18" rx="5"/>
  <path d="M-17 -8L-11 -7V7L-17 8Z M6 -7L13 -8Q17 0 13 8L6 7Z" fill="#242424"/>
  <path d="M-10 -8H6M-10 8H6" stroke-width="2.5"/>
  <path d="M22 -6V-3M22 3V6" stroke="#fff4cc" stroke-width="2"/>
</g>
<marker id="tip" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
  <path d="M0 0L8 3L0 6L2 3Z"/>
</marker>
</defs>
<rect x="639" y="6" width="186" height="42" rx="5" stroke="#888" stroke-width="2" fill="#f3f3f3"/>
<use xlink:href="#car" x="677" y="27" fill="#df0909"/>
<text x="716" y="34">ego vehicle</text>
'''
    # Coordinates are illustrative. IDs 3, 1, 2 follow the scenario JSON.
    layouts = [
        [(79, 15, 0), (252, -15, 0), (523, -15, 0)],
        [(172, 10, -5), (351, 0, 9), (534, -15, 0)],
        [(430, -15, 0), (516, 15, 0), (632, -15, 0)],
        [(547, -15, 0), (664, 15, 0), (650, -15, 0)],
    ]
    for row, (scene, layout) in enumerate(zip(scenes, layouts)):
        cars = dict(zip((3, 1, 2), layout))
        body += f'<g transform="translate(0 {82+row*166})">\n<use xlink:href="#road"/>\n'
        for (x, y, angle), color in zip(layout, (RED, BLUE, GOLD)):
            body += f'<use xlink:href="#car" transform="translate({x} {y}) rotate({angle})" fill="{color}"/>\n'
        for pred in scene['predicates']:
            if pred['type'] != 'IsBehind':
                continue
            i, j = pred['id0'], pred['id1']
            x, y, _ = cars[i]
            u, v, _ = cars[j]
            lo, hi = pred['value']
            final = row == 3
            # The second scene has two adjacent pairs and one spanning pair.
            below = (i, j) == (3, 1) or (row == 1 and i == 1)
            cy = 54 if below else -54
            cx = (x + u) // 2
            color = RED if final else '#888'
            if row == 1 and j == 2 and i == 3:
                body += f'<path d="M{x+14} {y-12} Q{cx} -48 {u-21} {v-11}" fill="none" stroke="#111" stroke-width="1.7" marker-end="url(#tip)"/>\n'
            else:
                body += f'<path d="M{x+28} {y}L{u-28} {v}" stroke="#111" stroke-width="2" marker-end="url(#tip)"/>\n'
            body += f'<rect x="{cx-86}" y="{cy-20}" width="172" height="40" rx="6" fill="#f4f4f4" stroke="{color}" stroke-width="2"/>\n'
            body += f'<text x="{cx}" y="{cy+7}" text-anchor="middle"><tspan font-family="monospace" font-size="18">Behind</tspan>([{lo}, {hi}])</text>\n'
            if final:
                body += f'<text x="{cx-98}" y="{cy+7}" text-anchor="end" fill="{RED}">failure</text>\n'
        body += '</g>\n'
    save('scenario-f.svg', 'Four scenes of the evasive cut-in specification', (850, 624), body)


def replay():
    data = json.loads((ROOT / 'benchmarks/measurements/planner-replay.json').read_text())
    body = '''<g font-size="19">
<rect x="84" y="38" width="528" height="218" fill="none" stroke="black"/>
<text x="348" y="305" text-anchor="middle">Replay number</text>
<text transform="translate(24 147) rotate(-90)" text-anchor="middle">Time [ms]</text>
'''
    def y(ms):
        return 256 - (ms - 50) * 1.09
    for ms in range(50, 251, 50):
        body += f'<path d="M78 {y(ms)}h6" stroke="black"/><text x="71" y="{y(ms)+6}" text-anchor="end">{ms}</text>\n'
    for i in range(9):
        x = 108 + 60 * i
        body += f'<path d="M{x} 256v6" stroke="black"/><text x="{x}" y="281" text-anchor="middle">{i+1}</text>\n'
    for label, key, color, x in [('Original', 'before', RED, 117), ('Optimized', 'after', BLUE, 280)]:
        def mark(x, cy):
            if key == 'before':
                return f'<circle cx="{x}" cy="{cy}" r="4.3" fill="{color}"/>'
            return f'<rect x="{x-4}" y="{cy-4}" width="8" height="8" fill="{color}"/>'
        body += mark(x, 17) + f'<text x="{x+14}" y="23">{label}</text>\n'
        for i, t in enumerate(data[key]['seconds']):
            body += mark(108 + 60*i, round(y(t*1000), 2)) + '\n'
        cy = y(1000*data[key]['median_seconds'])
        body += f'<path d="M84 {cy:.2f}H612" stroke="{color}" stroke-width="1.5" stroke-dasharray="7 4"/>\n'
    body += '<path d="M450 17h36" stroke="black" stroke-width="1.5" stroke-dasharray="7 4"/><text x="496" y="23">Median</text></g>'
    save('planner-replay.svg', 'Time for thirteen planner calls per replay', (640, 316), body)


if __name__ == '__main__':
    scenario()
    replay()
