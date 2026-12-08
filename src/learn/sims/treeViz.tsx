/** Общие куски для моделей деревьев: раскраска областей листьев и тепловая карта вероятности. */
import type { TreeNode } from '../ml/trees';
import { leafRegions } from '../ml/trees';
import { usePlot } from './common2d';

/** Прямоугольники листьев: цвет — класс большинства, насыщенность — уверенность. */
export function LeafBoxes({ tree, view }: { tree: TreeNode; view: { xmin: number; xmax: number; ymin: number; ymax: number } }) {
  const { sx, sy } = usePlot();
  return (
    <g>
      {leafRegions(tree, [view.xmin, view.xmax, view.ymin, view.ymax]).map((r, i) => {
        const [x0, x1, y0, y1] = r.box;
        const p1 = r.value[1];
        return (
          <rect key={i} x={sx(x0)} y={sy(y1)} width={Math.max(0, sx(x1) - sx(x0))} height={Math.max(0, sy(y0) - sy(y1))}
            fill={p1 >= 0.5 ? '#3ecf8e' : '#ff6b6b'} fillOpacity={0.08 + Math.abs(p1 - 0.5) * 0.4} stroke="#8c97ad" strokeOpacity={0.35} strokeWidth={0.8} />
        );
      })}
    </g>
  );
}

/** Тепловая карта p(класс 1) на сетке. */
export function ProbaHeat({ proba, nx = 48, ny = 36 }: { proba: (x: number, y: number) => number; nx?: number; ny?: number }) {
  const { sx, sy, view } = usePlot();
  const dx = (view.xmax - view.xmin) / nx;
  const dy = (view.ymax - view.ymin) / ny;
  const cells = [];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const x = view.xmin + (i + 0.5) * dx;
    const y = view.ymin + (j + 0.5) * dy;
    const p = proba(x, y);
    cells.push(<rect key={`${i}-${j}`} x={sx(x - dx / 2)} y={sy(y + dy / 2)} width={sx(dx) - sx(0) + 0.6} height={sy(0) - sy(dy) + 0.6}
      fill={p >= 0.5 ? '#3ecf8e' : '#ff6b6b'} fillOpacity={0.06 + Math.abs(p - 0.5) * 0.6} />);
  }
  return <g>{cells}</g>;
}
