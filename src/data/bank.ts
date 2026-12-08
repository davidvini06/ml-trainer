/** Банк задач грузится по требованию: каждый блок — отдельный чанк JSON. */
import type { BlockId, Problem } from '../lib/types';

const LOADERS: Partial<Record<BlockId, () => Promise<{ default: Problem[] }>>> = {
  b0: () => import('./bank/b0.json') as Promise<{ default: Problem[] }>,
  b1: () => import('./bank/b1.json') as Promise<{ default: Problem[] }>,
  b2: () => import('./bank/b2.json') as Promise<{ default: Problem[] }>,
  b3: () => import('./bank/b3.json') as Promise<{ default: Problem[] }>,
  b4: () => import('./bank/b4.json') as Promise<{ default: Problem[] }>,
  b5: () => import('./bank/b5.json') as Promise<{ default: Problem[] }>,
  b6: () => import('./bank/b6.json') as Promise<{ default: Problem[] }>,
  b7: () => import('./bank/b7.json') as Promise<{ default: Problem[] }>,
};

const cache = new Map<BlockId, Promise<Problem[]>>();

export function loadBlock(block: BlockId): Promise<Problem[]> {
  let p = cache.get(block);
  if (!p) {
    const loader = LOADERS[block];
    p = loader ? loader().then((m) => m.default) : Promise.resolve([]);
    cache.set(block, p);
  }
  return p;
}

export const BANK_BLOCKS = Object.keys(LOADERS) as BlockId[];
