import { useCallback, useMemo, useState } from 'react';
import { BoxHistogram, Flashcard } from '../components/Flashcard';
import { RichText } from '../components/RichText';
import { CARDS } from '../data/cards';
import { BLOCK_TITLES } from '../data/taskTypes';
import { boxHistogram, boxOf, countLearned, pickNext, review } from '../lib/leitner';
import type { BlockId } from '../lib/types';
import { useAppState } from '../state/AppStateContext';

const KIND_LABEL = { def: 'определение', formula: 'формула', interview: 'вопрос с собеса' } as const;

export function CardsMode() {
  const { state, update } = useAppState();
  const [block, setBlock] = useState<BlockId | 'all'>('all');
  const [kind, setKind] = useState<'all' | keyof typeof KIND_LABEL>('all');
  const ids = useMemo(() => CARDS.filter((c) => (block === 'all' || c.block === block) && (kind === 'all' || c.kind === kind)).map((c) => c.id), [block, kind]);
  const [current, setCurrent] = useState<string | undefined>(() => pickNext(ids, state.deck, Math.random));
  const [flipped, setFlipped] = useState(false);
  const card = CARDS.find((c) => c.id === current && ids.includes(c.id)) ?? CARDS.find((c) => c.id === pickNext(ids, state.deck, Math.random));

  const answer = useCallback((knew: boolean) => {
    if (!card) return;
    const deck = review(state.deck, card.id, knew);
    update((s) => ({ ...s, deck }));
    setCurrent(pickNext(ids, deck, Math.random, card.id));
    setFlipped(false);
  }, [card, ids, state.deck, update]);

  const blocks = [...new Set(CARDS.map((c) => c.block))];
  return (
    <section>
      <header className="mode-head">
        <h2>Карточки</h2>
        <p className="muted">Система Лейтнера: «не знал» — в первую коробку, «знал» — на коробку дальше. Карточки из первой коробки выпадают в 16 раз чаще, чем из пятой. Выучено: {countLearned(ids, state.deck)} из {ids.length}.</p>
      </header>
      <div className="chips">
        <button type="button" className={`chip ${block === 'all' ? 'active' : ''}`} onClick={() => setBlock('all')}>Все блоки</button>
        {blocks.map((b) => <button key={b} type="button" className={`chip ${block === b ? 'active' : ''}`} onClick={() => setBlock(b)}>{BLOCK_TITLES[b]}</button>)}
      </div>
      <div className="chips">
        {(['all', 'def', 'formula', 'interview'] as const).map((k) => (
          <button key={k} type="button" className={`chip ${kind === k ? 'active' : ''}`} onClick={() => setKind(k)}>{k === 'all' ? 'Все типы' : KIND_LABEL[k]}</button>
        ))}
      </div>
      <div className="cards-layout">
        <div>
          {card ? (
            <Flashcard
              key={card.id}
              box={boxOf(state.deck, card.id)}
              flipped={flipped}
              onFlip={() => setFlipped(true)}
              onAnswer={answer}
              revealLabel="Показать ответ"
              front={<><div className="card-topic">{KIND_LABEL[card.kind]}</div><div className="card-title"><RichText text={card.front} /></div></>}
              back={<RichText text={card.back} block />}
            />
          ) : <div className="panel muted">Нет карточек под этот фильтр.</div>}
        </div>
        <aside className="panel">
          <div className="panel-title">Коробки</div>
          <BoxHistogram hist={boxHistogram(ids, state.deck)} />
        </aside>
      </div>
    </section>
  );
}
