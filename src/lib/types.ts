/** Задача из банка (src/data/bank/*.json, генерирует scripts/generate_bank.py). */
export type AnswerSpec =
  | { kind: 'number'; label: string; value: number; tol: number }
  | { kind: 'shape'; label: string; value: number[] | null }
  | { kind: 'choice'; options: string[]; correct: number; explain: string };

export interface Problem {
  id: string;
  type: string;
  statement: string;
  answers: AnswerSpec[];
  hint: string;
  steps: string[];
  /** id главы учебника. */
  chapter: string;
}

export type BlockId = 'b0' | 'b1' | 'b2' | 'b3' | 'b4' | 'b5' | 'b6' | 'b7';
