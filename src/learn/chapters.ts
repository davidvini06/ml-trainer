/**
 * Модель главы «Учебника». Обязательные секции каждой главы проверяет tests/content.test.ts.
 * Тон: умный друг-старшекурсник; формулы — строго верные, обозначения едины во всём учебнике:
 * X ∈ ℝ^{n×d} — объекты по строкам, w — веса, b — свободный член, ŷ — предсказание, η — learning rate.
 */
import type { BlockId } from '../lib/types';
import { B01_CHAPTERS } from './chaptersB01';
import { B2_CHAPTERS } from './chaptersB2';
import { B3_CHAPTERS } from './chaptersB3';
import { B4_CHAPTERS } from './chaptersB4';
import { B5_CHAPTERS } from './chaptersB5';
import { B6_CHAPTERS } from './chaptersB6';
import { B7_CHAPTERS } from './chaptersB7';

export type SimId =
  | 'broadcast' | 'vectorize'
  | 'bayes' | 'likelihood'
  | 'linreg-fit' | 'loss-surface'
  | 'gd-lr' | 'gd-contour'
  | 'sigmoid' | 'logreg-boundary'
  | 'reg-geometry' | 'weight-path' | 'scaling'
  | 'threshold-confusion' | 'roc-pr' | 'stratify' | 'class-weight' | 'reg-outlier'
  | 'tree-split' | 'tree-depth' | 'tree-reg' | 'bootstrap' | 'forest' | 'boosting' | 'early-stop' | 'bias-variance'
  | 'cv-folds' | 'poly-degree' | 'hp-search' | 'leakage'
  | 'knn-boundary' | 'svm-margin' | 'kmeans-steps' | 'dbscan' | 'pca-2d' | 'pca-3d' | 'target-encoding'
  | 'mlp-playground' | 'backprop-graph' | 'activations' | 'optimizers' | 'softmax'
  | 'imputation' | 'api-request' | 'drift';

export type Block =
  | { type: 'h'; text: string }
  | { type: 'text'; text: string }
  | { type: 'formula'; tex: string; caption?: string }
  | { type: 'tip'; kind: 'hack' | 'trap' | 'idea'; text: string };

export interface QuizItem {
  q: string;
  options: string[];
  correct: number;
  explain: string;
}

export interface CodeSnippet {
  caption: string;
  src: string;
}

export interface Chapter {
  id: string;
  block: BlockId;
  title: string;
  tagline: string;
  /** «Зачем это вообще»: где встретится на работе и на собесе. */
  why: string;
  /** «Суть за 30 секунд» — без формул. */
  essence: string;
  sims: SimId[];
  /** «Формулы». */
  theory: Block[];
  /** «Как это выглядит в коде» — numpy / sklearn. */
  code: CodeSnippet[];
  /** «Типичные факапы». */
  fails: { title: string; text: string }[];
  quiz: QuizItem[];
  cheat: { know: string[]; derive: string[] };
  /** Типы задач «Практики». */
  practice: string[];
  /** Упражнения режима «Код». */
  exercises: string[];
}

export const CHAPTERS: Chapter[] = [...B01_CHAPTERS, ...B2_CHAPTERS, ...B3_CHAPTERS, ...B4_CHAPTERS, ...B5_CHAPTERS, ...B6_CHAPTERS, ...B7_CHAPTERS];

export const chapterById = (id: string) => CHAPTERS.find((c) => c.id === id);
