/** Каталог типов задач «Практики»: заголовок, блок, глава учебника. Ключи совпадают с типами в scripts/bank_*.py. */
import type { BlockId } from '../lib/types';

export interface TaskType {
  id: string;
  title: string;
  block: BlockId;
  chapter: string;
  /** concept — вопрос с выбором ответа, calc — числовая задача. */
  kind: 'calc' | 'concept';
}

const T = (id: string, title: string, block: BlockId, chapter: string, kind: TaskType['kind'] = 'calc'): TaskType => ({ id, title, block, chapter, kind });

export const TASK_LIST: TaskType[] = [
  T('np-broadcast', 'Broadcasting: shape суммы', 'b0', 'numpy'),
  T('np-matmul', 'Shape произведения A @ B', 'b0', 'numpy'),
  T('np-reduce', 'Shape после sum(axis)', 'b0', 'numpy'),
  T('bayes', 'Теорема Байеса', 'b0', 'probability'),
  T('bern-loglik', 'Правдоподобие Бернулли и MLE', 'b0', 'probability'),
  T('normal-mle', 'MLE нормального распределения', 'b0', 'probability'),
  T('concept-b0', 'Вопросы: numpy и вероятность', 'b0', 'numpy', 'concept'),
  T('mse', 'MSE модели', 'b1', 'linreg'),
  T('mse-grad', 'Градиент MSE', 'b1', 'linreg'),
  T('normal-eq', 'Нормальное уравнение', 'b1', 'linreg'),
  T('gd-step', 'Шаг градиентного спуска', 'b1', 'gd'),
  T('gd-quad', 'Несколько шагов GD на параболе', 'b1', 'gd'),
  T('gd-regime', 'Сходится или разлетится?', 'b1', 'gd', 'concept'),
  T('sigmoid-logloss', 'Сигмоида и log loss', 'b1', 'logreg'),
  T('logreg-grad', 'Градиент log loss', 'b1', 'logreg'),
  T('logreg-boundary', 'Граница решений', 'b1', 'logreg'),
  T('ridge-1d', 'Ridge в 1D', 'b1', 'regularization'),
  T('lasso-1d', 'Lasso и soft-thresholding', 'b1', 'regularization'),
  T('zscore', 'StandardScaler', 'b1', 'regularization'),
  T('concept-b1', 'Вопросы: линейные модели', 'b1', 'regularization', 'concept'),
];

export const TASK_TYPES: Record<string, TaskType> = Object.fromEntries(TASK_LIST.map((t) => [t.id, t]));

export const BLOCK_TITLES: Record<BlockId, string> = {
  b0: 'Блок 0. Основа',
  b1: 'Блок 1. Линейные модели',
  b2: 'Блок 2. Метрики',
  b3: 'Блок 3. Деревья и ансамбли',
  b4: 'Блок 4. Валидация и подбор',
  b5: 'Блок 5. Остальное из классики',
  b6: 'Блок 6. Нейросети',
  b7: 'Блок 7. Пайплайн и деплой',
};
