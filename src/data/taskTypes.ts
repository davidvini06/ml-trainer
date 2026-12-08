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
  T('conf-metrics', 'Precision, recall, F1 по матрице', 'b2', 'confusion'),
  T('fbeta', 'Fβ: когда одна ошибка дороже', 'b2', 'confusion'),
  T('scores-confusion', 'Скоры + порог → матрица ошибок', 'b2', 'confusion'),
  T('roc-point', 'Точка ROC: TPR и FPR', 'b2', 'roc'),
  T('auc-pairs', 'ROC-AUC подсчётом пар', 'b2', 'roc'),
  T('prevalence-precision', 'Precision при редком классе', 'b2', 'roc'),
  T('threshold-cost', 'Порог по стоимости ошибок', 'b2', 'roc'),
  T('class-weights', "Веса class_weight='balanced'", 'b2', 'imbalance'),
  T('dumb-accuracy', 'Accuracy «тупой» модели', 'b2', 'imbalance'),
  T('reg-metrics', 'MAE, RMSE, R²', 'b2', 'reg-metrics'),
  T('mape', 'MAPE', 'b2', 'reg-metrics'),
  T('r2-negative', 'Отрицательный R²', 'b2', 'reg-metrics'),
  T('concept-b2', 'Вопросы: метрики', 'b2', 'roc', 'concept'),
  T('gini-entropy', 'Gini и энтропия узла', 'b3', 'tree'),
  T('info-gain', 'Прирост информации сплита', 'b3', 'tree'),
  T('best-threshold-1d', 'Лучший порог в 1D', 'b3', 'tree'),
  T('reg-stump', 'Регрессионный пень', 'b3', 'tree'),
  T('oob', 'Бутстрэп и out-of-bag', 'b3', 'forest'),
  T('ensemble-var', 'Дисперсия усреднения', 'b3', 'forest'),
  T('boost-step', 'Шаг градиентного бустинга', 'b3', 'boosting'),
  T('boost-shrink', 'Learning rate бустинга', 'b3', 'boosting'),
  T('concept-b3', 'Вопросы: деревья и ансамбли', 'b3', 'bag-vs-boost', 'concept'),
  T('kfold-sizes', 'KFold: размеры фолдов', 'b4', 'cv'),
  T('kfold-indices', 'KFold: какие индексы в val', 'b4', 'cv'),
  T('tss-split', 'TimeSeriesSplit', 'b4', 'cv'),
  T('poly-features', 'Сколько полиномиальных признаков', 'b4', 'complexity'),
  T('bias-var', 'Смещение и дисперсия в точке', 'b4', 'complexity'),
  T('cv-fits', 'Сколько обучений у GridSearchCV', 'b4', 'tuning'),
  T('random-search', 'Сколько испытаний случайного поиска', 'b4', 'tuning'),
  T('concept-b4', 'Вопросы: валидация, подбор, утечки', 'b4', 'pipeline', 'concept'),
  T('knn-vote', 'kNN: голосование соседей', 'b5', 'knn'),
  T('knn-metric', 'Расстояния L1 и L2', 'b5', 'knn'),
  T('svm-margin', 'SVM: ширина полосы и hinge loss', 'b5', 'svm'),
  T('kmeans-step', 'Шаг k-means и инерция', 'b5', 'clustering'),
  T('dbscan-kind', 'DBSCAN: тип точки', 'b5', 'clustering'),
  T('pca-eig', 'PCA: собственные значения 2×2', 'b5', 'pca'),
  T('pca-k', 'PCA: сколько компонент оставить', 'b5', 'pca'),
  T('target-enc', 'Target encoding со сглаживанием', 'b5', 'encoding'),
  T('onehot-cols', 'Сколько столбцов после one-hot', 'b5', 'encoding'),
  T('concept-b5', 'Вопросы: классические алгоритмы', 'b5', 'encoding', 'concept'),
  T('nn-shapes', 'Размерности и число параметров MLP', 'b6', 'mlp'),
  T('neuron-grad', 'Градиент одного нейрона', 'b6', 'backprop'),
  T('act-deriv', 'Активации и их производные', 'b6', 'activations'),
  T('momentum-step', 'Шаг SGD с моментом', 'b6', 'optimizers'),
  T('adam-step', 'Два шага Adam', 'b6', 'optimizers'),
  T('softmax-calc', 'Softmax', 'b6', 'softmax'),
  T('ce-calc', 'Cross-entropy и её градиент', 'b6', 'softmax'),
  T('concept-b6', 'Вопросы: нейросети', 'b6', 'mlp', 'concept'),
  T('impute-calc', 'Заполнение пропусков SimpleImputer', 'b7', 'missing'),
  T('impute-variance', 'Как заполнение средним сжимает дисперсию', 'b7', 'missing'),
  T('ct-width', 'Сколько столбцов после ColumnTransformer', 'b7', 'missing'),
  T('psi-calc', 'PSI по долям бинов', 'b7', 'monitoring'),
  T('ks-calc', 'Статистика Колмогорова–Смирнова', 'b7', 'monitoring'),
  T('concept-b7', 'Вопросы: пайплайн, сервис, мониторинг', 'b7', 'serving', 'concept'),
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
