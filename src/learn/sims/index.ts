/** Реестр моделей учебника. Каждая — ленивый чанк: three.js грузится только с 3D-моделями. */
import { lazy, type ComponentType, type LazyExoticComponent } from 'react';
import type { SimId } from '../chapters';

export const SIMS: Record<SimId, LazyExoticComponent<ComponentType>> = {
  broadcast: lazy(() => import('./BroadcastSim')),
  vectorize: lazy(() => import('./VectorizeSim')),
  bayes: lazy(() => import('./BayesSim')),
  likelihood: lazy(() => import('./LikelihoodSim')),
  'linreg-fit': lazy(() => import('./LinRegFitSim')),
  'loss-surface': lazy(() => import('./LossSurfaceSim')),
  'gd-lr': lazy(() => import('./GdLrSim')),
  'gd-contour': lazy(() => import('./GdContourSim')),
  sigmoid: lazy(() => import('./SigmoidSim')),
  'logreg-boundary': lazy(() => import('./LogRegBoundarySim')),
  'reg-geometry': lazy(() => import('./RegGeometrySim')),
  'weight-path': lazy(() => import('./WeightPathSim')),
  scaling: lazy(() => import('./ScalingSim')),
  'threshold-confusion': lazy(() => import('./ThresholdSim')),
  'roc-pr': lazy(() => import('./RocPrSim')),
  stratify: lazy(() => import('./StratifySim')),
  'class-weight': lazy(() => import('./ClassWeightSim')),
  'reg-outlier': lazy(() => import('./RegOutlierSim')),
  'tree-split': lazy(() => import('./TreeSplitSim')),
  'tree-depth': lazy(() => import('./TreeDepthSim')),
  'tree-reg': lazy(() => import('./TreeRegSim')),
  bootstrap: lazy(() => import('./BootstrapSim')),
  forest: lazy(() => import('./ForestSim')),
  boosting: lazy(() => import('./BoostingSim')),
  'early-stop': lazy(() => import('./EarlyStopSim')),
  'bias-variance': lazy(() => import('./BiasVarianceSim')),
};
