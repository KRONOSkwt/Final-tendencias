export interface ConfusionMatrix {
  tn: number
  fp: number
  fn: number
  tp: number
}

export interface BinaryMetrics {
  threshold: number
  roc_auc: number
  pr_auc: number
  recall: number
  precision: number
  f1: number
  accuracy: number
  false_positive_rate: number
  confusion_matrix: ConfusionMatrix
}

export interface CurvePoint {
  x: number
  y: number
}

export interface ThresholdSweepPoint {
  threshold: number
  recall: number
  precision: number
  f1: number
  fpr: number
}

export interface PerCategoryDetection {
  category: string
  count: number
  flagged_as_attack: number
  rate: number
  metric_type: 'detection_rate' | 'specificity'
}

export interface ModelReport {
  paradigm: string
  hyperparameters: Record<string, string | number>
  metrics: BinaryMetrics
  curves: {
    roc: CurvePoint[]
    pr: CurvePoint[]
  }
  threshold_sweep: ThresholdSweepPoint[]
  per_category: PerCategoryDetection[]
  training_history?: Array<{ epoch: number; train_loss: number; val_loss: number }>
  error_histogram?: Array<{
    bin_start: number
    bin_end: number
    normal_pct: number
    attack_pct: number
  }>
  normal_quantiles?: {
    p50: number
    p90: number
    p95: number
    p99: number
  }
}

export interface ShapItem {
  feature: string
  description: string
  mean_abs_shap: number
  mean_signed_shap: number
}

export interface BiReport {
  generated_at: string
  dataset_name: string
  data_audit: {
    raw: {
      train_rows: number
      test_rows: number
      train_nulls: number
      test_nulls: number
      train_attack_rate: number
      test_attack_rate: number
    }
    cleaned: {
      train_rows_after_dedup: number
      train_duplicates_removed: number
      test_rows_after_dedup: number
      test_duplicates_removed: number
      test_overlap_purged: number
      test_rows_final: number
      train_attack_rate: number
      test_attack_rate: number
    }
    categories: {
      train_raw: Record<string, number>
      train_clean: Record<string, number>
      test_raw: Record<string, number>
      test_clean: Record<string, number>
    }
    cleaning_rules: string[]
  }
  models: {
    lightgbm: ModelReport
    xgboost: ModelReport
    autoencoder: ModelReport
  }
  multiclass: {
    classes: string[]
    macro_f1: number
    weighted_f1: number
    per_class: Array<{
      category: string
      precision: number
      recall: number
      f1: number
      support: number
    }>
    confusion_matrix: number[][]
  }
  shap_global: ShapItem[]
  zero_day_experiment: {
    held_out_category: string
    held_out_test_count: number
    normal_test_count: number
    supervised_blind_detected: number
    supervised_blind_recall: number
    autoencoder_detected: number
    autoencoder_recall: number
    hybrid_detected: number
    hybrid_recall: number
    hybrid_overall_recall: number
    hybrid_overall_fpr: number
  }
}

export interface SampleFlow {
  sample_id: string
  true_label: number
  true_category: string
  features: Record<string, string | number>
}

export interface PredictResponse {
  hybrid_verdict: string
  hybrid_is_attack: boolean
  lightgbm_probability: number
  xgboost_probability: number
  supervised_is_attack: boolean
  supervised_threshold: number
  predicted_category: string
  top_categories: Array<{ category: string; probability: number }>
  autoencoder_mse: number
  autoencoder_threshold: number
  autoencoder_is_anomaly: boolean
  top_shap_drivers: Array<{
    feature: string
    description: string
    value: string | number
    shap_value: number
  }>
}
