const FEATURE_DESCRIPTIONS_ES: Record<string, string> = {
  sttl: 'Tiempo de vida (TTL) de origen a destino',
  dttl: 'Tiempo de vida (TTL) de destino a origen',
  ct_state_ttl: 'Conexiones que comparten estado y rango de TTL',
  sbytes: 'Bytes transmitidos de origen a destino',
  dbytes: 'Bytes transmitidos de destino a origen',
  smean: 'Tamaño medio de paquete enviado por el origen',
  dmean: 'Tamaño medio de paquete enviado por el destino',
  rate: 'Paquetes por segundo en el flujo',
  sload: 'Bits por segundo desde el origen',
  dload: 'Bits por segundo desde el destino',
  ct_dst_sport_ltm: 'Conexiones con igual IP destino y puerto origen (últimas 100)',
  ct_src_dport_ltm: 'Conexiones con igual IP origen y puerto destino (últimas 100)',
  ct_srv_dst: 'Conexiones con igual servicio e IP destino (últimas 100)',
  ct_srv_src: 'Conexiones con igual servicio e IP origen (últimas 100)',
  ct_dst_src_ltm: 'Conexiones entre misma IP origen y destino (últimas 100)',
  dur: 'Duración total del flujo (segundos)',
  proto: 'Protocolo de transporte de red',
  service: 'Servicio de capa de aplicación',
  state: 'Estado de la conexión',
  synack: 'Latencia TCP entre SYN y SYN-ACK',
}

const CLEANING_RULES_ES: Record<string, string> = {
  "Dropped synthetic row index 'id' to prevent index memorization.":
    "Se eliminó el índice sintético 'id' para evitar memorización por orden de fila.",
  "Normalized '-' in 'service' to explicit category 'none'.":
    "Se normalizó '-' en 'service' a la categoría explícita 'none'.",
  "Binarized anomalous values (>1) in 'is_ftp_login' and 'is_sm_ips_ports'.":
    "Se binarizaron valores anómalos (>1) en 'is_ftp_login' y 'is_sm_ips_ports'.",
  'Removed exact duplicate flows within train and test splits.':
    'Se eliminaron flujos duplicados exactos dentro de entrenamiento y evaluación.',
  'Purged exact train feature vectors from test split to eliminate leakage.':
    'Se purgaron del conjunto de prueba los vectores presentes en entrenamiento para evitar fuga de datos.',
  "Enforced unknown-category safety (unseen test states 'ACC', 'CLO').":
    "Se aseguró tolerancia ante categorías inéditas en prueba (estados 'ACC' y 'CLO').",
}

export function describeFeatureEs(feature: string, fallback: string): string {
  return FEATURE_DESCRIPTIONS_ES[feature] ?? fallback
}

export function translateCleaningRuleEs(rule: string): string {
  return CLEANING_RULES_ES[rule] ?? rule
}

export function translateVerdictEs(verdict: string): string {
  if (verdict.startsWith('Confirmed Threat')) {
    return 'Amenaza confirmada (Supervisado + Autoencoder)'
  }
  if (verdict.startsWith('Known Attack Pattern')) {
    const match = /\((.+)\)/.exec(verdict)
    return match ? `Patrón de ataque conocido (${match[1]})` : 'Patrón de ataque conocido'
  }
  if (verdict.startsWith('Zero-Day')) {
    return 'Anomalía de comportamiento / posible Zero-Day (Autoencoder)'
  }
  if (verdict.startsWith('Normal')) {
    return 'Tráfico de red normal'
  }
  return verdict
}

export function translateHyperparamKeyEs(key: string): string {
  const map: Record<string, string> = {
    n_estimators_used: 'Árboles usados',
    learning_rate: 'Tasa aprendizaje',
    num_leaves: 'Hojas máx.',
    max_depth: 'Profundidad máx.',
    scale_pos_weight: 'Peso clase pos.',
    architecture: 'Arquitectura',
    epochs_trained: 'Épocas',
    threshold_calibration: 'Calibración umbral',
  }
  return map[key] ?? key
}

export function translateHyperparamValEs(val: string | number): string {
  if (val === '90th percentile of unseen normal validation MSE') {
    return 'Percentil 90 de MSE normal en validación'
  }
  return String(val)
}
