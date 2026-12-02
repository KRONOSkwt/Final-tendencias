"""Central configuration and schema definitions for the UNSW-NB15 hybrid IDS."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"

RAW_TRAIN_PATH = RAW_DATA_DIR / "UNSW_NB15_training-set.csv"
RAW_TEST_PATH = RAW_DATA_DIR / "UNSW_NB15_testing-set.csv"

RANDOM_SEED = 42
ZERO_DAY_CATEGORY = "Shellcode"

ID_COL = "id"
BINARY_TARGET = "label"
MULTICLASS_TARGET = "attack_cat"

CATEGORICAL_COLS = ["proto", "service", "state"]

NUMERIC_COLS = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
]

FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

# Heavy-tailed non-negative features compressed with log1p for the Autoencoder.
SKEWED_NUMERIC_COLS = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "response_body_len",
]

FEATURE_DESCRIPTIONS = {
    "sttl": "Source-to-destination time to live",
    "dttl": "Destination-to-source time to live",
    "ct_state_ttl": "Connections sharing state and TTL range",
    "sbytes": "Source-to-destination transaction bytes",
    "dbytes": "Destination-to-source transaction bytes",
    "smean": "Mean packet size transmitted by source",
    "dmean": "Mean packet size transmitted by destination",
    "rate": "Packets per second across flow",
    "sload": "Source bits per second",
    "dload": "Destination bits per second",
    "ct_dst_sport_ltm": "Connections with same destination IP and source port (last 100)",
    "ct_src_dport_ltm": "Connections with same source IP and destination port (last 100)",
    "ct_srv_dst": "Connections with same service and destination IP (last 100)",
    "ct_srv_src": "Connections with same service and source IP (last 100)",
    "ct_dst_src_ltm": "Connections with same source and destination IP (last 100)",
    "dur": "Total flow duration (seconds)",
    "proto": "Network transport protocol",
    "service": "Application layer service",
    "state": "Connection protocol state",
    "synack": "TCP SYN to SYN-ACK setup delay",
}
