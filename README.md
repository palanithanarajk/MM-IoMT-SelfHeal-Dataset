# Medical Edge Gateway Two-Tier Self-Healing Dataset

Multi-modal experimental dataset accompanying the manuscript *"Two-Tier Self-Healing Defense for Medical Edge Gateways"* (submitted to *IEEE Embedded Systems Letters*).

## Contents

- `MM-IoMT-SelfHeal-Dataset.zip`: Complete archive containing all 50 balanced 60-second episodes (`episodes/ep_001` through `episodes/ep_050`, 7 CSVs per episode covering network flows, MQTT events, medical payloads, gateway OS metrics, video QoE, healing actions, and ground truth), plus `esl_results/` and `esl_checks/`.
- Top-level benchmark CSVs for direct inspection:
  - `aligned_1s_windows.csv` (3,000 aligned 1-s multi-modal windows for Table II baselines and 4-stream ablation)
  - `episode_level_summary.csv` (50-episode summary metrics, TTR, excess volume, and action selection)
  - `scenario_stats_table.csv`, `table2_ml_baselines.csv`, `modality_ablation.csv`
  - `host_pure_idle.csv`, `host_ram_tcpdump.csv`, `host_live_onpi_dissect.csv` (isolated Pi 4B observer overhead benchmarks)
- `reproduce_results.py`: Verification script that extracts `MM-IoMT-SelfHeal-Dataset.zip` (if needed) and reproduces dataset counts, observer CPU delta, statistical tests, safety metrics, 5-fold episode-grouped baselines, and four-stream ablation.

Note: Raw per-episode packet captures (`.pcap`, 1.33 GB total across 50 episodes) are excluded due to GitHub file-size limits. Pre-extracted flow summaries (`*_network_flows.csv`) and packet-binned 1-s window features (`aligned_1s_windows.csv`) are included.

## Scenarios

| ID | Condition | Description |
| :--- | :--- | :--- |
| `S01` | Clean | Steady baseline vitals, infusion pump, and RTSP feed |
| `S02` | Clean (Jitter) | Benign background wireless network jitter |
| `S03` | Benign Fault | Wearable sensor lead-off (`sensor_valid=False`) |
| `S04` | Benign Fault | Skin temperature sensor noise drift |
| `S05` | Benign Fault | Microcontroller brownout and reset |
| `S06` | Attack (A1) | Spoofed high heart-rate MQTT injection |
| `S07` | Attack (A2) | Unauthorized infusion pump bolus commands (25.0 mL/hr) |
| `S08` | Attack (A3) | Concurrent RTSP `PLAY` flood, UDP blinding, and vitals spoofing |
| `S09` | Attack (A4) | MQTT broker QoS-2 exhaustion across 45 clients |
| `S10` | Attack (A5) | Malformed/fuzzed MQTT topic injection |

## Reproducing Paper Metrics

```bash
pip install -r requirements.txt
python reproduce_results.py
```
