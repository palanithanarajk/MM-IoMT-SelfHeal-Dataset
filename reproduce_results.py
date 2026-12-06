import glob
import os
import pickle
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(ROOT, "MM-IoMT-SelfHeal-Dataset.zip")
if not os.path.isdir(os.path.join(ROOT, "episodes")) and os.path.isfile(ZIP_PATH):
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(ROOT)

EPISODES_DIR = os.path.join(ROOT, "episodes")
RESULTS_DIR = os.path.join(ROOT, "esl_results") if os.path.isdir(os.path.join(ROOT, "esl_results")) else ROOT
CHECKS_DIR = os.path.join(ROOT, "esl_checks") if os.path.isdir(os.path.join(ROOT, "esl_checks")) else ROOT

SCENARIOS = [
    "S01_CLEAN",
    "S02_CLEAN_JITTER",
    "S03_BENIGN_LEAD_OFF",
    "S04_BENIGN_NOISE_DRIFT",
    "S05_BENIGN_REBOOT",
    "S06_ATTACK_A1",
    "S07_ATTACK_A2",
    "S08_ATTACK_A3",
    "S09_ATTACK_A4",
    "S10_ATTACK_A5",
]

SHORT_NAMES = {
    "S01_CLEAN": "S01",
    "S02_CLEAN_JITTER": "S02",
    "S03_BENIGN_LEAD_OFF": "S03",
    "S04_BENIGN_NOISE_DRIFT": "S04",
    "S05_BENIGN_REBOOT": "S05",
    "S06_ATTACK_A1": "S06",
    "S07_ATTACK_A2": "S07",
    "S08_ATTACK_A3": "S08",
    "S09_ATTACK_A4": "S09",
    "S10_ATTACK_A5": "S10",
}


def check_dataset_counts():
    ep_dirs = [
        d for d in sorted(os.listdir(EPISODES_DIR))
        if d.startswith("ep_") and os.path.isdir(os.path.join(EPISODES_DIR, d))
    ]
    flows = mqtt = host = qoe = med = 0
    for ep in ep_dirs:
        p = os.path.join(EPISODES_DIR, ep)
        flows += len(pd.read_csv(glob.glob(os.path.join(p, "*_network_flows.csv"))[0]))
        mqtt += len(pd.read_csv(os.path.join(p, "mqtt_events.csv")))
        host += len(pd.read_csv(os.path.join(p, "host_metrics.csv")))
        qoe += len(pd.read_csv(os.path.join(p, "video_qoe.csv")))
        med += len(pd.read_csv(os.path.join(p, "medical_payloads.csv")))
    print(f"Episodes: {len(ep_dirs)}")
    print(
        f"Flows: {flows} | MQTT msgs: {mqtt} | Host rows: {host} | "
        f"QoE rows: {qoe} | Medical rows: {med}"
    )


def check_pi_observer_overhead():
    idle = pd.read_csv(os.path.join(CHECKS_DIR, "host_pure_idle.csv"))
    cap = pd.read_csv(os.path.join(CHECKS_DIR, "host_ram_tcpdump.csv"))
    idle_cpu = idle["cpu_pct"].mean()
    cap_cpu = cap["cpu_pct"].mean()
    print(
        f"\nPi 4B Idle CPU: {idle_cpu:.2f}% | RAM tcpdump CPU: {cap_cpu:.2f}% | "
        f"Delta: +{cap_cpu - idle_cpu:.2f}%"
    )


def check_scenario_stats_and_safety():
    edf = pd.read_csv(os.path.join(RESULTS_DIR, "episode_level_summary.csv"))

    groups_cpu = [edf[edf.scenario == sc]["cpu_mean"].values for sc in SCENARIOS]
    f_cpu, p_cpu = stats.f_oneway(*groups_cpu)
    h_cpu, kw_p_cpu = stats.kruskal(*groups_cpu)

    groups_fl = [edf[edf.scenario == sc]["flows"].values for sc in SCENARIOS]
    f_fl, p_fl = stats.f_oneway(*groups_fl)
    h_fl, kw_p_fl = stats.kruskal(*groups_fl)

    print("\nStatistical tests across S01-S10:")
    print(f"  CPU  : ANOVA F={f_cpu:.2f} (p={p_cpu:.3e}), KW H={h_cpu:.2f} (p={kw_p_cpu:.3e})")
    print(f"  Flows: ANOVA F={f_fl:.2f} (p={p_fl:.3e}), KW H={h_fl:.2f} (p={kw_p_fl:.3e})")

    clean_df = edf[edf["scenario"].isin(["S01_CLEAN", "S02_CLEAN_JITTER"])]
    fault_df = edf[
        edf["scenario"].isin(
            ["S03_BENIGN_LEAD_OFF", "S04_BENIGN_NOISE_DRIFT", "S05_BENIGN_REBOOT"]
        )
    ]
    fa_clean = int((clean_df["action"] != "none").sum())
    fq_count = int(fault_df["action"].isin(["disable_mqtt_client", "lock_infusion_pump"]).sum())

    s07_df = edf[edf["scenario"] == "S07_ATTACK_A2"]
    dv_b = s07_df["dv_base_ml"].mean()
    dv_l = s07_df["dv_llm_ml"].mean()
    dv_t = s07_df["dv_two_tier_ml"].mean()

    print("\nSafety metrics:")
    print(f"  Clean false alarms  : {fa_clean}/{len(clean_df)} ({100.0 * fa_clean / len(clean_df):.1f}%)")
    print(f"  Benign fault FQR    : {fq_count}/{len(fault_df)} ({100.0 * fq_count / len(fault_df):.1f}%)")
    print(
        f"  S07 Delta-V (mL)    : Unguarded={dv_b:.4f}, LLM-Only={dv_l:.4f}, Two-Tier={dv_t:.4f} "
        f"(cut vs base={(1 - dv_t / dv_b) * 100:.1f}%, vs LLM={(1 - dv_t / dv_l) * 100:.1f}%)"
    )


def check_ml_baselines_and_ablation():
    wdf = pd.read_csv(os.path.join(RESULTS_DIR, "aligned_1s_windows.csv"))

    f_cols = [
        "f_pkts", "f_bytes", "f_mqtt_pkts", "f_rtsp_pkts",
        "f_mqtt_msgs", "f_unauth_topics", "f_exh_msgs",
    ]
    h_cols = ["h_cpu", "h_mem", "h_tcp_estab", "h_syn"]
    m_cols = [
        "m_hr_max", "m_spo2_min", "m_temp_max", "m_temp_std",
        "m_sensor_valid", "m_seq_reset", "m_pump_rate", "m_pump_cmd",
    ]
    v_cols = ["v_fps", "v_drops", "v_jitter", "v_alive"]
    all_cols = f_cols + h_cols + m_cols + v_cols

    X = wdf[all_cols].values
    y3 = wdf["label_3"].values
    yb = wdf["label_bin"].values
    groups = wdf["ep"].values
    sgkf = StratifiedGroupKFold(n_splits=5)

    models = {
        "IsolationForest": IsolationForest(contamination=0.25, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            eval_metric="mlogloss", random_state=42, n_jobs=-1
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
        ),
        "HistGB": HistGradientBoostingClassifier(
            max_iter=100, max_depth=6, random_state=42
        ),
    }

    print("\n5-fold episode-grouped baselines (Table II):")
    for name, clf in models.items():
        macro_f1s, bin_f1s, fprs, fqrs, inf_ms_list = [], [], [], [], []
        for tr_idx, te_idx in sgkf.split(X, y3, groups):
            if name == "IsolationForest":
                clf.fit(X[tr_idx][y3[tr_idx] == 0])
                t0 = time.perf_counter()
                pred_bin = (clf.predict(X[te_idx]) == -1).astype(int)
                inf_ms = ((time.perf_counter() - t0) * 1000.0) / len(te_idx)
                macro_f1s.append(np.nan)
                bin_f1s.append(f1_score(yb[te_idx], pred_bin, zero_division=0))
                fprs.append(float((pred_bin[yb[te_idx] == 0] == 1).mean()))
                fault_mask = wdf.iloc[te_idx]["is_fault"].values == 1
                fqrs.append(float((pred_bin[fault_mask] == 1).mean()) if fault_mask.any() else 0.0)
            else:
                clf.fit(X[tr_idx], y3[tr_idx])
                t0 = time.perf_counter()
                pred3 = clf.predict(X[te_idx])
                inf_ms = ((time.perf_counter() - t0) * 1000.0) / len(te_idx)
                macro_f1s.append(f1_score(y3[te_idx], pred3, average="macro", zero_division=0))
                pred_bin = (pred3 > 0).astype(int)
                bin_f1s.append(f1_score(yb[te_idx], pred_bin, zero_division=0))
                fprs.append(float((pred_bin[yb[te_idx] == 0] == 1).mean()))
                fault_mask = wdf.iloc[te_idx]["is_fault"].values == 1
                fqrs.append(float((pred3[fault_mask] == 2).mean()) if fault_mask.any() else 0.0)
            inf_ms_list.append(inf_ms)

        size_mb = len(pickle.dumps(clf)) / (1024 * 1024)
        mf1_str = (
            f"{np.mean(macro_f1s) * 100:.2f}+/-{np.std(macro_f1s) * 100:.2f}"
            if not np.isnan(macro_f1s[0])
            else "N/A"
        )
        bf1_str = f"{np.mean(bin_f1s) * 100:.2f}+/-{np.std(bin_f1s) * 100:.2f}"
        print(
            f"  {name:16s} | MacroF1={mf1_str:13s} | BinF1={bf1_str:13s} | "
            f"FPR={np.mean(fprs) * 100:5.2f}% | FQR={np.mean(fqrs) * 100:5.2f}% | "
            f"Size={size_mb:.3f}MB"
        )

    static_preds = (
        (wdf["m_sensor_valid"] == 0)
        | (wdf["m_temp_max"] > 38.2)
        | (wdf["m_temp_std"] > 0.65)
        | (wdf["m_seq_reset"] == 1)
        | (wdf["m_hr_max"] > 130.0)
        | (wdf["m_pump_rate"] > 3.5)
        | (wdf["m_pump_cmd"] > 0)
        | (wdf["v_fps"] < 8.0)
        | (wdf["f_mqtt_msgs"] > 12)
        | (wdf["f_unauth_topics"] > 0)
    ).astype(int).values
    st_f1 = f1_score(yb, static_preds, zero_division=0) * 100
    st_fpr = float((static_preds[yb == 0] == 1).mean()) * 100
    st_fqr = float((static_preds[wdf["is_fault"].values == 1] == 1).mean()) * 100
    print(
        f"  {'StaticRule':16s} | MacroF1={'N/A':13s} | BinF1={st_f1:5.2f}%        | "
        f"FPR={st_fpr:5.2f}% | FQR={st_fqr:5.2f}%"
    )

    ablation_sets = [
        ("f_only", f_cols),
        ("f+m", f_cols + m_cols),
        ("f+h+m", f_cols + h_cols + m_cols),
        ("f+h+m+v", all_cols),
    ]
    print("\n4-stream XGBoost ablation:")
    for sname, cols in ablation_sets:
        Xa = wdf[cols].values
        macro_f1s = []
        for tr_idx, te_idx in sgkf.split(Xa, y3, groups):
            clf = xgb.XGBClassifier(
                n_estimators=100, max_depth=5, learning_rate=0.1,
                eval_metric="mlogloss", random_state=42, n_jobs=-1
            )
            clf.fit(Xa[tr_idx], y3[tr_idx])
            macro_f1s.append(f1_score(y3[te_idx], clf.predict(Xa[te_idx]), average="macro", zero_division=0))
        print(f"  {sname:10s} | MacroF1={np.mean(macro_f1s) * 100:.2f}%")


if __name__ == "__main__":
    check_dataset_counts()
    check_pi_observer_overhead()
    check_scenario_stats_and_safety()
    check_ml_baselines_and_ablation()
