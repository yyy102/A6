from __future__ import annotations

import pandas as pd


def loss_history_frame(loss_history: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"loss": loss_history}, index=range(1, len(loss_history) + 1))


def probability_summary_frame(comparison: dict, smoothing: bool = False) -> pd.DataFrame:
    selected_key = "smoothed" if smoothing else "unsmoothed"
    selected_label = "Add-one smoothing" if smoothing else "未平滑"
    selected_result = comparison[selected_key]

    return pd.DataFrame(
        [
            {
                "模式": selected_label,
                "联合概率": selected_result["joint_probability"],
                "对数概率": selected_result["log_probability"],
                "未见 n-gram 数": selected_result["unseen_count"],
            }
        ]
    )
