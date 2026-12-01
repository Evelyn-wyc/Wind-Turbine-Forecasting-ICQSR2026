"""Shared wording and fonts for English/Chinese research figures."""
from __future__ import annotations

from pathlib import Path
from functools import lru_cache

from matplotlib import font_manager


ZH_LABELS = {
    "Shared only": "仅共享变量",
    "+ Rotor speed": "+ 转子转速",
    "+ Generator speed": "+ 发电机转速",
    "+ Both speeds": "+ 两种转速",
    "+ Pitch angle": "+ 桨距角",
    "+ Both speeds and pitch": "+ 两种转速与桨距角",
    "+ All exclusive variables": "+ 全部独有变量",
    "Held-out training-window RMSE (kW)": "训练内留出窗口 RMSE（kW）",
    "Historical measured-variable HGB screen": "历史数据中独有变量的 HGB 筛选",
    "RMSE reduction (kW)": "RMSE 降幅（kW）",
    "Measured power range (kW)": "实测功率范围（kW）",
    "RMSE reductions by measured power range": "不同实测功率范围内的 RMSE 改善",
    "(a) Adding exclusive measurements": "(a) 加入独有测量",
    "(b) Enabling teacher attention": "(b) 开启教师注意力",
    "Pooled": "合并",
    "Paired RMSE reduction (kW; positive favors added component)":
        "配对 RMSE 降幅（kW；正值表示加入该模块后改善）",
    "Effects of teacher information and attention": "教师独有信息与注意力的作用",
    "Observed": "实测值",
    "Direct": "直接模型",
    "Distill": "Distill",
    "Teacher": "教师模型",
    "Time": "时间",
    "Power (kW)": "功率（kW）",
    "Active power (kW)": "有功功率（kW）",
    "Binned median": "分箱中位数",
    "30-second mean wind speed (released scale)": "30秒平均风速（发布尺度）",
    "(c) Input availability": "(c) 输入变量可用性",
    "Train": "训练",
    "Test": "测试",
    "Shared inputs $X$": "共享变量 $X$",
    "Selected exclusive $Z$": "所选独有变量 $Z$",
    "Dot: supplied; dash: absent": "实心点：提供；横线：未提供",
    "Observed wind--power relationships": "实测风速—功率关系",
    "30-second mean wind speed (provided scale)": "30秒平均风速（数据给定尺度）",
    "turbines": "台风机",
    "Prediction error (kW)": "预测误差（kW）",
    "Official-test time": "官方测试时间",
    "turbine": "风机",
    "48 h RMSE": "48小时 RMSE",
    "6 h RMSE": "6小时 RMSE",
    "Six-hour error detail": "6小时误差局部",
    "Full-horizon forecasts and six-hour error details": "完整预测轨迹与6小时误差局部",
    "Held-out operating episodes": "历史留出窗口中的运行片段",
    "(a) Teacher-guided learning": "(a) 教师指导训练",
    "Student": "学生模型",
    "SCADA inputs": "SCADA 输入",
    "Rotor speed": "转子转速",
    "Generator speed": "发电机转速",
    "Pitch angle": "桨距角",
    "Embed": "嵌入",
    "Residual TCN": "残差 TCN",
    "Cross-turbine": "跨风机",
    "Attention + Norm (b)": "注意力＋归一化 (b)",
    "Power head": "功率输出头",
    "Range head": "区间输出头",
    "Distillation": "蒸馏",
    "Norm": "归一化",
    "Turbine features": "风机表示",
    "Observed y": "实测功率 y",
    "Deployment": "部署预测",
    "Trained": "已训练",
    "student": "学生模型",
    "48 h · all turbines": "48 小时·全部风机",
    "(b) Cross-turbine self-attention": "(b) 跨风机自注意力",
    "At time t": "时刻 t",
    "Projections": "线性映射",
    "Turbine scores": "风机得分",
    "Scores": "风机得分",
    "Weights": "权重",
    "Concat": "拼接",
    "Output": "输出",
    "linear": "映射",
    "LayerNorm": "层归一化",
    "Residual + normalization": "残差连接＋归一化",
    **{f"Head {h}": f"头 {h}" for h in range(1, 5)},
}


def translate(text: str, language: str = "en") -> str:
    if language not in ("en", "zh"):
        raise ValueError(f"Unsupported figure language: {language}")
    return ZH_LABELS.get(text, text) if language == "zh" else text


@lru_cache(maxsize=1)
def chinese_font() -> str:
    """Prefer the installed Windows/Office font, with a bundled open fallback."""
    # Register local Office fonts explicitly when Matplotlib's cache predates them.
    for name in ("Deng.ttf", "Dengb.ttf"):
        path = Path.home() / ".local/share/fonts/presentation" / name
        if path.exists():
            font_manager.fontManager.addfont(path)
    for family in ("DengXian", "Noto Sans CJK SC", "Microsoft YaHei"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    fallback = Path(__file__).resolve().parents[2] / "presentation/fonts/DroidSansFallbackFull.ttf"
    font_manager.fontManager.addfont(fallback)
    return "Droid Sans Fallback"


def figure_style(language: str = "en") -> dict:
    return {
        "font.family": "DejaVu Sans" if language == "en" else [chinese_font(), "DejaVu Sans"],
        "font.size": 12,
        "text.color": "#171717",
        "axes.labelsize": 12,
        "axes.labelweight": "semibold",
        "axes.labelcolor": "#171717",
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.titlecolor": "#171717",
        "axes.edgecolor": "#45515E",
        "axes.linewidth": 1.,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "xtick.color": "#202832",
        "ytick.color": "#202832",
        "xtick.major.width": 1.,
        "ytick.major.width": 1.,
        "legend.fontsize": 11,
        "lines.linewidth": 2.,
        "lines.markersize": 5.,
        "errorbar.capsize": 3.,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    }
