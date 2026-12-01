from plugin_i18n import Translator

from .api import Api, DEFAULT_ADAPTER_INDEX, DEFAULT_DEVICE, DEFAULT_SIDE_LIMIT, DEVICES, SIDE_LIMITS

tr = Translator(__file__, "i18n.csv")
title = tr("PaddleOCR (OpenVINO)")

PluginInfo = {
    "group": "ocr",
    "api_class": Api,
    "global_options": {
        "title": title,
        "type": "group",
        "device": {
            "title": tr("推理设备"),
            "default": DEFAULT_DEVICE,
            "optionsList": [[device, tr(label)] for device, label in DEVICES.items()],
        },
        "adapter_index": {
            "title": tr("CUDA / DirectML 显卡索引"),
            "default": DEFAULT_ADAPTER_INDEX,
            "min": 0,
            "isInt": True,
            "toolTip": tr("使用 CUDA 或 DirectML 时选择显卡，从 0 开始。"),
        },
    },
    "local_options": {
        "title": title,
        "type": "group",
        "cls": {
            "title": tr("校正文本方向"),
            "default": False,
            "toolTip": tr("识别前旋转倒置的文本行。"),
        },
        "limit_side_len": {
            "title": tr("文本检测的图像最长边"),
            "default": DEFAULT_SIDE_LIMIT,
            "optionsList": [[limit, str(limit)] for limit in SIDE_LIMITS],
        },
    },
}
