from plugin_i18n import Translator

from .api import Api, DEFAULT_DEVICE, DEFAULT_SIDE_LIMIT, DEVICES, SIDE_LIMITS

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
