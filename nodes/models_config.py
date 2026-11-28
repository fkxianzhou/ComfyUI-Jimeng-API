# Jimeng API 模型统一配置文件

# Seedream 4 模型映射
SEEDREAM_4_MODEL_MAP = {
    "doubao-seedream-4.0": "doubao-seedream-4-0-20260415",
}

# Seedream 5 模型映射
SEEDREAM_5_PRO_UI_MODEL = "doubao-seedream-5.0-pro"
SEEDREAM_55_UI_MODEL = "doubao-seedream-5.5"
SEEDREAM_5_MODEL_MAP = {
    SEEDREAM_5_PRO_UI_MODEL: "doubao-seedream-5-0-pro-260628",
    SEEDREAM_55_UI_MODEL: "doubao-seedream-5-5-261028",
}
SEEDANCE_25_UI_MODEL = "doubao-seedance-2-5"
SEEDANCE_25_FLASH_UI_MODEL = "doubao-seedance-2-5-flash"
SEEDANCE_25_UI_MODELS = {SEEDANCE_25_UI_MODEL, SEEDANCE_25_FLASH_UI_MODEL}

# 视频模型映射
VIDEO_MODEL_MAP = {
    "doubao-seedance-2-0": "doubao-seedance-2-0-260128",
    "doubao-seedance-2-0-fast": "doubao-seedance-2-0-fast-260128",
    "doubao-seedance-2-0-mini": "doubao-seedance-2-0-mini-260615",
    SEEDANCE_25_UI_MODEL: "doubao-seedance-2-5-260628",
    SEEDANCE_25_FLASH_UI_MODEL: "doubao-seedance-2-5-flash-261115",
}

# 视频节点 UI 选项 (2.0 / 2.5)
VIDEO_2_UI_OPTIONS = [
    "doubao-seedance-2-0",
    "doubao-seedance-2-0-fast",
    "doubao-seedance-2-0-mini",
    SEEDANCE_25_UI_MODEL,
    SEEDANCE_25_FLASH_UI_MODEL,
]

VIDEO_2_MODEL_RESOLUTIONS = {
    "doubao-seedance-2-0": ["480p", "720p", "1080p", "4k"],
    "doubao-seedance-2-0-fast": ["480p", "720p"],
    "doubao-seedance-2-0-mini": ["480p", "720p"],
    SEEDANCE_25_UI_MODEL: ["480p", "720p", "1080p", "4k"],
    SEEDANCE_25_FLASH_UI_MODEL: ["480p", "720p"],
}

VIDEO_2_MODEL_MAX_DURATIONS = {
    "doubao-seedance-2-0": 15,
    "doubao-seedance-2-0-fast": 15,
    "doubao-seedance-2-0-mini": 15,
    SEEDANCE_25_UI_MODEL: 30,
    SEEDANCE_25_FLASH_UI_MODEL: 30,
}

VIDEO_2_MODEL_REFERENCE_LIMITS = {
    "doubao-seedance-2-0": {"images": 9, "videos": 3, "audios": 3},
    "doubao-seedance-2-0-fast": {"images": 9, "videos": 3, "audios": 3},
    "doubao-seedance-2-0-mini": {"images": 9, "videos": 3, "audios": 3},
    SEEDANCE_25_UI_MODEL: {"images": 30, "videos": 10, "audios": 10},
    SEEDANCE_25_FLASH_UI_MODEL: {"images": 10, "videos": 5, "audios": 5},
}

# 任务查询节点专用的模型列表
QUERY_TASKS_MODEL_LIST = ["all"] + VIDEO_2_UI_OPTIONS

# 视觉理解模型列表
VISUAL_MODEL_MAP = {
    "doubao-seed-2-1-pro": "doubao-seed-2-1-pro-260628",
    "doubao-seed-2-0-pro": "doubao-seed-2-0-pro-260215",
    "doubao-seed-2-0-lite": "doubao-seed-2-0-lite-260428",
    "doubao-seed-2-0-mini": "doubao-seed-2-0-mini-260428",
}
VISUAL_UI_OPTIONS = list(VISUAL_MODEL_MAP.keys())
