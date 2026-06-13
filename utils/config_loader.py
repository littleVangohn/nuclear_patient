import yaml
import os


class ConfigLoader:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path

    def load(self) -> dict:
        if not os.path.exists(self.config_path):
            return self._defaults()

        with open(self.config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        defaults = self._defaults()
        return self._merge(defaults, config)

    def _merge(self, base: dict, override: dict) -> dict:
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge(result[key], value)
            else:
                result[key] = value
        return result

    def _defaults(self) -> dict:
        return {
            "system": {"name": "RadiationMonitorVision", "log_level": "INFO", "data_dir": "data"},
            "video": {
                "source_type": "usb",
                "source_uri": "0",
                "resolution": [1280, 720],
                "fps_limit": 30,
                "max_stale_frame_s": 1.5,
            },
            "detection": {"model": "yolov8n.pt", "confidence": 0.5, "device": "cuda:0", "classes": [0]},
            "tracking": {"max_age": 30, "min_hits": 3, "iou_threshold": 0.3},
            "recognition": {
                "model": "buffalo_l",
                "match_threshold": 0.58,
                "review_threshold": 0.50,
                "embedding_dim": 512,
                "face_size_min": 40,
                "recognition_interval": 6,
                "confirmation_frames": 3,
                "quality_threshold": 0.62,
                "det_size": 320,
                "face_guided_detection": False,
                "full_frame_fallback": True,
                "head_geometry_guard": True,
                "head_max_center_y": 0.58,
                "head_min_width_ratio": 0.08,
                "head_max_width_ratio": 0.55,
                "head_max_x_offset_ratio": 0.36,
            },
            "reid": {"cache_size": 100, "match_threshold": 0.5, "max_lost_age": 150},
            "lidar": {"mode": "mock", "mock_range": [0.5, 15.0]},
            "web": {"host": "0.0.0.0", "port": 5000, "debug": False, "secret_key": "rmv-dev-key"},
            "alerts": {"unauthorized_threshold": 5.0, "patient_zone_radius": 3.0, "cooldown_seconds": 30},
            "radiation": {
                "default_radionuclide": "I-131",
                "default_activity_mbq": 5550,
                "attenuation_factor": 1.0,
                "near_contact_distance_m": 1.0,
            },
        }
