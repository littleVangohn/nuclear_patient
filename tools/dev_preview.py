from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.face_db import FaceDatabase
from utils.config_loader import ConfigLoader
from web.app import create_app, socketio


def main():
    config = ConfigLoader("config.yaml").load()
    db = FaceDatabase("data/face_database.db")
    app, _ = create_app(config, pipeline=None, lidar=None, db=db)
    socketio.run(app, host="127.0.0.1", port=5055, debug=False, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
