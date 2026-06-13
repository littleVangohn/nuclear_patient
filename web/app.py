from flask import Flask
from flask_socketio import SocketIO

socketio = SocketIO()


def create_app(config: dict, pipeline=None, lidar=None, db=None, video=None) -> tuple:
    app = Flask(__name__,
                static_folder="static",
                template_folder="templates")
    app.config["SECRET_KEY"] = config.get("web", {}).get("secret_key", "dev-key")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    app.config["PIPELINE"] = pipeline
    app.config["LIDAR"] = lidar
    app.config["DB"] = db
    app.config["VIDEO"] = video
    app.config["APP_CONFIG"] = config

    from web.routes.dashboard import dashboard_bp
    from web.routes.stream import stream_bp
    from web.routes.personnel import personnel_bp

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(stream_bp)
    app.register_blueprint(personnel_bp)

    socketio.init_app(app, cors_allowed_origins="*", async_mode="threading")

    return app, socketio
