from fastapi import Request


def get_settings_dep(request: Request):
    return request.app.state.settings


def get_session(request: Request):
    session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()


def get_model_service(request: Request):
    return request.app.state.model_service
