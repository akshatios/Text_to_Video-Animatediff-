from app.api import generate

def register_routers(app):
    app.include_router(generate.router, prefix="/api", tags=["generate"])
