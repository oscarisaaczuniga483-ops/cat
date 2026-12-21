from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse

app = FastAPI()
GIF_PATH = Path("assets/cat.gif")


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!doctype html>
    <html lang="es">
      <body style="background:#0a0c10;display:grid;place-items:center;min-height:100vh;margin:0;">
        <img src="/cat.gif" alt="ASCII Cat" style="max-width:95vw;height:auto;" />
      </body>
    </html>
    """


@app.get("/cat.gif")
def cat_gif():
    return FileResponse(GIF_PATH, media_type="image/gif")
