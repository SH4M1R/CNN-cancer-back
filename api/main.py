from fastapi import FastAPI

app = FastAPI(title="CNN Skin Cancer API")

@app.get("/")
def home():
    return {
        "Backend funcionando correctamente"
    }