from fastapi import FastAPI
import agentscope

print(agentscope.__version__)
app = FastAPI()


@app.get("/")
async def root():
    return {"message": "Hello, World!"}
