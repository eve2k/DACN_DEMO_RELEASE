"""Run demo server: python -m src.api"""
import os

import uvicorn


def main():
    host = os.environ.get("DACN_HOST", "127.0.0.1")
    port = int(os.environ.get("DACN_PORT", "8000"))
    uvicorn.run("src.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
