# LeafCheck Gradio UI (`src/leafcheck/ui.py`)

The web interface is built with `gradio.Blocks` (`GRADIO_ANALYTICS_ENABLED=False` set before importing `gradio`) and mounted at `/` on the FastAPI app after API routes (`/health`, `/predict`, `/docs`).

Supported crops (14): Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Pepper (bell), Potato, Raspberry, Soybean, Squash, Strawberry, Tomato. Other plants are not supported and any answer for them is meaningless.

## Features & Guardrails

- **Shared input checks (`src/leafcheck/validation.py`):** Reuses the API's pixel-bomb cap (`50,000,000` pixels), minimum dimensions (`64x64`), and blank/uniform contrast check (`grayscale std >= 8.0`), returning friendly status messages without tracebacks.
- **Queue concurrency:** Limited to `2` via `demo.queue(default_concurrency_limit=2)` plus a non-blocking semaphore check that reports a friendly busy message instead of crashing.
- **No stored photos or bundled dataset examples:** Uploads stay in memory only; dataset images are omitted to respect PlantVillage CC BY-SA 3.0 per-image attribution rules.
- **Toggle API-only mode:** Set `LEAFCHECK_ENABLE_UI=0` to skip mounting `/` and serve only `/health`, `/predict`, and `/docs`.
- **Deployed model & fallback:** Uses `models/app_config.json` (`mnv3s-v2-s42`, mild `0.65` `"Not sure"` filter; see `docs/V2_PROTOCOL.md`). To switch back to v1, set `LEAFCHECK_CONFIG=models/app_config_v1.json`.
