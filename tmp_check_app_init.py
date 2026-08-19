import asyncio
from amatix.app import AMATISApplication
from amatix.core.config import get_settings

async def main() -> None:
    app = AMATISApplication()
    app._settings = get_settings()
    print('settings values', repr(app._settings.execution.alpaca_api_key), repr(app._settings.execution.alpaca_secret_key))
    await app._init_data_provider()
    print('component health', app._component_health)

asyncio.run(main())
