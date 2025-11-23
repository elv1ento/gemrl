import asyncio
import json
import logging
import threading
import websockets
from typing import Optional
from ..core.orderbook import OrderBook
from ..core.trade_buffer import TradeBuffer
from binance.client import Client

logger = logging.getLogger(__name__)

class SimpleBinanceConnector:
    def __init__(self, symbol: str, api_key: str = None, api_secret: str = None):
        self.symbol = symbol.upper()
        # Combined stream url
        stream_depth = f"{self.symbol.lower()}@depth"
        stream_trade = f"{self.symbol.lower()}@aggTrade"
        self.ws_url = f"wss://fstream.binance.com/stream?streams={stream_depth}/{stream_trade}"
        
        self.orderbook = OrderBook(self.symbol)
        self.trade_buffer = TradeBuffer(maxlen=5000)
        self.client = Client(api_key, api_secret)
        
        self.analyzer = None # MicrostructureAnalyzer
        
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.running = False

    def set_analyzer(self, analyzer):
        self.analyzer = analyzer

    def start(self):
        self.running = True
        self.thread.start()
        self._init_snapshot()

    def stop(self):
        self.running = False
        if hasattr(self, 'main_task'):
            self.loop.call_soon_threadsafe(self.main_task.cancel)
        self.thread.join(timeout=5)

    def _init_snapshot(self):
        try:
            logger.info("Fetching snapshot...")
            snapshot = self.client.futures_order_book(symbol=self.symbol, limit=1000)
            self.orderbook.apply_snapshot(snapshot)
        except Exception as e:
            logger.error(f"Failed to fetch snapshot: {e}")

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.main_task = self.loop.create_task(self._listen())
        try:
            self.loop.run_until_complete(self.main_task)
        except asyncio.CancelledError:
            logger.info("Websocket task cancelled.")
        except Exception as e:
            logger.error(f"Error in loop: {e}")
        finally:
            self.loop.close()
            logger.info("Event loop closed.")

    async def _listen(self):
        logger.info(f"Connecting to {self.ws_url}...")
        try:
            async for websocket in websockets.connect(self.ws_url):
                try:
                    logger.info("Connected!")
                    while self.running:
                        msg = await websocket.recv()
                        payload = json.loads(msg)
                        
                        # Combined stream format: {"stream": "...", "data": {...}}
                        stream_name = payload.get('stream')
                        data = payload.get('data')
                        
                        if not data:
                            continue
                            
                        if 'depth' in stream_name:
                            if self.analyzer:
                                self.analyzer.on_depth_update(data, self.orderbook)
                            self.orderbook.apply_update(data)
                        elif 'aggTrade' in stream_name:
                            if self.analyzer:
                                self.analyzer.on_trade(data)
                            self.trade_buffer.add_trade(data)
                            
                except websockets.ConnectionClosed:
                    logger.warning("Connection closed, reconnecting...")
                    if not self.running:
                        break
                    continue
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(f"Error in websocket loop: {e}")
                    if not self.running:
                        break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Fatal error in listen: {e}")
