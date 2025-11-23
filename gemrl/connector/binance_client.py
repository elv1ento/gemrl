import logging
import time
from typing import Optional, Dict, List, Callable
from binance import ThreadedWebsocketManager
from binance.client import Client
from ..core.orderbook import OrderBook

logger = logging.getLogger(__name__)

class BinanceConnector:
    def __init__(self, symbol: str, api_key: str = None, api_secret: str = None):
        self.symbol = symbol.upper()
        self.api_key = api_key
        self.api_secret = api_secret
        
        self.orderbook = OrderBook(self.symbol)
        self.twm = ThreadedWebsocketManager(api_key=self.api_key, api_secret=self.api_secret)
        self.client = Client(api_key, api_secret) # Synchronous client for snapshot
        
        self.running = False
        self.streams = []

    def start(self):
        """
        Start the WebSocket streams and snapshot initialization.
        """
        self.running = True
        self.twm.start()
        
        # Subscribe to streams
        # futures_depth5: 5 levels (fastest) OR depth@100ms for full local management
        # For local orderbook management we need diff depth stream: <symbol>@depth
        # start_futures_depth_socket usually streams diff depth if depth is not specified or specific param
        # However, for local management we need the diff stream.
        # Let's use start_futures_depth_socket.
        self.twm.start_futures_depth_socket(callback=self._handle_socket_message, symbol=self.symbol)
        
        logger.info(f"Subscribed to {stream_name}")
        
        # Fetch snapshot
        self._init_snapshot()

    def stop(self):
        self.running = False
        self.twm.stop()

    def _init_snapshot(self):
        """
        Fetch initial depth snapshot from REST API.
        """
        try:
            # limit=1000 is standard for managing local order book
            snapshot = self.client.futures_order_book(symbol=self.symbol, limit=1000)
            self.orderbook.apply_snapshot(snapshot)
        except Exception as e:
            logger.error(f"Failed to fetch snapshot: {e}")
            # Retry logic could go here
            
    def _handle_socket_message(self, msg: Dict):
        """
        Callback for WebSocket messages.
        """
        if not self.running:
            return

        event_type = msg.get('e')
        
        if event_type == 'depthUpdate':
            self.orderbook.apply_update(msg)
        elif event_type == 'aggTrade':
            # TODO: Handle trades
            pass
        elif event_type == 'error':
            logger.error(f"WebSocket Error: {msg}")

    def get_observation(self):
        """
        Return the current state of the order book.
        """
        if not self.orderbook.ready:
            return None
        return self.orderbook.get_snapshot()
